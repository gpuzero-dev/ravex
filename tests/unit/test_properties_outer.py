"""GPU-568: the outer loop's round, as properties rather than examples.

Every bug the round has had is a sentence that was true on one input and false
on another: the parameters of a 96-tensor model in another order (GPU-122), a
node averaging its own delta uncast while its peers averaged the cast one
(GPU-118), two nodes closing a round over two different sets (GPU-140), a
proposer naming a report nobody else held and then dying (GPU-140 again), a
failure before the decision ending a round early (GPU-142). An example test
pins the input the bug was found on; a property states the sentence and walks
many inputs, so the next input of the same kind is covered too.

No new dependency: a property is a seeded loop, ``for seed in range(N)``, and
a failure names the seed and the input it generated, so it reproduces with no
shrinker. ``RAVEX_PROPERTY_CASES`` raises every loop to that many cases for a
longer hunt; the defaults keep the file at a few seconds.

Everything is one process. The round's transport is a fake that answers from
a table drawn at random - who reached whom, whose publish failed, who dies
after deciding - because the claim under test is the protocol's, not the
socket's: whatever the network did, every node that applies a round applies
the same set. The store is the dictionary ``test_dist_exchange`` uses,
imitating ``TCPStore.compare_set`` (checked against the real one there).
"""

import json
import os
import random
import threading
import time
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from ravex._dist import exchange as _exchange  # noqa: E402
from ravex._dist import quant  # noqa: E402
from ravex._dist.exchange import (  # noqa: E402
    ROUND_SET_KEY,
    RoundSplitError,
    _job_digest,
    close_round,
    decide_inner_steps,
    decide_round,
    seed_source,
)
from ravex._dist.outer import (  # noqa: E402
    COMBINE_MODES,
    Contribution,
    OuterLoop,
    combine,
    float_buffers,
    next_inner_steps,
    rounds_ceiling,
)

from test_dist_exchange import FakeStore  # noqa: E402


#: Read when the module is imported: ``tests/conftest.py`` clears every
#: ``RAVEX_*`` variable around each test, so by the time a test runs it is gone.
_HUNT = os.environ.get("RAVEX_PROPERTY_CASES")


def cases(default):
    """How many random inputs a property walks: ``default``, or the hunt's."""
    return int(_HUNT) if _HUNT else default


@pytest.fixture
def no_waiting(monkeypatch):
    """The exchange's retries without their sleeps.

    ``decide_round`` waits 0.2 s between attempts on a store that failed; a
    property that makes the store fail hundreds of times would spend minutes
    asleep proving nothing more. The clock itself stays real, so a deadline
    still means what it means.
    """
    monkeypatch.setattr(
        _exchange, "time", SimpleNamespace(monotonic=time.monotonic, sleep=lambda seconds: None)
    )


class LossyStore(FakeStore):
    """A store whose ``compare_set`` fails now and then, before or after it
    wrote: the second is the case that matters, a proposal that landed and an
    answer that was lost on the way back, so the retry must read the decision
    rather than make another."""

    def __init__(self, rng, failure=0.25):
        super().__init__()
        self.rng = rng
        self.failure = failure
        self.rng_lock = threading.Lock()

    def _fails(self):
        with self.rng_lock:
            return self.rng.random() < self.failure, self.rng.random() < 0.5

    def compare_set(self, key, expected, desired):
        fails, after = self._fails()
        if fails and not after:
            raise ConnectionError("connection reset before the write")
        answer = super().compare_set(key, expected, desired)
        if fails:
            raise ConnectionError("connection reset after the write")
        return answer


# -- the round's decision (GPU-140, GPU-142) --------------------------------


def test_racing_proposers_on_a_lossy_store_all_get_one_of_the_proposals(no_waiting):
    """However the proposals race and whatever answers the store loses, every
    node reads back the same decision, and it is one that some node made.

    Threads, so the race is a real one on the store's lock rather than an
    order this test picked.
    """
    for seed in range(cases(40)):
        rng = random.Random(seed)
        world = rng.randint(1, 8)
        proposals = {
            rank: sorted(rng.sample(range(world), rng.randint(0, world))) for rank in range(world)
        }
        store = LossyStore(random.Random(seed + 1_000_000))
        answers, errors = {}, []
        start = threading.Barrier(world)

        def propose(rank):
            try:
                start.wait()
                answers[rank] = decide_round(
                    store, b"job", 3, rank, proposals[rank], time.monotonic() + 10
                )
            except Exception as exc:  # pragma: no cover - reported below
                errors.append((rank, exc))

        threads = [threading.Thread(target=propose, args=(rank,)) for rank in range(world)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)
        context = "seed %d, proposals %s" % (seed, proposals)
        assert not errors, "%s: %s" % (context, errors)
        decided = {repr(answer) for answer in answers.values()}
        assert len(decided) == 1, "%s: the nodes read %s" % (context, decided)
        members, by = next(iter(answers.values()))
        assert members == proposals[by], "%s: decided %s by %d" % (context, members, by)


def test_an_unreadable_decision_is_never_applied():
    """Whatever bytes sit under the round's key, if they are not a decision
    the node stops (RoundSplitError) instead of reading something into them:
    random bytes, a proposal cut short, a document without its fields.

    Never empty: ``compare_set`` against an expected ``""`` matches an empty
    value, so an empty key is no decision at all and the node's own proposal
    is written over it - the store's semantics, not a reading.
    """
    whole = json.dumps({"by": 1, "set": [0, 1, 2]})
    for seed in range(cases(300)):
        rng = random.Random(seed)
        kind = rng.randrange(3)
        if kind == 0:
            raw = bytes(rng.randrange(256) for _ in range(rng.randint(1, 24)))
        elif kind == 1:
            raw = whole[: rng.randint(1, len(whole) - 1)].encode("utf-8")
        else:
            raw = json.dumps(rng.choice([{}, {"by": 1}, {"set": [0]}, [], None, 7])).encode("utf-8")
        store = FakeStore()
        store.set(ROUND_SET_KEY % (_job_digest(b"job"), 3), raw)
        with pytest.raises(RoundSplitError, match="unreadable"):
            decide_round(store, b"job", 3, 0, {0}, time.monotonic() + 1)
            pytest.fail("seed %d: %r was read as a decision" % (seed, raw))


def test_a_decision_of_the_wrong_types_is_not_applied():
    store = FakeStore()
    store.set(ROUND_SET_KEY % (_job_digest(b"job"), 3), b'{"by": 1, "set": "1"}')
    with pytest.raises(RoundSplitError, match="unreadable"):
        decide_round(store, b"job", 3, 0, {0}, time.monotonic() + 1)


class _Network:
    """One round's network, drawn at random and then fixed.

    Gathers are decided before anyone calls ``close_round``, because in the
    real protocol a node's ``wait_served`` asks about fetches its peers make
    concurrently; here they are known in advance, which is one of the
    schedules the real thing can produce.
    """

    def __init__(self, rng, world):
        self.world = world
        self.contribution_fails = {r: rng.random() < 0.1 for r in range(world)}
        self.publish_fails = {r: rng.random() < 0.1 for r in range(world)}
        self.gather_fails = {r: rng.random() < 0.1 for r in range(world)}
        self.offered = {
            r: not (self.contribution_fails[r] or self.publish_fails[r]) for r in range(world)
        }
        self.got = {
            a: set() if self.gather_fails[a] else {
                b for b in range(world) if b != a and self.offered[b] and rng.random() < 0.8
            }
            for a in range(world)
        }
        self.served = {b: {a for a in range(world) if b in self.got[a]} for b in range(world)}
        self.held = {h: set(self.got[h]) | ({h} if self.offered[h] else set()) for h in range(world)}
        self.dead = set()

    def describe(self):
        return "offered %s, got %s, gather fails %s, dead %s" % (
            sorted(r for r, ok in self.offered.items() if ok),
            {a: sorted(g) for a, g in self.got.items()},
            sorted(r for r, bad in self.gather_fails.items() if bad),
            sorted(self.dead),
        )


def _report_of(rank):
    return SimpleNamespace(
        delta={"w": torch.full((2,), float(rank))}, steps=1, node="n%d" % rank,
        metrics={}, extra=None,
    )


class _SimExchange:
    """What ``close_round`` asks of a ``DeltaExchange``, answered by ``_Network``."""

    def __init__(self, rank, store, network):
        self.rank = rank
        self.store = store
        self.scope = b"job"
        self.save_dtype = None
        self.publish_wait = 0.0
        self.gather_wait = 0.0
        self.network = network

    def publish(self, delta, round_number, steps, metrics=None, extra=None):
        if self.network.publish_fails[self.rank]:
            raise OSError("disk full")

    def as_published(self, delta, round_number, expected):
        return delta

    def gather_by_rank(self, peers, round_number, expected, deadline):
        if self.network.gather_fails[self.rank]:
            raise RuntimeError("gather failed")
        return {b: _report_of(b) for b in self.network.got[self.rank]}

    def wait_served(self, round_number, peers, deadline):
        return set(peers) <= self.network.served[self.rank]

    def recover(self, owner, round_number, expected, holders, deadline):
        for holder in holders:
            if holder == self.rank or holder in self.network.dead:
                continue
            if owner in self.network.held[holder]:
                self.network.held[self.rank].add(owner)
                return _report_of(owner)
        return None

    def decided(self, round_number, members):
        pass

    def applied(self, round_number):
        pass


class _SimLoop:
    round_number = 4

    def __init__(self, rank, network):
        self.rank = rank
        self.network = network
        self.outer = {"w": torch.zeros(2)}
        self.applied = None
        self.abandoned = False

    def contribution(self):
        if self.network.contribution_fails[self.rank]:
            raise RuntimeError("out of memory computing the delta")
        return Contribution(delta={"w": torch.full((2,), float(self.rank))}, steps=1, node="n%d" % self.rank)

    def apply(self, contributions):
        self.applied = sorted(int(c.node[1:]) for c in contributions)
        return {"round": self.round_number, "nodes": len(contributions), "steps": [1] * len(contributions)}

    def abandon_round(self):
        self.abandoned = True


def _play_round(network, store, order, first_dies):
    """Every node's ``close_round`` in ``order``; the first dies after it,
    if ``first_dies``. Returns each rank's outcome and the decided set."""
    outcomes = {}
    for position, rank in enumerate(order):
        loop = _SimLoop(rank, network)
        exchange = _SimExchange(rank, store, network)
        peers = [r for r in range(network.world) if r != rank]
        try:
            close_round(loop, exchange, peers, time.monotonic() + 10)
            outcomes[rank] = ("abandoned",) if loop.abandoned else ("applied", loop.applied)
        except RoundSplitError as exc:
            outcomes[rank] = ("split", str(exc))
        except Exception as exc:
            outcomes[rank] = ("crash", "%s: %s" % (type(exc).__name__, exc))
        if position == 0 and first_dies:
            network.dead.add(rank)
    raw = store.values.get(ROUND_SET_KEY % (_job_digest(b"job"), 4))
    return outcomes, None if raw is None else sorted(json.loads(raw)["set"])


def test_every_node_that_applies_a_round_applies_the_decided_set(no_waiting):
    """The round's central promise, over random networks (GPU-140, GPU-142).

    Each case draws who could compute and publish a delta, which links worked,
    whose gather failed outright, the order the nodes reach the store in, a
    store that loses answers - and, half the time, the death of the first node
    to decide, right after it applied. Then:

    - no failure before the decision ends a node's round early: the only
      exception that may leave ``close_round`` is RoundSplitError (GPU-142);
    - every node that applies, applies exactly the set on the store;
    - a node skips the outer step only when the set decided is empty;
    - and no surviving node splits: the proposer names itself only once every
      node it names holds its report, so its death loses nothing the round
      needs (GPU-140, the kill0 run of 2026-09-21). Except when the proposer
      had gathered nothing at all, which is the counterexample of
      ``test_a_lone_proposer_that_dies_leaves_no_survivor_split`` below.
    """
    for seed in range(cases(400)):
        rng = random.Random(seed)
        world = rng.randint(1, 6)
        network = _Network(rng, world)
        store = LossyStore(random.Random(seed + 2_000_000), failure=0.2)
        order = list(range(world))
        rng.shuffle(order)
        first_dies = rng.random() < 0.5
        outcomes, members = _play_round(network, store, order, first_dies)

        context = "seed %d, order %s, %s, outcomes %s" % (seed, order, network.describe(), outcomes)
        assert members is not None, context
        lone_proposer_died = first_dies and not network.got[order[0]]
        for rank, outcome in outcomes.items():
            assert outcome[0] != "crash", "%s: rank %d left the round early" % (context, rank)
            if rank in network.dead or (lone_proposer_died and outcome[0] == "split"):
                continue
            assert outcome[0] != "split", "%s: rank %d survived and split" % (context, rank)
            if members:
                assert outcome == ("applied", members), "%s: rank %d" % (context, rank)
            else:
                assert outcome == ("abandoned",), "%s: rank %d" % (context, rank)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "GPU-568 finding: a proposer that gathered nothing names itself without "
        "waiting for anyone to take its report (_collect_round asks wait_served "
        "only when `received` is not empty). Two nodes, every gather failing: "
        "rank 1 decides [1], applies it and dies; rank 0 must apply [1], cannot "
        "get rank 1's report from anyone and raises RoundSplitError, with no "
        "live node left holding the run. Deliberate trade-off: waiting on "
        "unreachable peers stalled node-replacement and failover rounds."
    ),
)
def test_a_lone_proposer_that_dies_leaves_no_survivor_split(no_waiting):
    network = _Network(random.Random(0), 2)
    network.contribution_fails = {0: False, 1: False}
    network.publish_fails = {0: False, 1: False}
    network.gather_fails = {0: True, 1: True}
    network.offered = {0: True, 1: True}
    network.got = {0: set(), 1: set()}
    network.served = {0: set(), 1: set()}
    network.held = {0: {0}, 1: {1}}
    outcomes, members = _play_round(network, FakeStore(), [1, 0], first_dies=True)
    assert members == [1]
    assert outcomes[0][0] != "split", outcomes


def test_the_run_starts_from_the_furthest_node_whoever_asks_first(no_waiting):
    """GPU-212: nodes resumed from checkpoints of different ages agree on one
    source, and it is the furthest - (round, model steps), lowest rank among
    equals - whatever order they reach the store in. With nodes that never
    said their progress, those that did still agree among themselves."""
    for seed in range(cases(200)):
        rng = random.Random(seed)
        world = rng.randint(1, 6)
        progress = {r: (rng.randint(0, 3), rng.choice([0, 10, 20])) for r in range(world)}
        present = [r for r in range(world) if rng.random() < 0.85] or [0]
        store = FakeStore()
        digest = _job_digest(b"job")
        everyone_spoke = len(present) == world
        for r in present:
            store.set(_exchange.PROGRESS_KEY % (digest, r), json.dumps(list(progress[r])).encode("utf-8"))
        order = list(present)
        rng.shuffle(order)
        sources = {
            r: seed_source(store, b"job", r, world, progress[r], time.monotonic()) for r in order
        }
        context = "seed %d, progress %s, present %s, order %s: %s" % (
            seed, progress, present, order, sources)
        assert len(set(sources.values())) == 1, context
        if everyone_spoke:
            furthest = max(range(world), key=lambda r: (progress[r], -r))
            assert set(sources.values()) == {furthest}, context


def test_a_node_that_could_not_read_its_state_is_healed_or_the_run_refuses(no_waiting):
    """GPU-618: a node whose saved outer state could not be read is never the
    source while one that read its own (or had none) spoke, so the seed round
    hands it that state; when every node is unread, every node refuses rather
    than start from the weights without momentum."""
    for seed in range(cases(200)):
        rng = random.Random(seed)
        world = rng.randint(1, 6)
        progress = {
            r: _exchange.UNREAD if rng.random() < 0.5 else (rng.randint(0, 3), rng.choice([0, 10]))
            for r in range(world)
        }
        store = FakeStore()
        digest = _job_digest(b"job")
        for r in range(world):
            store.set(_exchange.PROGRESS_KEY % (digest, r), json.dumps(list(progress[r])).encode("utf-8"))
        order = list(range(world))
        rng.shuffle(order)
        context = "seed %d, progress %s, order %s" % (seed, progress, order)
        if all(p == _exchange.UNREAD for p in progress.values()):
            for r in order:
                with pytest.raises(RuntimeError, match="could read"):
                    seed_source(store, b"job", r, world, progress[r], time.monotonic())
            continue
        sources = {r: seed_source(store, b"job", r, world, progress[r], time.monotonic()) for r in order}
        assert len(set(sources.values())) == 1, context
        assert progress[next(iter(sources.values()))] != _exchange.UNREAD, context


def test_a_rendezvous_that_is_gone_is_asked_once_and_never_guessed_past(no_waiting, monkeypatch):
    """GPU-229, over random waits: a store failing with a closed connection is
    called once, never again, and the node stops - saying the store stopped
    answering when that is what ended the wait, and that it could not read
    the decision when the round's deadline came first."""

    class DistNetworkError(RuntimeError):
        pass

    for seed in range(cases(100)):
        rng = random.Random(seed)
        lost_after = rng.uniform(0.0, 5.0)
        budget = rng.uniform(0.0, 5.0)
        monkeypatch.setattr(_exchange, "STORE_LOST_AFTER", lost_after)
        calls = []

        class Gone:
            def compare_set(self, key, expected, desired):
                calls.append(key)
                raise DistNetworkError("Broken pipe")

        with pytest.raises(RoundSplitError) as raised:
            decide_round(Gone(), b"job", 3, 0, {0}, time.monotonic() + budget)
        context = "seed %d, store lost after %.3f s, budget %.3f s" % (seed, lost_after, budget)
        assert len(calls) == 1, context
        expected = "stopped answering" if lost_after < budget - 0.05 else "could not read"
        if abs(lost_after - budget) > 0.05:
            assert expected in str(raised.value), "%s: %s" % (context, raised.value)


def test_racing_proposals_of_h_leave_every_node_on_one_h(no_waiting):
    """GPU-231: whichever node's measurement reaches the store first, every
    node takes the same H for the next round, and it is one that was proposed."""
    for seed in range(cases(30)):
        rng = random.Random(seed)
        world = rng.randint(1, 8)
        proposals = {r: rng.randint(1, 4000) for r in range(world)}
        store = LossyStore(random.Random(seed + 3_000_000))
        answers = {}
        start = threading.Barrier(world)

        def propose(rank):
            start.wait()
            answers[rank] = decide_inner_steps(
                store, b"job", 5, rank, proposals[rank], time.monotonic() + 10
            )

        threads = [threading.Thread(target=propose, args=(r,)) for r in range(world)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)
        context = "seed %d, proposals %s, answers %s" % (seed, proposals, answers)
        assert len(answers) == world and len(set(answers.values())) == 1, context
        assert next(iter(answers.values())) in proposals.values(), context


# -- combine (GPU-121, GPU-122) ------------------------------------------------


def test_combine_does_not_depend_on_the_order_of_anything():
    """The same reports, in any order and with their parameters in any order,
    combine to the same bits under every mode.

    Each node assembles the list as "mine, then whoever answered", and a
    peer's delta comes back from the store in the store's order: both orders
    differ on every node by construction. The parameter order once made every
    round on a 96-tensor model raise (GPU-122); the list order once made each
    node average the same set to different last bits, which then accumulate
    (GPU-121). Node names are distinct, as ranks are in a run.
    """
    for seed in range(cases(150)):
        rng = random.Random(seed)
        generator = torch.Generator().manual_seed(seed)
        names = ["p%d" % i for i in range(rng.randint(1, 6))]
        shapes = {name: tuple(rng.randint(1, 4) for _ in range(rng.randint(0, 2))) for name in names}
        reports = []
        for node in range(rng.randint(1, 5)):
            delta = {
                name: torch.randn(shapes[name], generator=generator) * 10 ** rng.uniform(-6, 3)
                for name in names
            }
            reports.append(("n%d" % node, rng.randint(1, 50), delta))

        def assembled(shuffle):
            listed = list(reports)
            if shuffle:
                rng.shuffle(listed)
            made = []
            for node, steps, delta in listed:
                keys = list(delta)
                if shuffle:
                    rng.shuffle(keys)
                made.append(Contribution(delta={k: delta[k] for k in keys}, steps=steps, node=node))
            return made

        for mode in COMBINE_MODES:
            reference = combine(assembled(False), mode)
            for _ in range(3):
                other = combine(assembled(True), mode)
                assert set(other) == set(reference), "seed %d, mode %s" % (seed, mode)
                for name in names:
                    assert torch.equal(other[name], reference[name]), (
                        "seed %d, mode %s, %s: %s against %s, shapes %s"
                        % (seed, mode, name, other[name], reference[name], shapes)
                    )


def test_float_buffers_are_exactly_the_floating_ones_a_checkpoint_carries():
    """Warned about: the floating-point buffers in the state dict. Not an
    integer counter, not a non-persistent mask that is the same on every node
    by construction, not a buffer registered as None."""
    for seed in range(cases(200)):
        rng = random.Random(seed)
        module = torch.nn.Module()
        expected = []
        for index in range(rng.randint(0, 5)):
            name = "b%d" % index
            kind = rng.choice(["float", "half", "int", "bool", "none"])
            persistent = rng.random() < 0.6
            value = {
                "float": torch.zeros(2), "half": torch.zeros(2, dtype=torch.float16),
                "int": torch.zeros(2, dtype=torch.long), "bool": torch.zeros(2, dtype=torch.bool),
                "none": None,
            }[kind]
            module.register_buffer(name, value, persistent=persistent)
            if kind in ("float", "half") and persistent:
                expected.append(name)
        if rng.random() < 0.5:
            child = torch.nn.BatchNorm1d(3)
            module.add_module("norm", child)
            expected += ["norm.running_mean", "norm.running_var"]
        assert sorted(float_buffers(module)) == sorted(expected), "seed %d" % seed


# -- H, and the clock it is measured with (GPU-282, GPU-283, GPU-521) --------


def test_an_automatic_h_leaves_the_run_its_rounds_and_aims_at_its_share():
    """``next_inner_steps`` over random rounds:

    - never above the ceiling, and the ceiling from ``rounds_ceiling`` leaves
      a run of known length at least its remaining minimum of rounds
      (GPU-282);
    - a changed H stays inside ``[low, high]`` and moves at most twice or half
      unless a bound forces more;
    - with the measurement usable and nothing clamping, the H returned is the
      one at which the training waits ``share`` of the round - blocking
      ``N / (c H + N) = share``, overlapped ``(N - c H) / N = share`` -
      within rounding and the deadband; and with ``outer_overlap`` a share of
      0 is usable, the H whose training just outlasts the network (GPU-283).
    """
    for seed in range(cases(3000)):
        rng = random.Random(seed)
        current = rng.randint(1, 3000)
        low = rng.randint(1, 64)
        high = rng.randint(low, 4000)
        overlap = rng.random() < 0.5
        share = rng.choice([0.0, 0.1, 0.25, 0.5, 0.9, rng.random()])
        per_step = 10 ** rng.uniform(-3, 0)
        steps = rng.randint(0, 2000)
        network = rng.choice([0.0, 10 ** rng.uniform(-2, 3)])
        if rng.random() < 0.5 and share < 1:
            # Aimed: a network whose share's H lands near the current one, so
            # the clamps leave it alone and the formula itself is checked.
            # Left to chance the window is hit too rarely to see GPU-283.
            aim = current * rng.uniform(0.5, 2.0)
            network = aim * per_step * (1 if overlap else share) / (1 - share)
        known = rng.random() < 0.6
        steps_left = rng.randint(0, 100_000) if known else None
        min_rounds = rng.randint(0, 8)
        done = rng.randint(0, 10)
        ceiling = rounds_ceiling(steps_left, done, min_rounds)
        got = next_inner_steps(
            current, trained_seconds=per_step * steps, trained_steps=steps,
            network_seconds=network, overlap=overlap, share=share, low=low,
            high=high, ceiling=ceiling,
        )
        context = (
            "seed %d: current %d, low %d, high %d, overlap %s, share %r, per step %r, "
            "steps %d, network %r, steps left %r, min rounds %d, done %d, ceiling %r -> %d"
            % (seed, current, low, high, overlap, share, per_step, steps, network,
               steps_left, min_rounds, done, ceiling, got)
        )
        assert got >= 1, context
        if ceiling is not None:
            assert got <= ceiling, context
            still = max(1, min_rounds - done)
            if min_rounds > 0 and steps_left >= still:
                assert steps_left // got >= still, context
        if ceiling is None and got != current:
            assert low <= got <= high, context
            assert got <= round(current * 2) or got == low, context
            assert got >= round(current / 2) or got == high, context

        usable = steps > 0 and network > 0 and (0 < share < 1 or (overlap and share == 0))
        if not usable or ceiling is not None:
            continue
        target = network * (1 - share) / (per_step if overlap else per_step * share)
        inside = max(current / 2, low) <= target <= min(current * 2, high)
        if inside:
            assert abs(got - target) <= max(0.5, 0.1 * current) + 1e-9, (
                "%s; the share's H is %.2f" % (context, target)
            )


def test_a_round_s_wait_never_counts_as_training(monkeypatch):
    """``trained_seconds`` is the clock since the round opened less what it
    stood still for a round in flight, over random histories of training,
    stalls, steps, applied and abandoned rounds (GPU-521). With it, the
    step count of the open round, the round number and the model's step axis
    follow the same history."""
    from ravex._dist import outer as _outer

    clock = [1000.0]
    monkeypatch.setattr(_outer, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    for seed in range(cases(200)):
        rng = random.Random(seed)
        torch.manual_seed(seed)
        loop = OuterLoop(torch.nn.Linear(2, 2), inner_steps=10, lr=1.0, momentum=0.0, nesterov=False)
        trained, steps, rounds, model_steps = 0.0, 0, 0, 0
        history = []
        for _ in range(rng.randint(1, 40)):
            event = rng.choice(["train", "train", "stall", "step", "step", "apply", "abandon"])
            amount = rng.uniform(0.0, 30.0)
            history.append((event, round(amount, 3)))
            if event == "train":
                clock[0] += amount
                trained += amount
            elif event == "stall":
                clock[0] += amount
                loop.stalled(amount)
            elif event == "step":
                loop.record_step()
                steps += 1
            elif event == "apply":
                counts = [steps] + [rng.randint(0, 20) for _ in range(rng.randint(0, 3))]
                zero = {name: torch.zeros_like(value) for name, value in loop.outer.items()}
                loop.apply_combined(zero, counts)
                model_steps += sum(counts)
                trained, steps, rounds = 0.0, 0, rounds + 1
            else:
                loop.abandon_round()
                trained, steps, rounds = 0.0, 0, rounds + 1
            context = "seed %d, history %s" % (seed, history)
            assert loop.trained_seconds() == pytest.approx(trained, abs=1e-6), context
            assert loop.steps_this_round == steps, context
            assert loop.round_number == rounds, context
            assert loop.model_steps == model_steps, context


# -- what goes on the wire (GPU-118, GPU-139, GPU-521) ---------------------------


def _exhaustive_blocks(fmt, anchor_code, codes, exponents):
    """Every ``code`` at every exponent, as encoded blocks.

    Each block holds ``anchor_code`` - the format's largest magnitude - first,
    so that re-encoding the decoded block finds the same exponent, then as
    many of ``codes`` as fit, then zeros.
    """
    per_block = fmt.group - 1
    chunks = [codes[i : i + per_block] for i in range(0, len(codes), per_block)]
    elements, scale_bytes, where = [], [], []
    for exponent in exponents:
        for chunk in chunks:
            block = [anchor_code] + list(chunk) + [0] * (per_block - len(chunk))
            elements.append(block)
            scale_bytes.append(exponent + 127)
            where.append((exponent, [anchor_code] + list(chunk)))
    codes_tensor = torch.tensor(elements, dtype=torch.uint8).reshape(-1)
    if fmt.bits == 4:
        codes_tensor = codes_tensor[0::2] | (codes_tensor[1::2] << 4)
    return codes_tensor, torch.tensor(scale_bytes, dtype=torch.uint8), where


@pytest.mark.parametrize("name", ["fp4_block", "fp8_block"])
def test_every_code_decodes_to_a_value_that_encodes_back_to_it(name):
    """Exhaustion over the codes and every exponent a finite block can have.

    Each decoded value is representable, so encoding it again gives the same
    code byte for byte - negative zero included, which fp4 once flattened to
    +0 against the hardware conversion (GPU-139) - and the same exponent.
    fp8's two NaN codes are not something ``encode`` writes, so they are not
    in the domain; exponents stop where the format's largest magnitude times
    the scale is still a finite float32.
    """
    fmt = quant.FORMATS[name]
    if fmt.bits == 4:
        anchor, codes, top = 7, list(range(16)), 125
    else:
        anchor, codes, top = 0x7E, [c for c in range(256) if c not in (0x7F, 0xFF)], 119
    encoded, exponents, where = _exhaustive_blocks(fmt, anchor, codes, range(-126, top + 1))
    numel = len(where) * fmt.group
    values = quant.decode(encoded, exponents, fmt, (numel,), torch.float32)
    assert torch.isfinite(values).all()
    again, again_exponents = quant.encode_torch(values, fmt)
    assert torch.equal(again_exponents, exponents), "an exponent moved"
    if not torch.equal(again, encoded):
        byte = int((again != encoded).nonzero()[0])
        per_block = fmt.group * fmt.bits // 8
        exponent, block = where[byte // per_block]
        pytest.fail(
            "%s at exponent %d, block codes %s: byte %d re-encoded as %#x, was %#x"
            % (name, exponent, block, byte % per_block, int(again[byte]), int(encoded[byte]))
        )


def _grid(fmt):
    """Every magnitude a code of ``fmt`` decodes to at scale 1, as float64."""
    if fmt.bits == 4:
        return quant._FP4_VALUES.to(torch.float64)
    codes = torch.tensor([c for c in range(0x7F)], dtype=torch.uint8)
    return codes.view(torch.float8_e4m3fn).to(torch.float64)


def _random_tensor(rng, generator):
    numel = rng.randint(1, 300)
    values = torch.randn(numel, generator=generator, dtype=torch.float64)
    values *= 10 ** torch.empty(numel, dtype=torch.float64).uniform_(-rng.uniform(0, 30), rng.uniform(0, 30), generator=generator)
    picks = torch.rand(numel, generator=generator)
    values[picks < 0.05] = 0.0
    values[(picks >= 0.05) & (picks < 0.1)] = -0.0
    # Ties of the fp4 grid at a common scale, to exercise ties-to-even.
    ties = (picks >= 0.1) & (picks < 0.3)
    bounds = quant._FP4_BOUNDS.to(torch.float64)
    chosen = bounds[torch.randint(len(bounds), (int(ties.sum()),), generator=generator)]
    signs = torch.where(torch.rand(len(chosen), generator=generator) < 0.5, -1.0, 1.0).to(torch.float64)
    values[ties] = chosen * signs * 2.0 ** rng.randint(-20, 20)
    return values.to(torch.float32)


@pytest.mark.parametrize("name", ["fp4_block", "fp8_block"])
def test_a_round_trip_is_nearest_sign_preserving_and_idempotent(name):
    """For random tensors - many magnitudes, zeros of both signs, ties, sizes
    that leave a padded block:

    - each element comes back as the nearest value its block's scale can
      represent (the grid is checked whole, in float64);
    - its sign survives, a small negative that rounds to nothing included
      (GPU-139);
    - and what came back goes through a second time unchanged, bit for bit:
      a value on the wire is a value the wire carries.
    """
    fmt = quant.FORMATS[name]
    grid = _grid(fmt)
    grid = torch.cat([grid, -grid])
    for seed in range(cases(150)):
        rng = random.Random(seed)
        generator = torch.Generator().manual_seed(seed)
        x = _random_tensor(rng, generator)
        codes, exponents = quant.encode_torch(x, fmt)
        back = quant.decode(codes, exponents, fmt, x.shape, torch.float32)
        context = "seed %d, %s" % (seed, name)

        scale = torch.ldexp(torch.ones(len(exponents), dtype=torch.float64),
                            exponents.to(torch.int64) - 127)
        per_element = scale.repeat_interleave(fmt.group)[: x.numel()]
        candidates = grid[None, :] * per_element[:, None]
        nearest = (candidates - x.double()[:, None]).abs().min(dim=1).values
        error = (back.double() - x.double()).abs()
        worst = int((error - nearest).argmax())
        assert bool((error <= nearest).all()), "%s: element %d, %r came back %r, nearest is %r away" % (
            context, worst, x[worst].item(), back[worst].item(), nearest[worst].item())

        flipped = (torch.signbit(back) != torch.signbit(x)).nonzero()
        assert len(flipped) == 0, "%s: %r came back %r" % (
            context, x[flipped[0]].item(), back[flipped[0]].item())

        twice = quant.roundtrip(back, fmt)
        assert torch.equal(twice.view(torch.int32), back.view(torch.int32)), context


@pytest.mark.parametrize("name", ["fp4_block", "fp8_block"])
def test_error_feedback_carries_exactly_what_the_wire_dropped(name):
    """Over random histories of rounds (GPU-139, GPU-521):

    - each round, what went on the wire plus the residual kept is what was
      sent, exactly - no float32 rounding in the subtraction, since a value
      and its nearest representable never differ by more than a factor two
      or have opposite signs;
    - over the rounds, the deltas published plus the last residual add up to
      the deltas trained: nothing is lost, only late by a round, up to the
      float32 rounding of adding the residual in.
    """
    fmt = quant.FORMATS[name]
    for seed in range(cases(40)):
        rng = random.Random(seed)
        generator = torch.Generator().manual_seed(seed)
        loop = OuterLoop(torch.nn.Linear(3, 2), inner_steps=1)
        shapes = {"weight": (2, 3), "bias": (2,)}
        trained = {k: torch.zeros(s, dtype=torch.float64) for k, s in shapes.items()}
        published = {k: torch.zeros(s, dtype=torch.float64) for k, s in shapes.items()}
        rounds = rng.randint(1, 30)
        for number in range(rounds):
            magnitude = 10 ** rng.uniform(-6, 1)
            delta = {k: torch.randn(s, generator=generator) * magnitude for k, s in shapes.items()}
            sent = loop.with_residual(delta)
            wire = {k: quant.roundtrip(v, fmt) for k, v in sent.items()}
            loop.keep_residual(sent, wire)
            for k in shapes:
                assert torch.equal(wire[k] + loop.residual[k], sent[k]), (
                    "seed %d round %d, %s: sent %s, wire %s" % (seed, number, k, sent[k], wire[k]))
                trained[k] += delta[k].double()
                published[k] += wire[k].double()
        for k in shapes:
            lost = (published[k] + loop.residual[k].double() - trained[k]).abs().max().item()
            bound = rounds * 2 ** -23 * max(trained[k].abs().max().item(), magnitude) * 4
            assert lost <= bound, "seed %d, %s: %r lost over %d rounds" % (seed, k, lost, rounds)


def test_a_report_that_cannot_be_read_back_raises_instead_of_averaging_uncast(tmp_path):
    """GPU-618: averaging the uncast delta parts this node from its peers by a
    quantization error, for good. Raising takes it out of the round."""
    from ravex._dist import report as _report
    from ravex._dist.exchange import DeltaExchange

    exchange = DeltaExchange(0, FakeStore(), root=str(tmp_path), node="n0", save_dtype="bf16")
    delta = {"p": torch.ones(4)}
    with pytest.raises(Exception):
        exchange.as_published(delta, 1, _report.expectation(delta))


@pytest.mark.parametrize("save_dtype", ["bf16", "fp8_block", "fp4_block"])
def test_a_node_averages_its_own_delta_as_its_peers_read_it(tmp_path, save_dtype):
    """GPU-118: with a cast on the wire, ``as_published`` is the report a peer
    reads, bit for bit, never the delta the node computed. One local
    ``DeltaExchange`` writing to its own disk; no listener, no peer."""
    pytest.importorskip("moonclip")
    from ravex._dist import report as _report
    from ravex._dist.exchange import DeltaExchange

    exchange = DeltaExchange(0, FakeStore(), root=str(tmp_path), node="n0", save_dtype=save_dtype)
    for seed in range(cases(6)):
        rng = random.Random(seed)
        generator = torch.Generator().manual_seed(seed)
        delta = {
            "p%d" % i: torch.randn(rng.randint(1, 300), generator=generator) * 10 ** rng.uniform(-5, 1)
            for i in range(rng.randint(1, 3))
        }
        expected = _report.expectation(delta)
        number = seed + 1
        exchange.publish(delta, number, 1)
        mine = exchange.as_published(delta, number, expected)
        peers = _report.read_round(exchange.mine_path, number, expected).delta
        for name in delta:
            assert torch.equal(mine[name], peers[name]), "seed %d, %s, %s" % (seed, save_dtype, name)
