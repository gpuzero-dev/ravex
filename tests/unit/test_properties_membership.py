"""GPU-568: joining a run in progress, as a property over random histories.

``test_dist_join.py`` pins each fix of ``ravex._dist.membership`` with the one
interleaving that broke it. Ten fixes in, the interleavings are the problem:
each bug was a race between a joiner's polls and the members' boundaries that
nobody had thought to write down. So this file writes down what must hold
whatever the interleaving, and generates the interleavings: members passing
boundaries in lockstep with a little jitter between them, a joiner polling,
members dying without a word or leaving for good, a member's store failing
for one boundary, the run ending, a node that joined serving the next one.

Single-threaded and on a fake clock, which is what makes it a property and
not a flake. ``join`` reads ``time.monotonic`` and calls ``time.sleep``; here
the sleep is where the members' boundaries happen - every event due before
the joiner wakes runs, in order - so a history is a function of its seed and
a failing seed replays exactly. Rounds of ten milliseconds and rounds longer
than the joiner's deadline (GPU-234) cost the same here: nothing waits.

A history is generated from ``random.Random(seed)``; a failing assertion
prints the seed and the history. ``RAVEX_PROPERTY_CASES`` sets how many are
run (``RAVEX_PROPERTY_CASES=5000`` for a longer hunt).
"""

import heapq
import logging
import os
import random
import re
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from ravex._dist import membership as _membership  # noqa: E402

from test_dist_join import FakeStore, Joiner, Loop  # noqa: E402

CASES = int(os.environ.get("RAVEX_PROPERTY_CASES", "300"))

#: Rank numbers scanned for announcements. Small, because every boundary scans
#: it twice and a history passes thousands; the histories never number past it.
WINDOW = 6

#: How long a dial to a member that is gone costs the joiner: on a machine
#: that has vanished rather than refusing, a dial hangs until its timeout.
DEAD_DIAL = 1.0

#: Store calls the joiner may make without the clock moving. ``join`` sleeps
#: between every two looks at the store; one that does not is the busy loop of
#: GPU-263 (65,711 warnings in a few seconds), which on a fake clock would
#: never end rather than merely spin.
SPIN = 5000


#: Store round trips the joiner makes, at most, between two looks at the run
#: or from its round coming to entering it: what a slow store adds to a bound.
LOOK = 20


class BusyLoop(AssertionError):
    pass


class Clock:
    """The fake clock, and the scheduler the members run on. ``sleep`` runs
    every event due before it wakes, in time order, then moves to its end."""

    def __init__(self):
        self.now = 0.0
        self.events = []
        self.seq = 0
        self.spin = 0

    def monotonic(self):
        return self.now

    def at(self, when, action):
        heapq.heappush(self.events, (when, self.seq, action))
        self.seq += 1

    def sleep(self, seconds):
        self.run_until(self.now + max(0.0, seconds))

    def run_until(self, until):
        self.spin = 0
        while self.events and self.events[0][0] <= until:
            when, _, action = heapq.heappop(self.events)
            self.now = max(self.now, when)
            action()
        self.now = max(self.now, until)


class Counting:
    """The joiner's view of the store: every call counted against the clock,
    and ``trip`` seconds long, during which the members go on passing
    boundaries (GPU-643)."""

    def __init__(self, store, clock, trip=0.0):
        self.store = store
        self.clock = clock
        self.trip = trip
        self.calls = 0

    def __getattr__(self, name):
        method = getattr(self.store, name)

        def call(*args, **kwargs):
            self.calls += 1
            self.clock.spin += 1
            if self.clock.spin > SPIN:
                raise BusyLoop("%d store calls without the clock moving" % self.clock.spin)
            if not self.trip:
                return method(*args, **kwargs)
            self.clock.sleep(self.trip / 2)
            try:
                return method(*args, **kwargs)
            finally:
                self.clock.sleep(self.trip / 2)

        return call


class Blinking:
    """One member's view of the store, which fails every call while ``down``."""

    def __init__(self, store):
        self.store = store
        self.down = False

    def __getattr__(self, name):
        method = getattr(self.store, name)

        def call(*args, **kwargs):
            if self.down:
                raise ConnectionError("store unreachable")
            return method(*args, **kwargs)

        return call


class Node:
    """A member of the run, as the simulation sees it."""

    def __init__(self, sim, rank, joined_at=None):
        self.rank = rank
        self.store = Blinking(sim.store)
        self.membership = _membership.Membership(
            self.store, rank, sim.base, window=WINDOW, clock=sim.clock.monotonic,
        )
        self.loop = Loop(sim.round)
        self.alive = True
        self.left = False
        self.errored = False
        self.joined_at = joined_at
        #: (round, store up, when) for every boundary this node passed.
        self.boundaries = []
        self.passed = None
        sim_exchange = sim.exchange

        class Publishing:
            def publish_state(_, payload, round_number):
                sim_exchange.published[(rank, round_number)] = payload

        self.exchange = Publishing()


class Exchange:
    """Where members publish the outer parameters for a round and the joiner
    fetches them, as ``DeltaExchange.fetch_state`` does: the peers in order,
    a dead one a dial that hangs, a live one without the round a refusal."""

    def __init__(self, sim):
        self.sim = sim
        self.published = {}
        self.fetches = []

    def fetch_state(self, peers, round_number, expectation, deadline):
        self.fetches.append((list(peers), round_number))
        for peer in peers:
            if self.sim.clock.now >= deadline:
                break
            node = self.sim.nodes.get(peer)
            if node is None or not node.alive:
                self.sim.clock.sleep(min(DEAD_DIAL, deadline - self.sim.clock.now))
                continue
            payload = self.published.get((peer, round_number))
            if payload is not None:
                return SimpleNamespace(delta=payload)
        return None


class Sim:
    """One generated history: the run, its members, and the events to come."""

    def __init__(self, seed):
        self.seed = seed
        self.rng = random.Random(seed)
        rng = self.rng
        self.clock = Clock()
        self.store = FakeStore()
        self.exchange = Exchange(self)
        self.base = rng.randint(1, 3)
        # From rounds of a store round trip, where the fresh margin is off and
        # a window counted in rounds closed under the joiner (GPU-263), to
        # rounds longer than the joiner's deadline (GPU-234).
        self.R = rng.choice([0.03, 0.06, 0.3, 1.5, 4.0, 9.0])
        self.deadline = rng.choice([3.0, 10.0, 30.0])
        if self.R < 0.1:
            # Rounds that fast give a wait of a few seconds thousands of
            # boundaries; the deadline that matters there is short anyway.
            self.deadline = 3.0
        self.jitter = rng.choice([0.0, 0.05, 0.2]) * self.R
        self.hiccup = rng.choice([0.0, 0.0, 0.1, 0.3])
        # How far the joiner is from the store, up to another continent. From
        # a generator of its own, so the histories the seeds already gave
        # stay the ones they were.
        self.trip = random.Random("trip %d" % seed).choice([0.0, 0.0, 0.02, 0.3])
        self.round = rng.randint(0, 6)
        self.nodes = {rank: Node(self, rank) for rank in range(self.base)}
        self.log = [
            "base=%d R=%g deadline=%g jitter=%g hiccup=%g round=%d trip=%g"
            % (self.base, self.R, self.deadline, self.jitter, self.hiccup, self.round, self.trip)
        ]
        self.violations = []
        self.announcements = []
        self.ticking = False
        self.last_leave = 0.0

    # ─── the members ─────────────────────────────────────────────────────

    def live(self):
        return [node for node in self.nodes.values() if node.alive]

    def start(self):
        self.ticking = True
        self.clock.at(self.clock.now + self.R, self.tick)

    def tick(self):
        """Boundary ``round`` on every live member, each a moment apart."""
        self.round += 1
        k = self.round
        for node in self.live():
            jit = self.rng.uniform(0.0, self.jitter)
            gap = self.rng.uniform(0.0, min(0.1, self.R / 10))
            down = self.rng.random() < self.hiccup
            self.clock.at(self.clock.now + jit, lambda n=node, d=down: self.serve(n, k, d))
            self.clock.at(self.clock.now + jit + gap, lambda n=node, d=down: self.peers(n, k, d))
        if self.live():
            self.clock.at(self.clock.now + self.R, self.tick)
        else:
            self.ticking = False

    def serve(self, node, k, down):
        if not node.alive:
            return
        node.loop.round_number = k
        # The round in the state itself, so the joiner can be checked to hold
        # the state of the round it enters and no other.
        node.loop.outer = {"w": torch.tensor([float(k), 0.0])}
        node.store.down = down
        try:
            _membership.serve_joins(node.store, node.exchange, node.loop, node.membership)
        except _membership.MembershipError as exc:
            self.relaunch(node, k, exc)
            return
        except Exception:
            # `_before_round` logs it and goes on, and so does the member.
            pass
        finally:
            node.store.down = False
        node.passed = k
        node.boundaries.append((k, not down, self.clock.now))

    def peers(self, node, k, down):
        if not node.alive:
            return
        node.store.down = down
        try:
            node.membership.peers_at(k)
        except _membership.MembershipError as exc:
            self.relaunch(node, k, exc)
            return
        except Exception:
            pass
        finally:
            node.store.down = False
        if down:
            return
        # What the member does next is train the round and publish its report,
        # which is all another member needs to reach the next round and write
        # it on the store. Every joiner it accepted is acknowledged by then
        # (GPU-279).
        for joiner, admit in node.membership.accepted.items():
            if not self.store.check([_membership.ACK_KEY % (node.rank, joiner)]):
                self.violations.append(
                    "rank %d accepted rank %d (round %d) at boundary %d and was "
                    "about to train the round without having acknowledged it"
                    % (node.rank, joiner, admit, k)
                )

    def relaunch(self, node, k, exc):
        """A member that met an announcement too late leaves and rejoins under
        a new number, as ``_runtime`` does: a departure."""
        node.alive = False
        node.left = True
        node.errored = True
        _membership.leave(self.store, node.rank, k)
        self.last_leave = self.clock.now
        self.log.append("t=%.3f rank %d raised at boundary %d: %s" % (
            self.clock.now, node.rank, k, str(exc)[:60]))
        # Meeting an announcement late takes a store that failed at every
        # boundary between the announcement and its round: one that answered
        # at any of them took it in there, in time.
        peer, late = (int(n) for n in re.match(
            r"rank (\d+) announced that it joins at round (\d+)", str(exc)).groups())
        if not self.store.check([_membership.SERVED_KEY % peer]):
            self.violations.append(
                "rank %d raised MembershipError at boundary %d over rank %d, which "
                "never got in: a late announcement stopped a healthy member"
                % (node.rank, k, peer)
            )
        for when, admit, _, who in self.announcements:
            if who != peer or admit != late:
                continue
            answered = [round_ for round_, up, at in node.boundaries
                        if up and at > when and round_ <= admit]
            if answered:
                self.violations.append(
                    "rank %d raised MembershipError at boundary %d over an "
                    "announcement for round %d it could have read at boundary %d"
                    % (node.rank, k, admit, answered[0])
                )

    # ─── events of the history ───────────────────────────────────────────

    def kill(self, rank):
        node = self.nodes[rank]
        if node.alive:
            node.alive = False
            self.log.append("t=%.3f rank %d dies" % (self.clock.now, rank))

    def depart(self, rank):
        node = self.nodes[rank]
        if node.alive:
            node.alive = False
            node.left = True
            _membership.leave(self.store, rank, self.round)
            self.last_leave = self.clock.now
            self.log.append("t=%.3f rank %d leaves" % (self.clock.now, rank))

    def describe(self):
        return "seed %d\n  " % self.seed + "\n  ".join(self.log[:60])


def _recording_announce(sims):
    real = _membership.announce

    def announce(store, rank, admit_round):
        sim = sims[-1]
        passed = [node.passed for node in sim.live() if node.passed is not None]
        observed = _membership.state_round(sim.store)
        sim.announcements.append((sim.clock.now, admit_round, observed, rank))
        sim.log.append("t=%.3f rank %d announces round %d (state at %s, members passed %s)"
                       % (sim.clock.now, rank, admit_round, observed, max(passed, default=None)))
        if passed and admit_round <= max(passed):
            # A joiner never acts on a stale round: what it names has to be
            # read by every member at a boundary still to come (GPU-229).
            sim.violations.append(
                "announced round %d when a member had already passed boundary %d"
                % (admit_round, max(passed))
            )
        real(store, rank, admit_round)

    return announce


class Refusals(logging.Handler):
    """Counts the joiner's 'never acknowledged' verdicts."""

    def __init__(self):
        super().__init__(logging.WARNING)
        self.count = 0

    def emit(self, record):
        if "never acknowledged" in str(record.msg):
            self.count += 1


def one_join(sim, rank, refusals):
    """Run one join on the history and check what it must leave behind."""
    rng = sim.rng
    store = Counting(sim.store, sim.clock, sim.trip)
    joiner = Joiner()
    started = sim.clock.now
    given = started + sim.deadline

    # What happens while it joins: nothing, in a calm history; else deaths,
    # departures, the whole run ending.
    plan = rng.choice(["calm", "calm", "chaos", "ends"])
    if plan == "ends" or (plan == "chaos" and rng.random() < 0.2):
        plan = "ends"
        for node in sim.live():
            when = started + rng.uniform(0.0, sim.deadline)
            sim.clock.at(when, lambda r=node.rank: sim.depart(r))
    elif plan == "chaos":
        for node in sim.live():
            if rng.random() < 0.5:
                when = started + rng.uniform(0.0, sim.deadline)
                action = sim.kill if rng.random() < 0.6 else sim.depart
                sim.clock.at(when, lambda r=node.rank, a=action: a(r))
    if sim.hiccup and plan == "calm":
        plan = "hiccups"
    alive_at_start = [node.rank for node in sim.live()]
    sim.log.append("t=%.3f rank %d joins (%s; live %s)" % (started, rank, plan, alive_at_start))

    refused_before = refusals.count
    announced_before = len(sim.announcements)
    got_in = _membership.join(
        store, sim.exchange, joiner, rank, sim.base, given, window=WINDOW,
    )
    ended = sim.clock.now
    sim.log.append("t=%.3f join returns %s at round %s" % (ended, got_in, joiner.round_number))
    fail = []

    # No busy loop: at most one refusal per announcement, since a joiner
    # refused asks again only once the round has moved (GPU-263).
    refused = refusals.count - refused_before
    announced = len(sim.announcements) - announced_before
    if refused > announced:
        fail.append("%d refusals for %d announcements: the joiner asked again "
                    "without waiting for the round to move" % (refused, announced))

    # Bounded: the deadline given, moved at most by the rounds one join takes
    # (GPU-234), and a dead dial. A round lasts, to the joiner, up to what it
    # spent looking or dialling while the run moved: when the members die
    # meanwhile, it never gets to measure again.
    pace = sim.R * 1.3 + 2 * LOOK * sim.trip + 2 * DEAD_DIAL
    bound = sim.deadline + (_membership.JOIN_MARGIN + 2) * pace + 2 * DEAD_DIAL + 1.0
    if ended - started > bound:
        fail.append("the join lasted %.2f s, past its bound of %.2f s" % (ended - started, bound))

    really_over = all(node.left for node in sim.nodes.values())
    if got_in:
        entered = joiner.round_number
        # It holds what the members published for the round it enters, which
        # carries that round in its first element.
        held = int(joiner.outer["w"][0].item())
        if held != entered:
            fail.append("entered round %d holding the state of round %d" % (entered, held))
        # The acknowledgement precedes the round it enters: every member that
        # marked a round since the one the joiner announced from - alive by
        # that mark, dead or not since - has taken it in, unless it said it
        # left (GPU-406). Counting from the round announced from, and not the
        # one before the admit round, is what keeps a member whose store
        # failed for one boundary waited for (GPU-406, review round 1).
        _, _, since, _ = sim.announcements[-1]
        for node in sim.nodes.values():
            if node.rank == rank or node.left:
                continue
            key = _membership.SERVED_KEY % node.rank
            if not sim.store.check([key]):
                continue
            mark = int(sim.store.get(key).decode("utf-8"))
            if mark >= since and not sim.store.check([_membership.ACK_KEY % (node.rank, rank)]):
                fail.append("entered round %d without the acknowledgement of rank %d, "
                            "which marked round %d, since the round %d it announced from"
                            % (entered, node.rank, mark, since))
        sim.nodes[rank] = Node(sim, rank, joined_at=entered)
        sim.nodes[rank].membership.take_in_joined()
        sim.nodes[rank].membership.peers_at(entered)
        sim.nodes[rank].passed = entered
        if not sim.ticking and sim.live():
            sim.start()
    else:
        # The run over is the training finished, through any `except
        # Exception` a script wraps its step in (GPU-186) - and only a run
        # that is over: a node that joined is in it too (GPU-408).
        says_over = _membership.everyone_left(
            sim.store, _membership.run_members(sim.store, sim.base, rank, WINDOW)
        )
        if says_over != really_over:
            fail.append("the store says the run is %s, the history says %s"
                        % ("over" if says_over else "going on",
                           "over" if really_over else "going on"))
        if says_over:
            escaped = False
            try:
                try:
                    raise _membership.RunOver("every member has finished")
                except Exception:
                    pass
            except _membership.RunOver:
                escaped = True
            if not escaped:
                fail.append("RunOver was swallowed by a script's `except Exception`")
        if really_over:
            # Asked once a second; a run that ended is not waited on (GPU-186).
            last = max(started, sim.last_leave)
            # On a store that takes time the run can end under a joiner about
            # to dial its members for the state, each of them gone.
            slow = 2 * LOOK * sim.trip + len(sim.nodes) * DEAD_DIAL if sim.trip else 0.0
            if ended > last + 1.2 + slow:
                fail.append("the run ended at t=%.2f and the join waited until t=%.2f"
                            % (last, ended))
        elif (plan == "calm" and alive_at_start and sim.R * 1.5 < sim.deadline
              and sim.R > LOOK * sim.trip):
            # A joiner gets in when some member stays in the run throughout -
            # once the run moves within the deadline: ``deadline`` is how long
            # a run that does not move is waited for, and a first round
            # longer than it is one (the documented contract, GPU-234). A
            # member that was there when the join started and left during it
            # is not one that stayed (GPU-568). And the members here never wait
            # for a joiner they took in, as real ones do at its first round, so
            # a round shorter than the joiner's look at the store is over
            # before it can enter it.
            stayed = [rank for rank in alive_at_start if sim.nodes[rank].alive]
            if stayed:
                fail.append("members %s stayed in the run and the joiner never got in"
                            % stayed)

    return fail


def _a_history(seed, sims, refusals):
    sim = Sim(seed)
    sims.append(sim)
    sim.start()
    # Warm up: the members' pace needs two boundaries.
    sim.clock.run_until(sim.R * sim.rng.uniform(2.5, 5.0))

    fail = []
    joins = sim.rng.randint(1, 3)
    for n in range(joins):
        if not sim.live():
            break
        # Between joins, starting nodes and joined ones may die or leave,
        # down to a run whose starting nodes have all been replaced (GPU-408).
        if n:
            for node in list(sim.live()):
                if len(sim.live()) > 1 and sim.rng.random() < 0.4:
                    (sim.kill if sim.rng.random() < 0.5 else sim.depart)(node.rank)
            sim.clock.run_until(sim.clock.now + sim.R * sim.rng.uniform(0.5, 6.0))
        elif sim.rng.random() < 0.3 and len(sim.live()) > 1:
            # A starting node dead before anyone asked to join (GPU-406).
            sim.kill(sim.rng.choice([node.rank for node in sim.live()]))
            sim.clock.run_until(sim.clock.now + sim.R * sim.rng.uniform(0.5, 3.0))
        if not sim.live():
            break
        rank = max(sim.nodes) + 1 + sim.rng.randint(0, 1)
        if rank >= sim.base + WINDOW:
            break
        try:
            fail += one_join(sim, rank, refusals)
        except BusyLoop as exc:
            fail.append(str(exc))
        fail += sim.violations
        sim.violations = []
        if fail:
            break
    return sim, fail


@pytest.fixture
def harness(monkeypatch):
    sims = []
    clock = SimpleNamespace(
        monotonic=lambda: sims[-1].clock.monotonic(),
        sleep=lambda seconds: sims[-1].clock.sleep(seconds),
    )
    monkeypatch.setattr(_membership, "time", clock)
    monkeypatch.setattr(_membership, "announce", _recording_announce(sims))
    refusals = Refusals()
    logger = logging.getLogger("ravex")
    logger.addHandler(refusals)
    try:
        yield sims, refusals
    finally:
        logger.removeHandler(refusals)


def test_every_join_history_keeps_the_membership_invariants(harness):
    """Every invariant of a join at once, over ``CASES`` random histories:

    - a joiner gets in when some member stays in the run throughout, whatever
      the pace (GPU-234, GPU-263), with a starting node dead (GPU-406) or every
      starting node replaced (GPU-408);
    - it enters only with the acknowledgement of every member still passing
      boundaries (GPU-406), and a member acknowledges a joiner before it
      trains the round it accepted it at (GPU-279);
    - it never announces a round a member has already passed (GPU-229), however
      far it is from the store (GPU-643), and no member whose store answered
      raises on meeting an announcement late, nor any member over a joiner that
      never got in;
    - it enters holding the state of the round it enters;
    - a join to a run that ended gives up within about a second and ends the
      training as finished, through a script's ``except Exception``; a run
      with a node still in it never reads as ended (GPU-186, GPU-408);
    - it never spins: one refusal per announcement (GPU-263), and the clock
      moves between any few thousand store calls.
    """
    sims, refusals = harness
    for seed in range(CASES):
        sim, fail = _a_history(seed, sims, refusals)
        assert not fail, "%s\n%s" % ("\n".join(fail[:5]), sim.describe())
