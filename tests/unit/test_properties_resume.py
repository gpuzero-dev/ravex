"""Properties of the resume, the cadence warning and the audit fingerprints (GPU-568).

Every bug fixed in these three places becomes a property here: instead of the
one history that showed the bug, a seeded loop over many random ones - stores
with random steps that will not read, ranks killed at random points, random
records of each rank's random state, random handoff timings - and the rule the
fix stood for, checked on each. A failure names the seed and the history that
broke it, so it can be replayed by hand.

No ``hypothesis``: Ravex takes no dependency for its tests, and a seeded loop
over ``random.Random(seed)`` is enough to find what a hand-picked case misses.
The defaults keep this file under about fifteen seconds; set
``RAVEX_PROPERTY_CASES`` for a longer hunt (it multiplies every loop's count),
read when the module is imported because the suite's ``isolated_env`` fixture
clears every ``RAVEX_*`` variable before each test.

Several ranks are played by threads of this one process, with the collectives
replaced by a barrier (:class:`World`): what is checked is which step the ranks
choose and that they take the same collectives in the same order - a rank that
leaves the agreement early breaks the barrier and fails the case - not the
transport, which ``tests/distributed`` covers.
"""

from __future__ import annotations

import os
import random
import threading
from types import SimpleNamespace

import pytest
import torch

import ravex._dist.collectives as collectives
from ravex import _rank_rng
from ravex._config import RavexConfig
from ravex._resume import ResumeManager, ResumeStepMissing

from test_resume import FakeRegistry

#: How much longer than the default to hunt: 1 is the default, 20 a long run.
_SCALE = max(1, int(os.environ.get("RAVEX_PROPERTY_CASES", "1") or 1))


def cases(default: int) -> int:
    return default * _SCALE


# ─── a store resume reads ───────────────────────────────────────────


class Store:
    """One rank's store as the resume sees it: steps, which are deltas, which
    bytes are damaged.

    A delta reads through its base, the newest full at or before it - every
    delta of a window is written against the same full since GPU-209 - so a
    damaged full makes every delta of its window unreadable too, and a damaged
    delta only itself. That is the store GPU-241's fallback was written for.
    """

    def __init__(self, steps, deltas, damaged, rng_of=None):
        self.steps = sorted(steps)
        self.deltas = set(deltas) & set(self.steps)
        self.damaged = set(damaged)
        self.rng_of = rng_of
        self.loaded = []

    def base(self, step):
        fulls = [s for s in self.steps if s <= step and s not in self.deltas]
        return fulls[-1] if fulls else None

    def readable(self, step):
        if step not in self.steps or step in self.damaged:
            return False
        return step not in self.deltas or self.base(step) not in self.damaged

    def has_checkpoint(self):
        return bool(self.steps)

    def latest_step(self):
        return self.steps[-1] if self.steps else None

    def known_steps(self):
        return list(self.steps)

    def delta_steps(self):
        return sorted(self.deltas)

    def load_step(self, step):
        self.loaded.append(step)
        if step not in self.steps:
            return None
        if not self.readable(step):
            raise RuntimeError("integrity error in step %d" % step)
        # Rank 0's random state, as a checkpoint rank 0 wrote for everybody
        # carries (GPU-548).
        return {"ravex_version": 1, "step": step, "models": {}, "sharded": {}, "rng": {"of": 0}}

    def load_latest(self):
        return self.load_step(self.steps[-1]) if self.steps else None


def _layout(rng):
    """Checkpoint steps, oldest first, and which of them are deltas. The
    first is always a full: a store never holds a delta without its base."""
    steps, deltas = [], set()
    step = rng.randint(1, 5)
    for i in range(rng.randint(1, 12)):
        steps.append(step)
        if i and rng.random() < 0.65:
            deltas.add(step)
        step += rng.randint(1, 4)
    return steps, deltas


def _damage(rng, steps):
    """Half the time the newest few writes cut short, as a full disk leaves
    them; and any step at all now and then, as a bad copy does."""
    damaged = set()
    if steps and rng.random() < 0.5:
        damaged |= set(steps[len(steps) - rng.randint(0, min(3, len(steps))):])
    damaged |= {s for s in steps if rng.random() < 0.2}
    return damaged


def _skipped_by_the_window_rule(stores, step, chosen):
    """Whether resume may pass over ``step`` though every rank reads it.

    GPU-241's one deliberate shortcut: after two deltas in a row that will not
    read, the rest of their window is skipped to its base, because they share
    that base and it is the likely cause. So a readable step newer than the one
    chosen is allowed only if it is a delta whose window, on some rank, holds
    two deltas that were tried and failed.
    """
    for store in stores:
        if step not in store.deltas:
            continue
        base = store.base(step)
        failed = {
            d for d in store.loaded
            if d in store.deltas and d > chosen and store.base(d) == base and not store.readable(d)
        }
        if len(failed) >= 2:
            return True
    return False


# ─── several ranks in one process ───────────────────────────────────


class World:
    """The collectives resume takes, over threads and a barrier.

    Each rank posts its value, everyone waits, everyone reads all of them. A
    rank that skips a collective the others take leaves them at the barrier,
    which times out and breaks: the case then fails as a desynchronised resume,
    the failure GPU-111 and GPU-241 were about.
    """

    def __init__(self, size):
        self.size = size
        self._barrier = threading.Barrier(size, timeout=10)
        self._values = [None] * size
        self._local = threading.local()

    def _gather(self, value):
        self._values[self._local.rank] = value
        self._barrier.wait()
        out = list(self._values)
        self._barrier.wait()
        return out

    def agree_on_step(self, local):
        return min(int(v) for v in self._gather(int(local)))

    def all_ranks_agree(self, ok):
        return all(self._gather(bool(ok)))

    def gather_visible_stores(self, mine):
        return self._gather(mine)

    def get_rank(self):
        return getattr(self._local, "rank", 0)

    def get_world_size(self):
        return self.size

    def install(self, monkeypatch):
        for name in ("agree_on_step", "all_ranks_agree", "gather_visible_stores", "get_rank", "get_world_size"):
            monkeypatch.setattr(collectives, name, getattr(self, name))

    def run(self, each):
        """``each(rank)`` on every rank at once; ``[(result, exception)]``."""
        out = [(None, None)] * self.size

        def body(rank):
            self._local.rank = rank
            try:
                out[rank] = (each(rank), None)
            except BaseException as exc:  # noqa: BLE001 - reported per rank
                out[rank] = (None, exc)
                self._barrier.abort()

        threads = [threading.Thread(target=body, args=(rank,)) for rank in range(self.size)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)
        return out


def _resume(manager, **kwargs):
    """``(restored step or None, the exception or None)``."""
    try:
        resumed = manager.try_resume(**kwargs)
    except RuntimeError as exc:
        return None, exc
    return (manager.restored_step if resumed else None), None


# ─── 1. which step a resume comes back to ───────────────────────────


def test_a_resume_chooses_the_newest_step_that_reads():
    """One store, the newest checkpoint possibly unreadable (GPU-241).

    The step resumed from reads; no step newer than it reads, but for the
    window rule; each step is tried once, newest first; and when nothing reads
    the caller gets the newest's error, as it did before the fallback.
    """
    for seed in range(cases(400)):
        rng = random.Random(seed)
        steps, deltas = _layout(rng)
        store = Store(steps, deltas, _damage(rng, steps))
        manager = ResumeManager(store, FakeRegistry())
        chosen, error = _resume(manager)
        case = "seed %d: steps=%s deltas=%s damaged=%s tried=%s chose=%s" % (
            seed, steps, sorted(deltas), sorted(store.damaged), store.loaded, chosen,
        )

        assert store.loaded == sorted(set(store.loaded), reverse=True), "tried out of order, " + case
        if chosen is not None:
            assert store.readable(chosen), "resumed from a step that does not read, " + case
        else:
            assert error is not None and "step %d" % steps[-1] in str(error), case
        for step in steps:
            if store.readable(step) and step > (chosen if chosen is not None else -1):
                assert _skipped_by_the_window_rule([store], step, chosen if chosen is not None else -1), (
                    "passed over step %d, which reads, " % step + case
                )


@pytest.mark.xfail(strict=True, reason=(
    "GPU-241's window rule trades a readable step for reads: when a full disk "
    "cuts the two newest deltas, the delta before them is skipped though it "
    "reads, and the resume goes back to the window's base. Deliberate "
    "(_older_readable_candidate), written down here as the counterexample to "
    "'the newest readable step'."
))
def test_the_newest_readable_step_is_always_the_one_resumed():
    store = Store([20, 21, 22, 23], deltas=[21, 22, 23], damaged=[22, 23])
    manager = ResumeManager(store, FakeRegistry())
    assert manager.try_resume() is True
    assert manager.restored_step == 21, "tried %s" % store.loaded


def test_ranks_with_their_own_stores_resume_together_at_a_step_every_one_reads(monkeypatch):
    """Per-rank stores, each rank killed at its own point, each with its own
    damage (GPU-241, GPU-111, the agreement since 0.1).

    Every rank takes the same collectives and ends at the same step; that step
    reads on every rank; no newer step reads on every rank, but for the window
    rule; and nobody resumes past the newest step the slowest rank holds.
    """
    for seed in range(cases(150)):
        rng = random.Random(seed)
        world = World(rng.randint(2, 4))
        world.install(monkeypatch)
        steps, deltas = _layout(rng)
        stores = []
        for _ in range(world.size):
            held = steps[: rng.randint(max(0, len(steps) - 3), len(steps))]
            stores.append(Store(held, deltas, _damage(rng, held)))

        managers = [ResumeManager(store, FakeRegistry()) for store in stores]
        out = world.run(lambda rank: _resume(managers[rank], per_rank=True))
        case = "seed %d: ranks=%s chose=%s" % (seed, [
            dict(steps=s.steps, deltas=sorted(s.deltas), damaged=sorted(s.damaged), tried=s.loaded)
            for s in stores
        ], [o[0] for o in out])

        assert all(exc is None for exc in [o[1] for o in out] + [r[1] for r, _ in out if r]), case
        chosen = {result[0] for result, _ in out}
        assert len(chosen) == 1, "the ranks resumed at different steps, " + case
        (chosen,) = chosen
        if chosen is not None:
            assert all(store.readable(chosen) for store in stores), "a rank cannot read it, " + case
            assert chosen <= min(s.latest_step() for s in stores), case
        floor = chosen if chosen is not None else -1
        for step in steps:
            if step > floor and all(store.readable(step) for store in stores):
                assert _skipped_by_the_window_rule(stores, step, floor), (
                    "passed over step %d, which every rank reads, " % step + case
                )


def _records(rng, steps, world):
    """Which steps each rank recorded its own random state at (GPU-548).

    Rank 0 writes the checkpoint and records at every one; another rank
    records at each checkpoint it reaches, so it holds a prefix of them - all,
    or one or two short when it was killed outright - or nothing, a rank with
    a fresh disk.
    """
    out = [list(steps)]
    for _ in range(1, world):
        if rng.random() < 0.15:
            out.append([])
        else:
            out.append(steps[: len(steps) - rng.choice([0, 0, 1, 2])])
    return out


def _agreed(records, steps):
    """The step GPU-548 agrees on: the oldest of each rank's newest record
    among the store's steps; a rank without any holds nobody back."""
    newest = steps[-1]
    mine = [[s for s in r[-_rank_rng.KEEP:] if s in steps] for r in records]
    return min(m[-1] if m else newest for m in mine)


def test_a_shared_checkpoint_resumes_where_every_rank_has_its_own_random_state(monkeypatch, tmp_path):
    """One store rank 0 writes, each rank's random state beside it (GPU-548),
    some checkpoints unreadable (GPU-241).

    Every rank resumes at the same step, one that reads; that step is the one
    every rank recorded its own state for whenever it reads (when it does not,
    see the xfail after this test); and a rank that recorded one there gets
    its own back, not rank 0's.
    """
    for seed in range(cases(30)):
        rng = random.Random(seed)
        world = World(rng.randint(2, 4))
        world.install(monkeypatch)
        steps, deltas = _layout(rng)
        damaged = _damage(rng, steps) if rng.random() < 0.5 else set()
        records = _records(rng, steps, world.size)
        config = RavexConfig()
        config.storage.path = str(tmp_path / ("s%d" % seed) / "checkpoints")
        for rank, recorded in enumerate(records):
            for step in recorded[-(_rank_rng.KEEP + 1):]:
                _rank_rng.save(config.storage.path, rank, step, {"of": rank})

        stores = [Store(steps, deltas, damaged) for _ in range(world.size)]
        registries = [FakeRegistry() for _ in range(world.size)]
        managers = [ResumeManager(stores[r], registries[r], config) for r in range(world.size)]
        out = world.run(lambda rank: _resume(managers[rank]))
        agreed = _agreed(records, steps)
        case = "seed %d: steps=%s deltas=%s damaged=%s records=%s agreed=%d chose=%s" % (
            seed, steps, sorted(deltas), sorted(damaged), records, agreed, [o[0] for o in out],
        )

        assert all(exc is None for _, exc in out), case
        assert not any(isinstance(r[1], threading.BrokenBarrierError) for r, _ in out if r), case
        chosen = {result[0] for result, _ in out}
        assert len(chosen) == 1, "the ranks resumed at different steps, " + case
        (chosen,) = chosen
        if chosen is None:
            continue
        assert stores[0].readable(chosen), case
        if stores[0].readable(agreed):
            assert chosen == agreed, "not the step every rank has its own state for, " + case
        # When the agreed step does not read, the fallback goes past it: the
        # counterexample is the xfail below, so only the half that holds is
        # asserted here, and the property stays a guard for everything else.
        for rank, recorded in enumerate(records):
            if chosen in recorded[-_rank_rng.KEEP:]:
                assert registries[rank].restored["rng"] == {"of": rank}, (
                    "rank %d got another rank's random state, " % rank + case
                )


@pytest.mark.xfail(strict=True, reason=(
    "GPU-548 + GPU-241: when the step the ranks agreed on (older than the "
    "newest, because a rank killed outright recorded nothing at the newest) "
    "does not read, _fall_back starts again from the newest, not from the "
    "agreed step: it resumes at a step between them, where that rank has no "
    "random state of its own, and the notice names the newest as unreadable "
    "though it was never read."
))
def test_a_fallback_never_goes_past_the_agreed_step(monkeypatch, tmp_path):
    world = World(2)
    world.install(monkeypatch)
    config = RavexConfig()
    config.storage.path = str(tmp_path / "checkpoints")
    for rank, recorded in enumerate([[4, 8, 10, 12], [4, 8]]):
        for step in recorded:
            _rank_rng.save(config.storage.path, rank, step, {"of": rank})
    stores = [Store([4, 8, 10, 12], deltas=[], damaged=[8]) for _ in range(2)]
    managers = [ResumeManager(stores[r], FakeRegistry(), config) for r in range(2)]
    out = world.run(lambda rank: _resume(managers[rank]))
    assert [result[0] for result, _ in out] == [4, 4], "tried %s" % stores[0].loaded


def test_a_named_step_is_resumed_or_refused_never_swapped():
    """``resume_step`` names the step to come back to, and it is either that
    step or an error: never the newest, never the one before (GPU-148, GPU-241)."""
    for seed in range(cases(200)):
        rng = random.Random(seed)
        steps, deltas = _layout(rng)
        store = Store(steps, deltas, _damage(rng, steps))
        named = rng.choice(steps + [steps[-1] + 1, max(0, steps[0] - 1)])
        config = RavexConfig()
        config.resume_step = named
        manager = ResumeManager(store, FakeRegistry(), config)
        case = "seed %d: steps=%s deltas=%s damaged=%s named=%d" % (
            seed, steps, sorted(deltas), sorted(store.damaged), named,
        )
        # The run identity is written beside the store when a named step is
        # resumed; nowhere near the repository.
        manager._settle_run_identity = lambda resumed: None
        try:
            assert manager.try_resume() is True, case
            assert manager.restored_step == named, case
            assert store.readable(named), case
        except ResumeStepMissing:
            assert named not in steps, case
        except RuntimeError:
            assert named in steps and not store.readable(named), case
        assert store.loaded == [named], "another step was read, " + case


# ─── which step is the latest, in a real store ──────────────────────


def test_the_latest_step_is_the_last_saved_after_any_history_of_resumes(tmp_path):
    """A real Moonclip store, random saves, pins and resumes to an older step
    (GPU-530): ``latest_step`` is always the step last saved and the one
    ``load_latest`` restores, never a larger pinned step of a history a resume
    left behind."""
    pytest.importorskip("moonclip")
    from ravex._backends import MoonclipBackend

    for seed in range(cases(15)):
        rng = random.Random(seed)
        config = RavexConfig()
        config.storage.path = str(tmp_path / ("s%d" % seed))
        config.backend = "moonclip"
        config.delta = rng.random() < 0.5
        config.checkpoint_every = rng.randint(2, 5)
        config.keep_last = rng.randint(1, 4)
        config._normalize()
        backend = MoonclipBackend(config)
        history, last = [], 0
        try:
            for _ in range(rng.randint(4, 9)):
                known = backend.known_steps()
                roll = rng.random()
                if roll < 0.25 and known:
                    pinned = rng.choice(known)
                    backend.pin(pinned)
                    history.append(("pin", pinned))
                    continue
                if roll < 0.5 and len(known) > 1:
                    # Often with the newest pinned first: a pin is what keeps
                    # a step of the history the resume leaves in the store,
                    # larger than every step saved after it (GPU-530).
                    if rng.random() < 0.6 and backend.pin(known[-1]):
                        history.append(("pin", known[-1]))
                    last = rng.choice(known[:-1])
                    history.append(("resume", last))
                last += rng.randint(1, 3)
                state = {"ravex_version": 1, "step": last, "models": {"m": {"w": torch.full((8,), float(last))}}}
                backend.save(last, state, {"step": str(last)})
                backend.flush()
                history.append(("save", last))
                case = "seed %d: delta=%s keep_last=%d history=%s steps=%s" % (
                    seed, config.delta, config.keep_last, history, backend.known_steps(),
                )
                assert backend.latest_step() == last, case
                assert backend.load_latest()["step"] == last, case
        finally:
            backend.close()


def test_the_checkpoints_offered_are_the_ones_the_bucket_holds(tmp_path):
    """With a bucket the platform is offered the steps the bucket holds whole,
    none before the first sync (GPU-422); on a disk alone, what is on it; and a
    step written twice is described by its last write, the one ``load_step``
    reads."""
    from ravex._backends import MoonclipBackend

    for seed in range(cases(300)):
        rng = random.Random(seed)
        listed = [
            {"step": rng.randint(1, 10), "is_delta": rng.random() < 0.5, "total_compressed": rng.randint(1, 99)}
            for _ in range(rng.randint(0, 8))
        ]
        remote = rng.random() < 0.6
        there = rng.choice([None, [], sorted(rng.sample(range(1, 12), rng.randint(1, 6)))]) if remote else None
        config = RavexConfig()
        config.storage.path = str(tmp_path)
        if remote:
            config.storage.type = "s3"
            config.storage.bucket = "runs"
        backend = MoonclipBackend.__new__(MoonclipBackend)
        backend._config = config
        backend._manager = SimpleNamespace(list_snapshots=lambda: listed, remote_steps=lambda: there)
        offered = backend.known_checkpoints()
        case = "seed %d: listed=%s remote=%s there=%s offered=%s" % (seed, listed, remote, there, offered)

        local = {entry["step"] for entry in listed}
        expected = sorted(local & set(there or ())) if remote else sorted(local)
        assert [entry["step"] for entry in offered] == expected, case
        for entry in offered:
            last = [s for s in listed if s["step"] == entry["step"]][-1]
            assert (entry["is_delta"], entry["size_bytes"]) == (last["is_delta"], last["total_compressed"]), case


def test_an_empty_store_is_refilled_from_the_bucket_and_a_full_one_never(tmp_path):
    """0.0.4 (07c90de): a machine that came up without its store fetches it
    back from the bucket before anything asks what is on disk; a store that is
    there is never overwritten by a download. Since GPU-618 a bucket that
    cannot be asked stops the run instead of starting it from scratch."""
    from ravex._resume import ResumeRefused
    from ravex._runtime import RavexRuntime

    runtime = RavexRuntime(RavexConfig())
    for seed in range(cases(200)):
        rng = random.Random(seed)
        remote, has, fails = rng.random() < 0.5, rng.random() < 0.5, rng.random() < 0.2
        calls = []

        def has_checkpoint(has=has, fails=fails):
            if fails:
                raise OSError("listing failed")
            return has

        runtime.config.storage.type = "s3" if remote else "local"
        runtime.config.storage.bucket = "runs" if remote else None
        runtime._backend = SimpleNamespace(
            has_checkpoint=has_checkpoint, restore_from_remote=lambda: calls.append(1) or True
        )
        if remote and fails:
            with pytest.raises(ResumeRefused):
                runtime._restore_from_remote_if_empty()
            continue
        runtime._restore_from_remote_if_empty()
        assert bool(calls) == (remote and not has and not fails), (
            "seed %d: remote=%s has=%s listing fails=%s fetched=%s" % (seed, remote, has, fails, bool(calls))
        )


def test_a_copy_cut_off_part_way_is_named_and_a_whole_or_absent_one_is_not(tmp_path):
    """0.0.4 (792db2f): of the ranks nobody holds, the ones whose copy here
    was interrupted are named - exactly those, not a whole copy, not one this
    machine never had."""
    from ravex._dist.replication import COMPLETE_MARKER, REPLICA_DIR
    from ravex._resume import _torn_copy_here

    for seed in range(cases(60)):
        rng = random.Random(seed)
        config = RavexConfig()
        config.storage.type = "local"
        config.storage.path = str(tmp_path / ("s%d" % seed))
        torn = set()
        for rank in range(6):
            kind = rng.choice(["absent", "torn", "whole"])
            if kind == "absent":
                continue
            copy = tmp_path / ("s%d" % seed) / REPLICA_DIR / ("rank_%d" % rank)
            copy.mkdir(parents=True)
            (copy / "manifest.json").write_text("{}", encoding="utf-8")
            if kind == "whole":
                (copy / COMPLETE_MARKER).write_text("ok", encoding="utf-8")
            else:
                torn.add(rank)
        missing = sorted(rng.sample(range(6), rng.randint(0, 6)))
        said = _torn_copy_here(config, missing)
        expected = sorted(torn & set(missing))
        case = "seed %d: torn=%s missing=%s said=%r" % (seed, sorted(torn), missing, said)
        if expected:
            assert "rank(s) %s," % ", ".join(map(str, expected)) in said, case
        else:
            assert said == "", case


# ─── 2. the cadence warning ─────────────────────────────────────────


def test_the_cadence_warning_is_said_once_and_only_when_the_cost_holds():
    """Random runs of handoffs: cheap and expensive stretches, single spikes,
    huge drains and writer waits, a resume at any step.

    The warning comes at most once; never in the first 50 steps of this
    process, counted from its first handoff and not from step 0 (GPU-367);
    never while the average of the last 20 handoffs is under 50 ms (GPU-448)
    or under a fifth of the interval, with ``drain`` never counted and
    ``backpressure`` not counted while Moonclip chooses the saves (GPU-498),
    and every other phase - ``replicate`` among them (aed4287) - counted; and
    always once 20 handoffs in a row past the warm-up clearly cost more.
    """
    from ravex._runtime import RavexRuntime
    from test_runtime_cadence import _Collect

    import logging

    window, after, floor, fraction = 20, 50, 0.05, 0.2
    for seed in range(cases(300)):
        rng = random.Random(seed)
        config = RavexConfig()
        config.checkpoint_every = rng.randint(1, 50)
        config.delta = rng.random() < 0.5
        runtime = RavexRuntime(config)
        collector = _Collect()
        logging.getLogger("ravex").addHandler(collector)
        try:
            excluded = {"drain", "backpressure"} if runtime._saves_every_step() else {"drain"}
            step = first = rng.choice([0, rng.randint(1, 5000)])
            now, samples, warned_at, expensive_run, must_by = 0.0, [], [], 0, None
            stretch = rng.choice(["cheap", "expensive", "tiny", "replicating"])
            for i in range(rng.randint(1, 160)):
                if rng.random() < 0.08:
                    stretch = rng.choice(["cheap", "expensive", "tiny", "replicating"])
                base = {"cheap": 0.02, "expensive": 0.4, "tiny": 0.004, "replicating": 0.004}[stretch]
                phases = {"collect": base * rng.uniform(0.5, 1.5), "store": base * rng.uniform(0, 1)}
                for name in ("drain", "backpressure", "replicate", "flatten"):
                    if rng.random() < 0.3:
                        phases[name] = rng.choice([0.001, 0.03, 2.0]) * rng.random()
                if stretch == "replicating":
                    # A copy pushed to a peer over a slow link, the rest cheap:
                    # the handoff is the replication, and it counts (aed4287).
                    phases["replicate"] = rng.uniform(0.3, 0.6)
                if rng.random() < 0.05:
                    phases["collect"] += 3.0  # one handoff where the writer pushed back
                cost = sum(v for k, v in phases.items() if k not in excluded)
                train = {"cheap": 1.0, "expensive": 0.3, "tiny": 0.008, "replicating": 0.3}[stretch] * rng.uniform(0.5, 1.5)
                started = now + train
                finished = started + sum(phases.values())
                before = len(collector.records)
                runtime._warn_if_cadence_is_expensive(step, started, finished, phases)
                if len(collector.records) > before:
                    warned_at.append(step)
                if i and step - first >= after:
                    samples.append((cost, finished - now))
                    recent = samples[-window:]
                    mean_cost = sum(c for c, _ in recent) / len(recent)
                    mean_interval = sum(t for _, t in recent) / len(recent)
                    over = mean_cost >= floor and mean_cost / mean_interval >= fraction
                    if len(collector.records) > before:
                        assert over, "seed %d: warned at step %d with %.3f s per %.3f s" % (
                            seed, step, mean_cost, mean_interval)
                    clearly = cost >= 1.2 * floor and cost / (finished - now) >= 1.5 * fraction
                    expensive_run = expensive_run + 1 if clearly else 0
                    if expensive_run >= window and must_by is None:
                        must_by = step
                elif len(collector.records) > before:
                    pytest.fail("seed %d: warned at step %d, inside the warm-up from step %d" % (seed, step, first))
                now = finished
                step += rng.randint(1, 3)
            assert len(warned_at) <= 1, "seed %d: warned %d times" % (seed, len(warned_at))
            if must_by is not None:
                assert warned_at and warned_at[0] <= must_by, (
                    "seed %d: 20 expensive handoffs in a row by step %d and nothing said" % (seed, must_by)
                )
        finally:
            logging.getLogger("ravex").removeHandler(collector)


# ─── 3. audit fingerprints ──────────────────────────────────────────


def _tensors_of(snapshot_id):
    """What ``describe()`` reports for a snapshot: a hash that is its own."""
    return [{"name": "w", "shape": [1], "dtype": "float32", "hash_raw": snapshot_id}]


class _Writer:
    """Moonclip's manager as the fingerprints meet it: one save in flight,
    which ``list_snapshots`` does not show until the writer has it (GPU-517,
    GPU-539), and retention of ``keep_last`` applied when a save lands - in
    the background (``async_save``) or before ``save_tensors`` returns."""

    def __init__(self, keep_last, background):
        self.keep_last, self.background = keep_last, background
        self.durable, self.pending = [], None

    def _land(self):
        if self.pending is not None:
            self.durable.append(self.pending)
            self.pending = None
            del self.durable[: -self.keep_last]

    def save_tensors(self, step, tensors, metadata, full=False):
        self._land()
        self.pending = step
        if not self.background:
            self._land()

    def flush(self):
        self._land()

    def list_snapshots(self):
        return [{"step": s, "id": "id%d" % s} for s in self.durable]

    def describe(self, snapshot_id):
        if int(snapshot_id[2:]) not in self.durable:
            raise RuntimeError("no snapshot %s" % snapshot_id)
        return {"tensors": _tensors_of(snapshot_id)}

    def last_queue_wait(self):
        return 0.0


def test_every_audited_step_keeps_a_fingerprint_whatever_retention_removes(tmp_path):
    """Random ``keep_last`` and save sequences, the writer in the background or
    not, the audit entries asked as late as possible - after the whole run: each
    step saved still has its fingerprint, taken before the save after it could
    retain it away (GPU-136), with the writer drained first (GPU-539), armed
    before the first save (GPU-133), and it is that step's own."""
    pytest.importorskip("moonclip")
    from ravex._audit import tensor_fingerprint
    from ravex._backends import MoonclipBackend

    config = RavexConfig()
    config.storage.path = str(tmp_path / "store")
    config.backend = "moonclip"
    config.audit_log = True
    config.delta = False
    config._normalize()
    real = MoonclipBackend(config)
    real.close()
    for seed in range(cases(300)):
        rng = random.Random(seed)
        # Built through __init__ so the fingerprints are armed as a run arms
        # them, then given the stand-in writer.
        backend = MoonclipBackend.__new__(MoonclipBackend)
        backend.__dict__.update(real.__dict__)
        # A copy of what __init__ armed, so a backend that armed nothing
        # before the first save (GPU-133) fails here.
        backend.fingerprints = None if real.fingerprints is None else dict(real.fingerprints)
        backend._last_saved_step = None
        backend._moonclip = SimpleNamespace(
            __version__="test", flatten_state_dict=lambda state, prefix, as_tensors: ({}, None)
        )
        writer = backend._manager = _Writer(rng.randint(1, 4), rng.random() < 0.5)
        saved, step = [], 0
        for _ in range(rng.randint(1, 12)):
            step += rng.randint(1, 5)
            backend.save(step, {}, {})
            saved.append(step)
        # The run's end: the backend is flushed before the trail asks for the
        # last step, which nothing comes after (AuditTrail.close).
        backend.flush()
        found = {s: backend.fingerprint(s)[0] for s in saved}
        case = "seed %d: keep_last=%d background=%s saved=%s found=%s" % (
            seed, writer.keep_last, writer.background, saved, found,
        )
        for s in saved:
            assert found[s] == tensor_fingerprint(_tensors_of("id%d" % s)), case
