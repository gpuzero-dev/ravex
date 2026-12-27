"""Checkpoint cadence, saving, audit trail, remote restore, and replication ring, extracted from RavexRuntime."""

from __future__ import annotations

from typing import Any, Optional

from ravex import _runtime as _rt_mod


class CheckpointCoordinator:
    """Checkpoint cadence, saving, audit trail, remote restore, and replication ring, extracted from RavexRuntime."""

    def __init__(self, runtime: Any) -> None:
        self._rt = runtime

    def _saves_every_step(self) -> bool:
        """Whether Moonclip chooses the saves between two checkpoints
        (GPU-517): the backend's answer once it is open, and before that the
        configured one's, Moonclip with deltas on. If Moonclip then turns out
        to be unavailable, the fallback answers no from then on."""
        if self._rt._backend is not None:
            return bool(getattr(self._rt._backend, "saves_every_step", False))
        return self._rt.config.backend == "moonclip" and self._rt.config.delta

    def _save_due(self, step: int) -> bool:
        """Whether to save at the end of ``step``.

        In a window Moonclip's choice (GPU-517), asked at every step: how
        often to save between checkpoints is what saving costs, and Moonclip
        is what measures that - the copy, the write, the upload. Otherwise
        every ``checkpoint_every`` steps. Before the backend is open only a
        checkpoint, whose save opens it; Moonclip takes nothing else in its
        first window either.
        """
        if self._rt._backend is not None and self._rt._saves_every_step():
            if self._rt._saves_together() and _rt_mod.get_rank() != 0:
                return self._rt._follow_rank_zero(step)
            return self._rt._backend.wants(step)
        return step % self._rt.config.checkpoint_every == 0

    def _saves_together(self) -> bool:
        """Whether a save here is a collective every rank has to enter.

        A sharded model over several ranks: collecting is a gather, and the
        save ends on a verdict all of them take. Replicated ranks other than 0
        leave `checkpoint` at its first lines, so whatever they decide costs
        nothing.
        """
        return _rt_mod.get_world_size() > 1 and self._rt.registry.has_sharded_models()

    def _follow_rank_zero(self, step: int) -> bool:
        """Moonclip's rule for the saves of a window, with rank 0's numbers (GPU-520).

        Every rank has a Moonclip of its own, and each one's ``every`` follows
        how busy *its* writer was. In a gathered run only rank 0 writes, so
        rank 1 measured an idle writer and came down to a save at every step
        while rank 0 did not: on two RTX 5080 rank 1 entered a checkpoint at a
        step rank 0 went on to the next forward, and the two sat in different
        collectives until NCCL's watchdog killed both, ten minutes later.

        So rank 0 decides, and says so at each checkpoint (see
        `_share_cadence`): a checkpoint is saved, and between two a step is
        saved once ``every`` steps have passed since the last save - the same
        rule as `moonclip/src/cadence.rs`, which is what keeps the two in step.
        Until rank 0 has spoken, ``every`` is the window, as a fresh Moonclip's
        is: nothing but checkpoints.
        """
        every = self._rt._rank_zero_every or self._rt.config.checkpoint_every
        due = self._rt._is_checkpoint_step(step) or (
            self._rt._followed_save is not None and step >= self._rt._followed_save + every
        )
        if due:
            self._rt._followed_save = step
        return due

    def _share_cadence(self) -> None:
        """Hand rank 0's ``every`` to the other ranks, at a checkpoint (GPU-520).

        Rank 0's Moonclip closed the window and chose the next ``every`` when
        it was asked about this checkpoint's step, so what it says here is the
        number for the steps up to the next checkpoint. One small collective
        per checkpoint, where the ranks already meet, rather than one per
        step to agree on each save.
        """
        from ravex._dist.collectives import _broadcast_object, _dist

        mine = None
        if _rt_mod.get_rank() == 0 and self._rt._backend is not None:
            mine = self._rt._backend.cadence()
        every = _broadcast_object(_dist(), mine, src=0)
        if _rt_mod.get_rank() != 0:
            self._rt._rank_zero_every = every

    def _is_checkpoint_step(self, step: int) -> bool:
        """Whether ``step`` is a checkpoint, and not one of the deltas between."""
        return step % self._rt.config.checkpoint_every == 0

    def _ranks_record_own_rng(self) -> bool:
        """Whether rank 0 writes the checkpoint for every rank, so that each one
        keeps its own random state beside it (GPU-548). Not under the outer
        loop, where every node has a store of its own and resumes on its own
        clock."""
        return (
            self._rt.config.track_rng and _rt_mod.get_world_size() > 1
            and not self._rt.config.outer_loop and not self._rt._per_rank_active()
        )

    def checkpoint(self, final: bool = False, emergency: bool = False) -> bool:
        """Collect and hand off a checkpoint. Returns True if one was written.

        Collection runs on the training thread on purpose: the state has to be
        consistent with the step that just finished. The backend copies it and
        writes in the background, so what the loop actually pays for is the
        copy, not the I/O.

        ``emergency`` only adds a metadata flag (see below) — it changes
        nothing about how this function collects or writes state. By the time
        it is called with ``emergency=True``, from
        ``_check_emergency_signal``, every rank that needs to be here already
        is: the flag exists for recovery analysis afterward, not to change
        this function's own safety logic, which does not know or need to know
        why a given call happened.
        """
        if not self._rt._enabled:
            return False

        # Before anything reads the registry, and on every rank: what this
        # checkpoint sees has to still be alive for the final one, which is
        # written after the training function's locals are gone. See
        # `ObjectRegistry.pin_live`.
        if not final:
            self._rt.registry.pin_live()

        # Checked here rather than at activation because at activation there is
        # no model yet to look at. Safe to act on unilaterally despite the rule
        # about one rank switching itself off: this is a property of the
        # DeepSpeed configuration, identical on every rank, so they all reach
        # the same verdict at the same checkpoint and none is left waiting.
        if self._rt.registry.parameters_are_partitioned_away():
            self._rt._disable(
                "the model's parameters are partitioned away from the module - "
                "DeepSpeed ZeRO stage 3 does this, and what is left here is the "
                "right keys with no data behind them. Reaching the real values "
                "needs a gather through DeepSpeed's own machinery, which Ravex "
                "does not drive, so a checkpoint taken from here would restore "
                "nothing while looking like it had worked. Use DeepSpeed's "
                "`engine.save_checkpoint()` for this run; Ravex can read what "
                "it writes (convert_foreign)"
            )
            return False

        # With a sharded model, collecting is a collective: every rank has to
        # call it or the ones that do will block forever waiting for the ones
        # that did not. So the rank gate moves *after* collection — every rank
        # gathers, only rank 0 writes.
        sharded = self._rt.registry.has_sharded_models()
        # Before the rank gate, on every rank and with no peer involved: rank 0
        # alone writes the checkpoint, and its random state is only rank 0's.
        # Each rank keeps its own beside the store for the resume (GPU-548).
        # Only at a checkpoint and on the way out, not at the saves of a delta
        # window: those come at every step on a rank whose own Moonclip writes
        # nothing, and rewriting the file there halved the run's speed. A rank killed outright resumes at the last
        # checkpoint either way, since it writes nothing on the way out.
        if (
            (final or emergency or self._rt.registry.step_count % self._rt.config.checkpoint_every == 0)
            and self._ranks_record_own_rng()
        ):
            from ravex import _rank_rng

            _rank_rng.save(
                self._rt.config.storage.path, _rt_mod.get_rank(), self._rt.registry.step_count,
                self._rt.registry.rng_for_checkpoint(),
            )
            if final:
                # The checkpoint is at the step rank 0 stopped at, which can be
                # the one before or after this rank's. Without a record there
                # the resume goes back to the last periodic checkpoint.
                for near, rng in self._rt.registry.rng_around_stop().items():
                    _rank_rng.save(self._rt.config.storage.path, _rt_mod.get_rank(), near, rng)
        if not sharded and not _rt_mod.is_main_process():
            return False

        step = self._rt.registry.step_count
        if self._rt._last_saved_step == step and not final:
            return False

        started = _rt_mod.time.perf_counter()
        phases: dict = {}
        # `drain` is one `synchronize()`, and its justification for being
        # excluded from the reported cost is that it waits for work the
        # training loop had already queued — true for compute, false for a
        # rank waiting on a peer that is late *because it was checkpointing*.
        # Measured 2026-08-30 on two machines, the same five checkpoints:
        # 34.6 s flat on one rank and 104-139 s on the other, which is not a
        # difference compute explains. A barrier first splits them: what it
        # absorbs is skew, what is left in `drain` after it is queue. See
        # GPU-98. `skew` is not excluded from `cost` below — it is exactly the
        # part of the old `drain` number that was never queued compute.
        #
        # Same guard as the verdict at the end of the save: every rank of a
        # sharded, multi-rank run reaches this line, because `sharded` and
        # `get_world_size()` read the same on every rank. A replicated
        # (non-sharded) job leaves the non-main ranks at the early `return`
        # above, so a barrier here without this guard would send rank 0 alone
        # into a collective the other seven already left — a hang until NCCL
        # times out, not an error. On one rank there is no peer to be skewed
        # from and nothing to measure, so the guard also just skips the cost
        # of a no-op barrier there.
        if sharded and _rt_mod.get_world_size() > 1:
            from ravex._dist.collectives import barrier

            barrier()
            skew_done = _rt_mod.time.perf_counter()
            phases["skew"] = skew_done - started
            started = skew_done
        _rt_mod._drain_accelerator()
        collect_started = _rt_mod.time.perf_counter()
        phases["drain"] = collect_started - started

        # From here to the verdict below there is no early `return`, and that
        # is the point. Every rank of a sharded run is about to enter a
        # collective, so every rank has to come out of it the same way — a
        # rank that leaves early is one the others wait for until NCCL times
        # out. Failures set `ok` and are settled together at the bottom.
        ok = True
        wrote = False
        # Kept because `except` unbinds its name on the way out, and the
        # `fallback_on_error=False` path below wants the original, not a
        # summary of it.
        failure: Optional[BaseException] = None
        try:
            if self._rt.config.sharded_cpu_offload is not None:
                cpu_offload = bool(self._rt.config.sharded_cpu_offload)
            else:
                prefers_device = (
                    bool(getattr(self._rt._backend, "prefers_device_tensors", False))
                    if self._rt._backend is not None
                    else (self._rt.config.backend == "moonclip")
                )
                cpu_offload = not prefers_device
            state = self._rt.registry.collect_state(
                track_rng=self._rt.config.track_rng,
                sharded_layout=self._rt.config.sharded_checkpoints,
                sharded_cpu_offload=cpu_offload,
            )
            phases["collect"] = _rt_mod.time.perf_counter() - collect_started

            # Under its own key on purpose. `models`, `sharded` and `rng` have
            # formats this run's readers understand; a framework's own state is
            # opaque to everything except the adapter that produced it, and
            # mixing it into a tree the reshard walks would make it a shape
            # error waiting for a topology change.
            extra = self._rt._collect_extra_state()
            if extra is not None:
                state["extra"] = extra

            if self._rt._contamination not in (None, False):
                cstate = self._rt._contamination.state_dict()
                if cstate:
                    state["contamination"] = cstate
            elif self._rt._pending_contamination is not None:
                state["contamination"] = self._rt._pending_contamination

            # Under `per_rank` there is nothing on rank 0 to write for the
            # other ranks — each holds its own shard and writes it into its own
            # store. The layout is read back from what was collected rather
            # than from the config: the registry downgrades to a gather when
            # the model cannot be split that way, and then rank 0 is once again
            # the only one holding anything.
            if not self._rt._collected_per_rank(state) and not _rt_mod.is_main_process():
                pass  # nothing of its own to write; still answers below
            else:
                backend = self._rt._backend if self._rt._ensure_backend() else None
                if backend is None:
                    ok = False
                else:
                    metadata = {
                        "step": str(step),
                        "framework": self._rt._framework,
                        "world_size": str(_rt_mod.get_world_size()),
                    }
                    if self._rt.config.run_id:
                        metadata["run_id"] = self._rt.config.run_id
                    # The goodput sums follow the model, so a resume gets them
                    # as they were at this step; in the metadata, not the
                    # state, because they are timings and the audit's
                    # fingerprint is of the state (GPU-522).
                    metadata["goodput"] = _rt_mod.json.dumps(self._rt._goodput.state())
                    if final:
                        metadata["final"] = "true"
                    if emergency:
                        # For recovery analysis, not for resume: nothing reads
                        # this back to make a decision. It says this was
                        # written because a signal came in, not because the
                        # process exited on its own - useful when reading a
                        # manifest after the fact, irrelevant to whether the
                        # checkpoint loads.
                        metadata["emergency"] = "true"

                    phases.update(backend.save(step, state, metadata) or {})
                    wrote = True
                    self._rt._record_audit(backend, step, metadata)
        except Exception as exc:
            _rt_mod.logger.error("Checkpoint at step %d failed: %s", step, exc, exc_info=True)
            ok = False
            failure = exc

        # One rank that cannot write is every rank's problem.
        #
        # This used to be `self._disable("checkpoint failed")`, and `_disable`
        # is per process: a full disk on one node of eight turned that rank
        # off while the other seven stayed on. At the next checkpoint the
        # seven called `collect_state` — a collective — and the eighth
        # returned at the first line and ran ahead into the next forward. The
        # seven then wait for a participant that never comes: NCCL takes half
        # an hour to say so, and all eight GPUs stay allocated and billing
        # while it does. Not a fast error, an expensive hang.
        #
        # So the verdict is taken once, by everyone, and everyone acts on it.
        if sharded and _rt_mod.get_world_size() > 1:
            ok = _rt_mod.all_ranks_agree(ok)
            # Past the verdict every rank of this save is here, whatever it
            # says, so this is where the ranks agree on the saves to come too.
            if not final and self._rt._is_checkpoint_step(step) and self._rt._saves_every_step():
                self._rt._share_cadence()

        if not ok:
            if not self._rt.config.fallback_on_error:
                # The user asked to hear about it rather than be protected
                # from it. Raised after the agreement, so every rank raises —
                # a single rank unwinding out of here is the asymmetry above.
                # A rank whose own save was fine has nothing to re-raise and
                # says so; the rank that failed carries its own traceback.
                if failure is not None:
                    raise failure
                raise RuntimeError(
                    f"Ravex: checkpoint at step {step} failed on another rank"
                )
            # Nothing records the step, so the next checkpoint is a fresh
            # attempt rather than a permanent surrender. `No space left on
            # device` is often gone ten seconds later, and a long run that
            # quietly drops its protection for the hours that remain is the
            # worse outcome. A fault that really is permanent costs one logged
            # attempt per checkpoint — noise, but noise that says the truth.
            _rt_mod.logger.warning(
                "Checkpoint at step %d failed on at least one rank - skipped "
                "on all of them; retrying at the next checkpoint",
                step,
            )
            return False

        self._rt._last_saved_step = step
        # A delta between two checkpoints is a save and nothing else (GPU-209):
        # the replication, the status, the steps reported to a metrics
        # endpoint and the log line belong to the checkpoint, and at every step
        # they would cost the loop and the backend a request each for no
        # reader.
        checkpoint = final or emergency or self._rt._is_checkpoint_step(step)
        replicate_started = _rt_mod.time.perf_counter()
        if checkpoint:
            self._rt._replicate_if_due(step)
        # Named, because on a slow link this *is* the handoff. Measured on two
        # machines with a 100 Mbps link between them: 151s of a 186s handoff,
        # absent from this breakdown and therefore absent from the cadence
        # observation below, which sums what this dict names. It stayed silent
        # while the run spent 64% of its wall time stopped here.
        #
        # On one machine the copy goes over loopback and this reads 0.000s.
        # Worth printing anyway: a phase that costs nothing is the fastest way
        # to rule it out.
        phases["replicate"] = _rt_mod.time.perf_counter() - replicate_started
        # On every rank, the ones that did not write included: past the
        # verdict above they have all waited for the same handoff, so the
        # number is theirs too — and the rank a SIGTERM lands on is anyone's
        # guess. See `_emergency_is_declined`.
        cost = phases.get("skew", 0.0) + (_rt_mod.time.perf_counter() - started)
        self._rt._last_checkpoint_cost = cost
        self._rt._spent["checkpoint"] += cost
        if not wrote:
            return False

        # The breakdown, not just the total: a handoff that costs seconds is
        # seconds the training loop is stopped, and every investigation of one
        # so far has started by re-running the job to find out which phase it
        # was. Two perf_counter calls per phase is a cheap way not to.
        finished = _rt_mod.time.perf_counter()
        _rt_mod.logger.log(
            _rt_mod.logging.INFO if checkpoint else _rt_mod.logging.DEBUG,
            "%s at step %d handed off in %.3fs (%s)",
            "Checkpoint" if checkpoint else "Delta",
            step,
            finished - started,
            ", ".join("%s %.3fs" % item for item in phases.items()),
        )
        self._rt._warn_if_cadence_is_expensive(step, started, finished, phases)
        if checkpoint and not self._rt._announced:
            self._rt._announced = True
            self._rt._announce(
                "first checkpoint at step %d, in %s. Run the same command again after a "
                "crash or a stop and it resumes from the newest"
                % (step, self._rt.config.storage.path)
            )
        if checkpoint:
            # Every checkpoint, not every step: it is a small file, and a
            # reader judging whether a run is alive needs the timestamp
            # refreshed on a cadence it can reason about.
            self._rt._record_status("running")
        if self._rt._metrics is not None:
            from ravex._metrics import Scalar

            self._rt.log_metrics({"train/checkpoint_seconds": Scalar(finished - started)}, step)
        return True

    def _record_audit(self, backend: Any, step: int, metadata: dict) -> None:
        """Tell the audit trail a save for ``step`` returned (GPU-93).

        On the rank that wrote, right after the backend took the copy. The
        entry itself comes later — see `ravex._audit.AuditTrail` — so nothing
        here waits for a disk. And nothing here can fail the checkpoint: an
        audit trail that cost a run its weights would have its priorities
        backwards.
        """
        if not self._rt.config.audit_log:
            return
        try:
            if self._rt._audit is None:
                from ravex._audit import AuditTrail

                if hasattr(backend, "fingerprints") and backend.fingerprints is None:
                    backend.fingerprints = {}
                self._rt._audit = AuditTrail(backend.store_root, self._rt.config, backend.fingerprint)
            self._rt._audit.saved(step, metadata)
        except Exception as exc:
            _rt_mod.logger.warning(
                "Audit trail: could not record step %d (%s: %s) - the checkpoint "
                "itself is unaffected",
                step,
                type(exc).__name__,
                exc,
            )

    def _restore_from_remote_if_empty(self) -> None:
        """Fetch this rank's store back out of the bucket, if it has none.

        Purely local — each rank pulls its own prefix and nothing waits on
        anyone — so unlike the peer recovery below there is no pairing to get
        right.

        Only when the local store is empty. A store that is present is the one
        this run has been writing, and a download that overwrote it would be
        undoing work rather than recovering it; whether a *stale* local store
        should also be refreshed is a separate question, and not this one.

        Measured on a six-node bench on 2026-08-19: with the remote push-only,
        a node whose disk had been replaced started from scratch while its data
        sat in the bucket — and took every other rank with it, since a resume
        is agreed at the oldest step everyone holds.

        A failed download stops the run (GPU-618). "Nothing came" and "the
        bucket could not be asked" are different answers: on the second, a
        store started from scratch here would sync over the bucket's at its
        first save, and the run's history with it.
        """
        if not self._rt.config.storage.is_remote or self._rt._backend is None:
            return
        try:
            if self._rt._backend.has_checkpoint():
                return
            if not self._rt._backend.restore_from_remote():
                return
        except Exception as exc:
            raise _rt_mod.ResumeRefused(
                "This rank has no store of its own and could not fetch it from the "
                "bucket (%s). Stopping instead of starting from scratch, which would "
                "write over the bucket's history at the first save" % exc
            ) from exc

        _rt_mod.logger.info(
            "This rank had no store of its own and fetched one back from remote "
            "storage."
        )

    def _reread_store(self) -> None:
        """Build the backend again over a store that appeared under it.

        The backend read the directory when it was empty and its answer is now
        wrong. Cheap to drop: nothing has trained yet at this point.
        """
        self._rt._backend = None
        self._rt._resume_manager = None
        self._rt._ensure_backend()

    def _recover_missing_stores(self) -> None:
        """Give a rank back a store it came up without.

        Two ways, and the cheap one goes first.

        **A copy already on this disk.** The ring addresses a peer by rank, but
        a copy travels with the disk it was written to, so a reshuffle of the
        nodes leaves every rank sitting on the copy of its own store — present,
        complete, and unreachable by asking anyone. Promoting it is a local
        file copy: no pairing, no transfer, nothing on the wire.

        **A copy on the peer that has been holding it.** The ring run
        backwards, for the machine that was replaced and arrived with an empty
        disk. Without this the copies exist and nobody reads them, which
        protects the bytes and not the run.

        Every rank takes part, and both decisions come out of one gathered
        picture: who is missing a store, who holds a copy of whose, and which
        history each of those copies belongs to. A send posted without a
        receive waiting would hang here at startup, before anyone is watching —
        so the pairing is computed from the picture *after* the local
        promotions, which every rank works out identically rather than
        announcing.

        Best-effort. Failing to recover means starting from scratch, which is
        what would have happened anyway; failing loudly at startup would not.
        """
        from ravex._backends import (
            per_rank_store_path,
            replica_store_path,
            visible_rank_stores,
        )
        from ravex._dist.collectives import gather_objects, local_world_size
        from ravex._dist.identity import run_id_at
        from ravex._dist.replication import (
            exchange_stores,
            local_recoveries,
            promote_copy,
            recovery_roles,
            replica_is_complete,
            replication_ring,
            unmark_replica,
        )

        if not self._rt._storage_split or not self._rt._per_rank_active():
            return

        rank = _rt_mod.get_rank()
        ring = replication_ring(rank, _rt_mod.get_world_size(), local_world_size())
        if ring is None:
            return
        send_to, receive_from = ring

        own = per_rank_store_path(self._rt.config, rank)
        held = replica_store_path(self._rt.config, receive_from)
        mine_here = replica_store_path(self._rt.config, rank)

        try:
            needs_mine = rank not in visible_rank_stores(self._rt.config)
            holds_whole = replica_is_complete(held)
            own_copy = replica_is_complete(mine_here)
            copy_run = run_id_at(mine_here)
            store_run = None if needs_mine else run_id_at(own)
        except Exception:  # pragma: no cover - never worth the run
            needs_mine, holds_whole, own_copy = False, False, False
            copy_run, store_run = None, None

        # Unconditional, and before any of the decisions below: the pairing is
        # only exact if every rank contributes to the same picture. It carries
        # the identities too, because a copy can only be promoted once the
        # history it belongs to is known, and that is not a local fact.
        state = gather_objects(
            (bool(needs_mine), bool(holds_whole), bool(own_copy), copy_run, store_run)
        )
        needs = [bool(entry[0]) for entry in state]
        holds = [bool(entry[1]) for entry in state]
        own_copies = [bool(entry[2]) for entry in state]
        copy_runs = [entry[3] for entry in state]
        store_runs = [entry[4] for entry in state]

        if not any(needs):
            return

        promotions = local_recoveries(needs, own_copies, copy_runs, store_runs)

        if promotions[rank]:
            if promote_copy(mine_here, own):
                _rt_mod.logger.info(
                    "This rank had no store of its own and rebuilt one from the "
                    "copy that came back on this machine's disk - nothing had to "
                    "be fetched."
                )
                self._rt._reread_store()
            else:
                _rt_mod.logger.warning(
                    "This rank has no store and the copy on its own disk could "
                    "not be promoted - starting from scratch."
                )

        # Recomputed, not re-gathered. A promotion is a local act with a local
        # outcome, and asking again would cost a second collective to learn
        # something every rank can already derive. A promotion that failed
        # leaves this rank without a store and nobody sending it one, which is
        # the same place it would have been anyway — and not a hang, which is
        # what an inexact pairing would cost.
        needs = [need and not taken for need, taken in zip(needs, promotions)]
        if not any(needs):
            return

        # Promoting a copy off this machine's own disk needed no transport, and
        # has already happened above. Fetching one from a peer does, and on a
        # job with nowhere to put host bytes there is nothing further to try.
        if not self._rt._byte_transport_ok:
            return

        do_send, do_receive = recovery_roles(rank, send_to, receive_from, needs, holds)

        try:
            # Backwards: the copy travels to the rank it belongs to, so this
            # sends to the peer it normally receives from, and the other way.
            ok = exchange_stores(
                held if do_send else None,
                own if do_receive else None,
                send_to=receive_from,
                receive_from=send_to,
                group=self._rt._byte_group,
                link=self._rt._replication_link(send_to, receive_from),
                # The copy travels to the rank it belongs to, so this round
                # runs against the ring. On the socket road that cannot be read
                # off the rank numbers - on two ranks the successor and the
                # predecessor are the same peer - so it is said here.
                forward=False,
            )
        except Exception as exc:
            _rt_mod.logger.warning("Recovering this rank's store from a copy failed: %s", exc)
            return

        if do_receive and ok:
            # The copy has come home, so this directory is now this rank's own
            # store and not a copy of anybody's. `StoreWriter` marked it whole
            # on the way in, which was the right thing to do while the bytes
            # were still arriving and the wrong thing to leave behind. Removing
            # it here is what `promote_copy` does at the end of the local road.
            unmark_replica(own)
            _rt_mod.logger.info(
                "This rank had no store of its own and took one back from rank "
                "%d, where a copy had been kept.",
                send_to,
            )
            self._rt._reread_store()
        elif do_receive:
            _rt_mod.logger.warning(
                "This rank has no store and the copy on rank %d could not be "
                "brought back whole - starting from scratch.",
                send_to,
            )

    def _replication_link(self, send_to: int, receive_from: int):
        """The socket ring for replication, or None to use the collectives.

        Built once and kept: the connections outlive the round, which is what
        makes the second round cheap — the manifest exchange happens over a
        connection that is already up, and only the delta crosses. Built
        *lazily* rather than at activation because a job that never replicates
        should not open connections it will not use, and because the ring's
        shape comes from `replication_ring`, which the caller has just worked
        out.

        A failure to build is remembered. The reasons a link cannot be made —
        an unreachable hostname, a firewall between nodes — do not change from
        one round to the next, and retrying every ten steps would turn a
        one-line explanation into a log nobody reads.
        """
        if self._rt.config.replication_transport == "collectives":
            return None
        if self._rt._ring_link is False:
            return None
        if self._rt._ring_link is not None:
            return self._rt._ring_link

        from ravex._dist.replication import RingLink

        store = None
        try:
            import torch.distributed as dist

            if dist.is_available() and dist.is_initialized():
                # Private, and deliberately reached through one `try`: this is
                # the rendezvous every rank of a torchrun job already shares,
                # and there is no public way to ask for it. If a torch release
                # moves it, the socket road quietly stops being taken and the
                # collective one keeps working.
                store = dist.distributed_c10d._get_default_store()
        except Exception:
            store = None

        if store is None:
            if self._rt.config.replication_transport == "sockets":
                _rt_mod.logger.warning(
                    "replication_transport=sockets, but there is no rendezvous "
                    "store to advertise addresses on - falling back to the "
                    "collectives for this run"
                )
            self._rt._ring_link = False
            return None

        link = RingLink.connect(_rt_mod.get_rank(), send_to, receive_from, store)
        # The road is the ring's, not each rank's (GPU-618): a rank that could
        # not connect would wait in `dist.recv` for a neighbour still on its
        # socket, for the process group's whole timeout, every interval.
        from ravex._dist.collectives import all_ranks_agree

        if not all_ranks_agree(link is not None):
            if link is not None:
                link.close()
                _rt_mod.logger.warning(
                    "Replication: a rank of the ring could not open its sockets, so "
                    "every rank uses the collectives for this run"
                )
            link = None
        self._rt._ring_link = link if link is not None else False
        return link

    def _replicate_if_due(self, step: int) -> None:
        """Trade stores around the ring, so no machine is the only copy.

        Reached by every rank or by none. Each condition below is the same on
        all of them — the layout, the probe's verdict, the config, and a step
        the ranks have already agreed on — which is what makes it safe to run
        collectives in here.

        A round is a recovery point only if **every** rank's copy landed. Three
        out of four is not a checkpoint anyone can resume from, and recording
        it as one would be worse than skipping: the next failure would find a
        set that cannot be assembled and no sign that anything was wrong.
        """
        from ravex._backends import per_rank_store_path, replica_store_path
        from ravex._dist.collectives import all_ranks_agree, local_world_size
        from ravex._dist.replication import exchange_stores, replication_ring

        if not self._rt._replication_due(step):
            return

        ring = replication_ring(
            _rt_mod.get_rank(), _rt_mod.get_world_size(), local_world_size()
        )
        if ring is None:
            return
        send_to, receive_from = ring

        source = per_rank_store_path(self._rt.config, _rt_mod.get_rank())
        destination = replica_store_path(self._rt.config, receive_from)

        # Before anything this rank alone can fail at: building the link is
        # agreed by every rank, and one that skipped it would hold the others.
        link = self._rt._replication_link(send_to, receive_from)
        ok = True
        try:
            # The copy has to stand on its own once it lands. See
            # `CheckpointBackend.consolidate`.
            if self._rt._backend is not None:
                self._rt._backend.consolidate()
            ok = exchange_stores(
                source,
                destination,
                send_to,
                receive_from,
                group=self._rt._byte_group,
                link=link,
            )
        except Exception as exc:
            _rt_mod.logger.warning("Replication at step %d failed here: %s", step, exc)
            ok = False

        # One rank short and nobody has a recovery point at this step.
        if not all_ranks_agree(ok):
            _rt_mod.logger.warning(
                "Replication at step %d did not complete on every rank - this "
                "step is not a recovery point. Training continues; the "
                "previous replicated step still stands.",
                step,
            )
            return

        _rt_mod.logger.info(
            "Replicated step %d to rank %d, and took rank %d's copy.",
            step,
            send_to,
            receive_from,
        )

    def _replication_due(self, step: int) -> bool:
        """Whether this checkpoint is one of the replicated ones.

        Derived from the step and the configuration alone, so every rank gets
        the same answer without asking each other. Off unless the storage was
        actually found to be split: with a shared filesystem or a bucket, a
        copy protects nothing and costs bandwidth.
        """
        from ravex._dist.collectives import local_world_size

        if self._rt.config.replicate_every <= 0 or not self._rt._storage_split:
            return False
        if not self._rt._byte_transport_ok:
            # Said once at activation rather than once per checkpoint.
            return False
        if not self._rt._per_rank_active():
            return False
        if _rt_mod.get_world_size() <= max(local_world_size(), 1):
            return False

        taken = step // max(self._rt.config.checkpoint_every, 1)
        return taken % self._rt.config.replicate_every == 0

    def _announce(self, message: str) -> None:
        """One line on stderr, whatever the log level, on rank 0 (GPU-308).

        For the two moments somebody running a script wants to see without
        asking: that a restart came back where it stopped, and that the run
        is being kept at all. The log is for everything else, and without a
        log file it shows only warnings, which neither of these is.
        ``announce: false`` turns them off; nothing is sent anywhere.
        """
        if not self._rt.config.announce or _rt_mod.get_rank() != 0:
            return
        try:
            _rt_mod.sys.stderr.write("ravex: %s\n" % message)
            _rt_mod.sys.stderr.flush()
        except (OSError, ValueError):
            # A closed or broken stderr is no reason to stop training.
            pass

    def _announce_resume(self, what: str) -> None:
        """Say the run came back, and how far it will now go.

        The second half is there because a resume with no ``max_steps`` runs
        the script's own loop from its top again: a restarted
        ``for epoch in range(100)`` trains a hundred more epochs from the step
        it came back at, which reads as a resume that did not work.
        """
        self._rt._announced = True
        if self._rt.config.max_steps is not None:
            until = "it stops at step %d (max_steps)" % self._rt.config.max_steps
        else:
            until = (
                "no max_steps is set, so the script's own loop decides how many more steps "
                "it trains, counting from its start"
            )
        self._rt._announce("%s in %s; %s" % (what, self._rt.config.storage.path, until))

    def announce_stopped(self) -> None:
        """Say where a run stopped with Ctrl-C can be taken up again.

        Called after the teardown, so the final checkpoint is written. The
        ``KeyboardInterrupt`` goes on to print its traceback, which a new user
        reads as a crash; this line, just above it, says it was not and what
        to do next (GPU-367)."""
        step = self._rt._last_saved_step
        if step is None:
            self._rt._announce("stopped before the first checkpoint; the same command starts over")
            return
        self._rt._announce(
            "stopped; step %d is saved in %s, and the same command resumes from it"
            % (step, self._rt.config.storage.path)
        )

    def _warn_if_cadence_is_expensive(
        self, step: int, started: float, finished: float, phases: dict
    ) -> None:
        """Say what fraction of the loop is going into checkpoints. Once.

        Deliberately a statement of what happened, not a prediction. Measured on
        8x RTX 5060 Ti with a 1.5B model: at ``checkpoint_every=2`` the handoff
        is a third of wall time and nothing breaks — the writer keeps up, the
        run is simply slower than the author probably meant it to be. So this
        does not claim the cadence is unsustainable, and it does not silently
        raise it. Both would be guesses about a machine this process cannot
        see; the ratio is a fact it can.

        ``drain`` is excluded on purpose. That phase is the training loop's own
        queued GPU work coming due, not a cost of checkpointing, and counting it
        would make every cadence look expensive on a fast writer.

        ``replicate`` does count, and for the mirror reason: it exists only
        because a copy is being pushed to another machine, and the loop is
        stopped for the whole of it. Over loopback it is milliseconds and says
        nothing; over a 100 Mbps link it was 81% of the handoff.

        ``backpressure`` does not count while Moonclip chooses the saves
        between checkpoints: it is the writer waiting on the disk or the link,
        which Moonclip times itself and answers by saving less often
        (GPU-517). Counted, a quickstart on Scaleway writing to R2 warned of
        "77% of wall time", 46 ms of its 53 ms being that wait, just before
        the store fixed it, and the run then stepped in 9 ms (GPU-498). With
        fulls every ``checkpoint_every`` it counts again: a writer slower than
        the cadence is then the cadence's cost.
        """
        previous = self._rt._last_checkpoint_end
        self._rt._last_checkpoint_end = finished
        if self._rt._cadence_first_step is None:
            self._rt._cadence_first_step = step
        if previous is None or self._rt._cadence_warned:
            return
        if step - self._rt._cadence_first_step < self._rt._CADENCE_WARN_AFTER_STEP:
            return

        excluded = {"drain", "backpressure"} if self._rt._saves_every_step() else {"drain"}
        self._rt._cadence_samples.append(
            (sum(v for k, v in phases.items() if k not in excluded), finished - previous)
        )
        count = len(self._rt._cadence_samples)
        cost = sum(sample[0] for sample in self._rt._cadence_samples) / count
        interval = sum(sample[1] for sample in self._rt._cadence_samples) / count
        if cost < self._rt._CADENCE_WARN_MIN_COST:
            return
        if interval <= 0 or cost / interval < self._rt._CADENCE_WARN_FRACTION:
            return

        self._rt._cadence_warned = True
        if self._rt._saves_every_step():
            # `checkpoint_every` is not the lever here: it moves the syncs, and
            # the cost is the copy of the state, which Moonclip already counts
            # in choosing how often to save.
            _rt_mod.logger.warning(
                "The saves between checkpoints are costing %.0f%% of wall time: "
                "%s of handoff per %s between saves, at step %d. The run will "
                "still complete. What a save costs the loop is the copy of the "
                "state; save_dtype for the optimizer state halves it, and "
                "delta: false goes back to a full save every checkpoint_every.",
                100 * cost / interval,
                _rt_mod._duration(cost),
                _rt_mod._duration(interval),
                step,
            )
            return
        _rt_mod.logger.warning(
            "checkpoint_every=%d is costing %.0f%% of wall time: %s of "
            "handoff per %s between checkpoints, at step %d. The run will "
            "still complete and checkpoints are still durable - it is just "
            "spending that share on them. Raising checkpoint_every reduces it "
            "proportionally; the trade is how much progress a crash costs.",
            self._rt.config.checkpoint_every,
            100 * cost / interval,
            _rt_mod._duration(cost),
            _rt_mod._duration(interval),
            step,
        )

    @staticmethod
    def _collected_per_rank(state: dict) -> bool:
        """Whether every sharded group in this state is one rank's own shard.

        All-or-nothing by construction (see ``_sharded_layout``); read as a
        conjunction anyway, because the one thing that must never happen is a
        rank writing a checkpoint it only holds part of.
        """
        groups = state.get("sharded") or {}
        return bool(groups) and all(
            group.get("layout") == "per_rank" for group in groups.values()
        )

    def flush(self) -> None:
        if self._rt._backend is not None:
            try:
                self._rt._backend.flush()
            except Exception as exc:
                _rt_mod.logger.warning("Flush failed: %s", exc)

