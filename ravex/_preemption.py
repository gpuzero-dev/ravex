"""SIGTERM handling and coordinated emergency checkpointing, extracted from RavexRuntime."""

from __future__ import annotations

from typing import Any

from ravex import _runtime as _rt_mod


class PreemptionController:
    """SIGTERM handling and coordinated emergency checkpointing, extracted from RavexRuntime."""

    def __init__(self, runtime: Any) -> None:
        self._rt = runtime

    def _stop_if_preempted(self) -> None:
        """End the training here if SIGTERM landed and nothing else will (GPU-294).

        The handler only raises a flag, and until this the flag was read only
        by `_check_emergency_signal`, which runs only for a sharded model
        across several machines. Everywhere else - one process, DDP, a sharded
        model on one machine - SIGTERM was caught and then ignored: no last
        checkpoint and no exit, the run trained on until the cloud's SIGKILL,
        and `scancel`, `docker stop` and `timeout` stopped working on it.

        Raising rather than saving and exiting from here, so the stop goes out
        through the decorator's own teardown, the path a Ctrl-C already takes:
        the final checkpoint where it is safe (a sharded model skips it, see
        `_final_checkpoint_is_safe`), the flush, the run recorded as
        interrupted. On DDP each process acts on its own flag without waiting
        for the others, which is safe because only rank 0 writes and its save
        is not a collective.
        """
        if not self._rt._emergency_requested or self._rt._emergency_coordination_active():
            return
        _rt_mod.logger.warning(
            "SIGTERM received: stopping at step %d. The final checkpoint and "
            "the flush run on the way out, then the process exits.",
            self._rt.registry.step_count,
        )
        raise _rt_mod.Preempted("SIGTERM at step %d" % self._rt.registry.step_count)

    def _install_signal_handler(self) -> None:
        """Catch SIGTERM — the signal a preempted spot instance gets.

        Only installed when nothing else has claimed SIGTERM and only on the
        main thread; stealing the user's handler would be worse than missing
        the last few steps.

        The handler itself does almost nothing. A signal handler runs inside
        whatever the main thread was doing when the signal landed — which, on
        a sharded job, can be a training-thread collective already in flight.
        Calling `shutdown()` from here, as this used to do, means posting a
        *second* collective from inside a context that might already be
        halfway through a first one: not a hang this code introduces on
        purpose, but one it could trigger by accident. So the handler only
        raises a flag; ordinary code on the training thread, between
        collectives rather than astride one, does the rest at the next safe
        point: `_check_emergency_signal` for a sharded model across machines,
        `_stop_if_preempted` for every other run (GPU-294).
        """
        if not self._rt.config.handle_sigterm or _rt_mod.os.name == "nt":
            return
        if _rt_mod.threading.current_thread() is not _rt_mod.threading.main_thread():
            return
        try:
            existing = _rt_mod.signal.getsignal(_rt_mod.signal.SIGTERM)
            if existing is not _rt_mod.signal.SIG_DFL:
                # A warning, not a debug line (GPU-366): the run then does not
                # save on a stop, which is what a launcher's SIGTERM is for,
                # and nothing else would say so.
                _rt_mod.logger.warning(
                    "SIGTERM already has a handler (%r), so Ravex does not "
                    "install its own: a stop will not save a checkpoint first. "
                    "Leave SIGTERM to Ravex, or set handle_sigterm: false to "
                    "silence this.",
                    existing,
                )
                return

            def handler(signum, frame):
                # Signal-safe on purpose: a plain attribute write is atomic in
                # CPython and nothing here can block or re-enter a collective.
                # The process does not die from this - Python's own handling
                # of SIGTERM only terminates the process when nothing has
                # claimed the signal, and this function only reaches here
                # having confirmed that was true at install time. It stays
                # alive until `_check_emergency_signal` or
                # `_stop_if_preempted` finishes with it, or until the cloud's
                # own grace period runs out and sends SIGKILL, which no
                # handler anywhere can catch or delay.
                self._rt._emergency_requested = True

            _rt_mod.signal.signal(_rt_mod.signal.SIGTERM, handler)
            self._rt._sigterm_handler = handler
        except (ValueError, OSError) as exc:  # pragma: no cover - platform dependent
            _rt_mod.logger.debug("Could not install SIGTERM handler: %s", exc)

    def _remove_signal_handler(self) -> None:
        """Give SIGTERM back to the default once the run is over (GPU-294).

        Left installed, the handler outlived the run: after `train_loop`
        returned, SIGTERM set a flag on a runtime nobody read any more and the
        process could no longer be stopped with it. And the next `train_loop`
        in the same process found the signal already claimed and installed
        nothing. Only our own handler is removed; one the script installed
        since then is the script's.
        """
        handler = getattr(self._rt, "_sigterm_handler", None)
        if handler is None:
            return
        self._rt._sigterm_handler = None
        try:
            if _rt_mod.signal.getsignal(_rt_mod.signal.SIGTERM) is handler:
                _rt_mod.signal.signal(_rt_mod.signal.SIGTERM, _rt_mod.signal.SIG_DFL)
        except (ValueError, OSError) as exc:  # pragma: no cover - not the main thread
            _rt_mod.logger.debug("Could not remove the SIGTERM handler: %s", exc)

    def _emergency_coordination_active(self) -> bool:
        """Whether this run should probe for SIGTERM on other ranks at all.

        Decided once and cached, from facts identical on every rank by
        construction: the config (loaded the same way everywhere) and
        `has_sharded_models` / `spans_several_machines`, both local,
        structural questions with no rank-specific answer. That means no
        agreement collective is needed to make this safe to branch on -
        every rank reaches the same verdict without asking, which is not
        true of every flag in this class and is why this one says so.

        Off for a plain-replicated (DDP) job: rank 0 already holds the whole
        state locally and writes it without needing anything from anyone,
        which is already what happens on SIGTERM today. Off for a single
        machine too: every local process gets SIGTERM at effectively the same
        instant from the same source, so there is nothing to coordinate
        across a channel for. On only for the one case that needs it -
        sharded models split across more than one machine - which is the
        case `_final_checkpoint_is_safe` otherwise skips outright.
        """
        if self._rt._emergency_active is None:
            from ravex._dist.collectives import spans_several_machines

            self._rt._emergency_active = bool(
                self._rt.config.handle_sigterm
                and self._rt.config.emergency_coordination
                and self._rt.registry.has_sharded_models()
                and spans_several_machines()
            )
        return self._rt._emergency_active

    def _emergency_store_road(self):
        """The store to announce the emergency round on, or None.

        Decided once, and `False` is remembered as "asked and could not be
        had" — the same distinction `_ring_link` and `_outer` make, and for
        the same reason: a job with no rendezvous must not retry, and log,
        every step of the run.

        No store means the collective road, which is what this channel has
        always been and is not a degraded version of anything. It is also what
        `emergency_transport: collectives` asks for explicitly, for a job that
        would rather pay a collective per step than depend on a key-value
        store for its preemption path.
        """
        if self._rt._emergency_store is False:
            return None
        if self._rt._emergency_store is not None:
            return self._rt._emergency_store

        wanted = str(self._rt.config.emergency_transport)
        if wanted == "collectives":
            self._rt._emergency_store = False
            return None

        from ravex._dist.agreement import rendezvous_store

        store = rendezvous_store()
        if store is None:
            if wanted == "store":
                _rt_mod.logger.warning(
                    "emergency_transport=store, but there is no rendezvous "
                    "store to announce on. Falling back to the detection "
                    "collective, which is what this channel did before "
                    "GPU-111 and is not a degraded mode."
                )
            self._rt._emergency_store = False
            return None
        self._rt._emergency_store = store
        return store

    def _emergency_round_has_come(self) -> bool:
        """Whether this is the step the ranks agreed to save at.

        **The asynchronous half of GPU-111, and the design is one sentence:**
        the alarm is not "somebody wants to save", it is "everybody saves at
        step R". Different ranks learn it at different moments and still act
        at the same one, which is the property the per-step `all_reduce` gave
        for free and is the only thing that has to be earned back.

        What that buys is the common case. A run that is not being preempted —
        which is every step of almost every run — now pays one `check` on a
        key that is not there, answered by the store server with nobody
        waiting for anybody: 83 µs at 4 ranks against the collective's 376,
        and 92 µs against 5.8 ms when one rank is 5 ms late. A gather pays the
        straggler on any medium; the absence of a key does not.

        **The collective is not removed, it is moved to the one step where it
        is worth its cost.** At R it is what proves every rank arrived. A rank
        that never saw the alarm never posts it, the others run out of
        `emergency_timeout` — seconds, on the isolated group — and nobody
        enters the save. Without that proof, a rank that missed the alarm
        would leave the others inside a *sharded* collective on the default
        group, whose timeout is thirty minutes of billed and idle GPUs.

        **A rank that reads the alarm after R has missed it, and does not
        reschedule.** Announcing a second round would put the ranks back in
        disagreement, which is the whole thing this protocol exists to avoid.
        The fallback is exactly the behaviour of a job with the channel off:
        the periodic checkpoint stands and the preempted rank still flushes
        before it dies.

        **The rendezvous is a step number, so it holds where step numbers hold
        — a job with a collective every step.** That is DDP and FSDP, and it is
        also the only shape where this channel is on at all, since it needs
        `has_sharded_models()`. Nodes that train independently between rounds
        drift, and there a step number is not a meeting point: GPU-125, which
        is a larger problem than this one and is about the group's membership
        rather than its transport.
        """
        if self._rt._emergency_settled:
            return False

        if self._rt._emergency_round is None:
            from ravex._dist.agreement import announce_emergency, announced_emergency

            store = self._rt._emergency_store_road()
            cadence = self._rt.config.emergency_check_every
            if self._rt._emergency_requested:
                self._rt._emergency_round = announce_emergency(
                    store, self._rt.registry.step_count, cadence
                )
            else:
                self._rt._emergency_round = announced_emergency(store)
            if self._rt._emergency_round is None:
                return False

            if self._rt._emergency_round < self._rt.registry.step_count:
                # Read too late to attend. Said as a warning rather than
                # swallowed: this rank is about to *not* take part in a save
                # the others are attempting, and a silent non-participation is
                # the failure that looks like nothing happening.
                self._rt._emergency_settled = True
                _rt_mod.logger.warning(
                    "An emergency checkpoint was announced for step %d and "
                    "this rank only read the announcement at step %d. Too "
                    "late to join it: no coordinated save here, and the last "
                    "periodic checkpoint stands.",
                    self._rt._emergency_round,
                    self._rt.registry.step_count,
                )
                return False

            _rt_mod.logger.warning(
                "SIGTERM reported on this job: every rank saves together at "
                "step %d, and this rank is at %d.",
                self._rt._emergency_round,
                self._rt.registry.step_count,
            )

        if self._rt.registry.step_count < self._rt._emergency_round:
            return False

        # The announced step, reached once. Settled before the collective
        # rather than after it, because "we tried and it timed out" and "we
        # tried and it worked" are the same answer to the question of whether
        # to try again: no. Retrying would be a second rendezvous that nobody
        # announced and that the ranks which already saved are not attending.
        self._rt._emergency_settled = True
        return True

    def _check_emergency_signal(self) -> None:
        """Look for a SIGTERM on any rank; save together if one landed.

        Reached by every rank at the same `emergency_check_every` cadence,
        unconditionally - the same discipline the checkpoint path's own
        barrier follows, extended from "the same rank count" to "the same
        step". A rank that acted on its own flag the moment it noticed it,
        instead of waiting for this shared cadence, would be exactly the
        single-rank-in-a-collective hang this mechanism exists to avoid. The
        flag is only ever *read* here; it is never what triggers the
        collective by itself.

        Any failure below - the group failing to open, the detection
        collective's own short timeout firing, anything else - is caught and
        treated as "no emergency this round". That is the whole of the
        fallback: training continues exactly as it would have if
        `emergency_coordination` were off, which is also exactly what happens
        today for every sharded job. This is a best-effort attempt, not a
        guarantee - see docs/configuration.md and the CHANGELOG for the
        measured numbers behind that, most importantly that the local handoff
        alone has been measured close to or past the whole SIGTERM budget on
        its own, before this channel's own cost.
        """
        if self._rt._emergency_group is None:
            from ravex._dist.collectives import emergency_group, emergency_partition

            # Asked unconditionally, by every rank, before the `new_group`
            # below — both are collective and a rank that skipped either would
            # leave the others inside one. `emergency_partition` is given None
            # rather than skipped when this rank somehow has no sharded model,
            # because the gather inside it is what makes every rank reach the
            # same verdict, and a rank that did not join it cannot.
            models = [model for _name, model, _owners in self._rt.registry.sharded_groups()]
            partition = emergency_partition(models[0] if models else None)
            if partition is not None:
                _rt_mod.logger.info(
                    "SIGTERM detection runs per machine: %d group(s) of "
                    "%s rank(s). The save it coordinates is collective on the "
                    "model's group, which does not leave this machine, so "
                    "neither does this (GPU-125).",
                    len(partition),
                    "/".join(str(len(members)) for members in partition),
                )
            usable, self._rt._emergency_group = emergency_group(
                self._rt.config.emergency_timeout, partition
            )
            if not usable:
                # Asked once and remembered, the same as a failed byte
                # transport: retrying every cadence would just repeat the
                # same failure and the same log line for the rest of the run.
                self._rt._emergency_active = False
                return

        if self._rt._emergency_requested and self._rt._emergency_is_declined():
            # Out without joining anything: not the announcement, not the
            # detection collective. A "no" posted to the collective would be
            # outvoted by any other preempted rank's "yes", and the survivors
            # would enter a sharded save this rank never joins — a hang on the
            # default group's timeout. Absent, it is a missing participant in
            # a round on the short-timeout group, which fails in seconds and
            # is read as "no emergency" by everyone.
            self._rt._exit_preempted()
            return

        if self._rt._emergency_store_road() is not None:
            # The cheap half. On every step of every run that is not being
            # preempted this is one `check` on a key that is not there, and
            # the function below returns False without any rank having waited
            # for any other. The collective under it is reached once per run.
            if not self._rt._emergency_round_has_come():
                return

        try:
            from ravex._dist.collectives import emergency_signalled

            signalled = emergency_signalled(
                self._rt._emergency_requested, self._rt._emergency_group
            )
        except Exception as exc:
            _rt_mod.logger.warning(
                "Emergency-signal check failed (%s) - continuing without a "
                "coordinated preemption checkpoint this round.",
                exc,
            )
            return

        if not signalled:
            return

        _rt_mod.logger.warning(
            "SIGTERM reported by at least one rank - attempting a "
            "coordinated emergency checkpoint across %d ranks. SIGTERM "
            "gives ~10s and this is not guaranteed to land in time.",
            _rt_mod.get_world_size(),
        )
        wrote = self._rt.checkpoint(final=True, emergency=True)
        # `checkpoint()` answers "did *this* rank write", which under `gather`
        # is False on every rank but 0 even when the save worked. The step
        # recorded after the verdict every rank shares is the answer to "did
        # the save happen", which is the question this line is asked.
        saved = getattr(self._rt, "_last_saved_step", None) == self._rt.registry.step_count
        _rt_mod.logger.warning(
            "Emergency checkpoint %s at step %d.",
            "written" if wrote else ("written by another rank" if saved else "did not complete"),
            self._rt.registry.step_count,
        )

        # Only the rank(s) actually preempted terminate.
        #
        # What the survivors do next is *not* "go back to ordinary training",
        # though this said so until it was run on two real machines. The
        # moment the preempted rank's process exits, the training process
        # group is broken: the survivors' next collective fails with
        # `ncclRemoteError: remote process exited`. Continuing requires
        # rebuilding the group without the departed rank - see GPU-94, where
        # exactly that regroup is validated on real GPUs. This function's job
        # ends at getting the state safely onto disk; who can carry on
        # afterwards is that mechanism's question, not this one's.
        if self._rt._emergency_requested:
            self._rt._exit_preempted()

    def _emergency_is_declined(self) -> bool:
        """Whether the coordinated save would not fit in the notice (GPU-132).

        Asked by the preempted rank, once, before it announces anything. The
        estimate is what the last checkpoint cost this rank, skew included —
        the part that dominated across continents, ~127 s of ~130 — and it is
        a floor rather than a forecast: an async store is durable some time
        after the handoff that was timed.

        Always logged, because it is the number that says whether what comes
        next can work. It decides only when `preemption_notice` is set; unset,
        the save is attempted as it always was. A rank that has not
        checkpointed yet has no estimate and attempts: guessing "too slow"
        would drop the one save the run may ever get.
        """
        if self._rt._emergency_declined is not None:
            return self._rt._emergency_declined

        cost = self._rt._last_checkpoint_cost
        notice = self._rt.config.preemption_notice
        declined = notice is not None and cost is not None and cost > notice

        if cost is None:
            _rt_mod.logger.warning(
                "SIGTERM on this rank before any checkpoint was timed: no "
                "estimate of what the coordinated save costs, attempting it."
            )
        elif declined and notice is not None:
            _rt_mod.logger.warning(
                "SIGTERM on this rank. The last checkpoint took %ss and "
                "preemption_notice is %ss, so a coordinated save would be "
                "killed before it landed: not attempting it. Flushing the "
                "checkpoint of step %s and exiting; the others time out of the "
                "emergency round in emergency_timeout=%ds and keep that one.",
                _rt_mod._seconds(cost),
                _rt_mod._seconds(notice),
                getattr(self._rt, "_last_saved_step", None),
                self._rt.config.emergency_timeout,
            )
        else:
            _rt_mod.logger.warning(
                "SIGTERM on this rank. The last checkpoint took %ss%s; "
                "attempting the coordinated save.",
                _rt_mod._seconds(cost),
                " against a notice of %ss" % _rt_mod._seconds(notice) if notice is not None else
                " (preemption_notice unset, so this is not checked)",
            )

        self._rt._emergency_declined = declined
        return declined

    def _exit_preempted(self) -> None:
        """Flush what is pending, then let SIGTERM do what it came to do."""
        # Durability before death, and this is the whole point of the
        # emergency path rather than a tidy-up.
        #
        # `checkpoint()` only *hands off* to the background writer. Killing
        # the process here without waiting kills the writer mid-flight, and
        # on 2026-08-31 that is exactly what two real machines showed: the
        # preempted rank logged "Emergency checkpoint written at step 9"
        # and its store held steps 4 and 8 and nothing else. With
        # `per_rank` every rank's shard is needed, so the survivor's step 9
        # was unusable on its own and the resume fell back to step 8 - the
        # coordinated save bought nothing, silently, on the one rank the
        # feature exists for. See GPU-100.
        #
        # Bounded, because the budget is not ours: SIGTERM gives ~10s
        # before SIGKILL, which no handler can catch or delay, and the
        # local handoff alone has been measured close to that. A flush that
        # does not finish in time is reported and then abandoned - dying
        # with a partial write announced beats dying with it hidden, and
        # beats not dying at all while the cloud's own timer runs out.
        self._rt._flush_before_dying()
        _rt_mod.signal.signal(_rt_mod.signal.SIGTERM, _rt_mod.signal.SIG_DFL)
        _rt_mod.os.kill(_rt_mod.os.getpid(), _rt_mod.signal.SIGTERM)

    def _flush_before_dying(self) -> None:
        """Wait for the emergency checkpoint to reach the disk. **Bounded.**

        Split out from `_check_emergency_signal` so the one thing that must
        never raise from a signal-adjacent path is a single, obviously
        total try/except: every failure here ends in the process dying
        anyway, and an exception escaping would replace a partial checkpoint
        with a traceback and no checkpoint at all.
        """
        # `getattr` rather than `self._backend`, for the same reason the flags
        # at the top of this class have defaults: a runtime built with
        # `__new__` to exercise one method has no `_backend` at all, and this
        # path must not be the one that turns that into an AttributeError.
        backend = getattr(self._rt, "_backend", None)
        if backend is None:  # pragma: no cover - no backend, nothing pending
            return

        started = _rt_mod.time.time()
        try:
            backend.flush()
        except Exception as exc:
            _rt_mod.logger.warning(
                "The emergency checkpoint could not be flushed to disk (%s). "
                "This rank is being preempted and its shard for this step may "
                "be incomplete; with per-rank checkpoints that means the whole "
                "step is unusable and the resume falls back to the previous "
                "one.",
                exc,
            )
            return

        _rt_mod.logger.warning(
            "Pending checkpoint writes flushed to disk in %.2fs before exiting.",
            _rt_mod.time.time() - started,
        )

    def _final_checkpoint_is_safe(self) -> bool:
        """Whether a last checkpoint can be taken without risking a hang.

        For a sharded model this needs a collective, and shutdown is precisely
        when ranks stop being in lockstep: user code may already have called
        ``destroy_process_group``, or one rank may exit ahead of the others. A
        rank waiting on a gather that nobody else will join hangs until
        something kills it.

        Losing the last few steps is a known, bounded cost. A hang is not, so
        with sharded models the periodic cadence is what you get.
        """
        if not self._rt.registry.has_sharded_models():
            return True
        _rt_mod.logger.info(
            "Skipping the final checkpoint: the model is sharded and a gather "
            "at shutdown can hang. Last periodic checkpoint stands at step %s.",
            self._rt._last_saved_step,
        )
        return False

    def _last_save_is_a_delta(self) -> bool:
        """Whether the run's last step is stored only as a delta (GPU-597).

        The last save of a run is the one a resume or a fork reads, and a delta
        needs its full to still be there. When the last step was already saved
        by the delta window, the final checkpoint writes it again as a full
        rather than leaving it to that dependency. Only on rank 0 and only for
        a model that is not sharded, the same runs whose final checkpoint is
        written by rank 0 alone: no peer waits on this.
        """
        if self._rt._backend is None or not _rt_mod.is_main_process():
            return False
        self._rt._backend.flush()
        return self._rt._last_saved_step in self._rt._backend.delta_steps()

