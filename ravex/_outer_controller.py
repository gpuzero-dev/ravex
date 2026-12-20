"""DiLoCo outer loop, rendezvous, failover, membership, overlap threads, and region exchanges, extracted from RavexRuntime."""

from __future__ import annotations

import threading
from typing import Any, Dict, Optional, Tuple

from ravex import _runtime as _rt_mod


class _RoundThread:
    """A round in flight on its own thread, and what it came back with
    (GPU-230). Written by that thread until `done` is set, read by the
    training thread only after."""

    def __init__(self, flight: Any) -> None:
        self.flight = flight
        self.thread: Optional[threading.Thread] = None
        self.done = threading.Event()
        self.report: Dict[str, Any] = {}
        self.error: Optional[BaseException] = None
        self.launched = _rt_mod.time.monotonic()
        self.finished = self.launched
        #: How long the training waited for it; zero if it was back in time.
        self.stalled = 0.0


class OuterLoopController:
    """DiLoCo outer loop, rendezvous, failover, membership, overlap threads, and region exchanges, extracted from RavexRuntime."""

    def __init__(self, runtime: Any) -> None:
        self._rt = runtime

    def _outer_loop(self):
        """The outer loop and its exchange, built once. None if unavailable.

        Built here rather than at activation because it needs a model, and at
        activation there may not be one yet — the registry fills up as the
        training loop runs. First step that has one is the earliest honest
        moment, and it is before any round could be due.

        ``False`` is remembered as "asked and could not be had", so a job
        without a rendezvous does not retry, and log, every step of the run.
        """
        if self._rt._outer is False:
            return None
        if self._rt._outer is not None:
            return self._rt._outer

        if not self._rt.registry.models:
            # Not a refusal, and this distinction is load bearing: a model
            # built inside the decorated function is registered by the patches
            # partway through, so "none yet" at step one is ordinary and
            # remembering it as a failure would leave the run training alone
            # for a reason that stopped being true immediately after.
            return None

        try:
            self._rt._outer = self._rt._build_outer_loop()
        except _rt_mod.NoPeers as exc:
            # The one case a node goes on alone: nobody was ever there to
            # train with. Anything else rises - a region out of reach
            # (GPU-233), a peer gone silent (GPU-443), and equally a
            # rendezvous too few nodes reached, a run this node could not
            # join or whose state it could not take (GPU-459): there were
            # peers, and training this node alone for the whole run is a
            # second model, paid for, under the run's name. The job ends,
            # and its machine with it. The exchanges' threads are daemons
            # and go with it.
            _rt_mod.logger.warning(
                "Could not start the outer loop (%s). Training continues "
                "locally, which for a job that expected to train with peers "
                "is not a degraded mode - it is a different run.",
                exc,
            )
            self._rt._outer = False
            return None
        except Exception as exc:
            # Said here, as it happens (GPU-501). The traceback only comes out
            # after the exit, and on gpu501-001 the exit was a full checkpoint
            # of deepseek-1b going up to the bucket: minutes of a job saying
            # nothing, with its last line a checkpoint at step 1.
            self._rt._outer_refused = str(exc)
            _rt_mod.logger.error(
                "The outer loop could not start: %s. Ending the job, without a "
                "checkpoint: this node's steps were never the run's.",
                exc,
            )
            raise
        return self._rt._outer or None

    def _knows_its_run(self) -> bool:
        """Whether this node records the run every node does, so the platform
        shows them as one.

        It does when it was told which (``run_id``), and also when it resumes
        one: the store's ``run.json``, brought back from the bucket, is the
        run's and wins over any ``run_id`` (``ensure_run``), and that is what
        the metrics are sent under. smith gives no ``RAVEX_RUN_ID`` to a
        resume, and every node said it would record a run of its own while
        the run stayed one (GPU-238). A ``run.json`` this execution wrote is
        not one: with no ``run_id`` its id is the node's own.
        """
        if self._rt.config.run_id:
            return True
        if self._rt._run_record is not None:
            return bool(self._rt._run_record_inherited and self._rt._run_record.get("run_id"))
        from ravex._runs import RUN_FILE, read_json

        record = read_json(_rt_mod.os.path.join(self._rt.config.storage.path, RUN_FILE))
        return bool(record and record.get("run_id"))

    def _node_shard(self) -> Optional[Tuple[int, int]]:
        """``(shard, shards)`` when this process is one of several on its node
        of an outer-loop run, else None (GPU-213, HSDP).

        With ``outer_rendezvous`` the nodes meet at Ravex's own server, so a
        torch process group, when there is one, is the node's own: torchrun
        inside each machine, FSDP or DDP across its GPUs. Its rank is the
        shard. Process ``r`` of every node exchanges with process ``r`` of the
        others, in a run of its own on the same server (`_outer_job`): with
        FSDP that is its shard of every parameter, so each GPU moves its part
        of the model over the network at the same time as the others.
        """
        if not self._rt.config.outer_rendezvous:
            return None
        world = _rt_mod.get_world_size()
        if world < 2:
            return None
        return _rt_mod.get_rank(), world

    def _shard_suffix(self) -> str:
        """What sets one shard's job, rounds and outer state apart from another
        on the same node: nothing on a node of one process."""
        shard = self._rt._node_shard()
        return "" if shard is None else ".shard%d" % shard[0]

    def _outer_job(self) -> str:
        return self._rt.config.outer_job + self._rt._shard_suffix()

    def _outer_root(self) -> Optional[str]:
        root = self._rt.config.outer_root
        return root + self._rt._shard_suffix() if root else root

    def _check_node_shards(self) -> None:
        """Refuse an HSDP run the shards could not keep together (GPU-213).

        The processes of a node train one model between them, so every one has
        to close its round at the same step, and each closes it in a run of its
        own. A round counted in steps does: the processes take the same steps,
        and an automatic H is decided once for all of them, on shard 0's job
        (`_inner_steps_road`). On the clock they would close at different steps
        and the node would hold shards of different rounds.

        And every process of a node has to be the same node in its run, or the
        seed round would put together shards of different nodes' starting
        models: ``outer_member``, which the platform gives every node, asked
        for by each.

        shortcut: rounds in steps and a given node number only; a node agreeing
        on a round closed by the clock, or numbering itself, would need its
        processes to talk every step.
        """
        shard = self._rt._node_shard()
        if shard is None:
            return
        reasons = []
        if self._rt.config.outer_round_seconds:
            reasons.append("outer_round_seconds closes rounds on each process's clock")
        if self._rt.config.outer_member is None:
            reasons.append(
                "outer_member (RAVEX_OUTER_MEMBER) is not set, and every process of a "
                "node has to ask for the node's number"
            )
        if reasons:
            raise RuntimeError(
                "this node trains with %d processes, each exchanging its own shard, "
                "and they have to close every round together: %s"
                % (shard[1], "; ".join(reasons))
            )

    def _build_outer_loop(self):
        """Open the round exchange and the outer loop, or explain the refusal.

        Raises rather than returning None so that every reason ends up in one
        log line at the caller, said the same way.
        """
        from ravex._dist.agreement import rendezvous_store
        from ravex._dist.collectives import get_rank, get_world_size
        from ravex._dist.exchange import SEED_ROUND, UNREAD, seed_source
        from ravex._dist.membership import adopt_run_state
        from functools import partial

        from ravex._dist import rendezvous as _rendezvous
        from ravex._dist.membership import Membership
        from ravex._dist.membership import join as join_run
        from ravex._dist.outer import OuterLoop

        models = self._rt.registry.models
        if len(models) > 1:
            raise RuntimeError(
                "%d models are registered and the outer loop averages one. "
                "Name the one being trained with ravex.track(model=...)"
                % len(models)
            )

        self._rt._check_node_shards()
        address = self._rt.config.outer_rendezvous
        joining = False
        ceiling = None
        if address:
            # GPU-129: a store of Ravex's own, outside every training process,
            # and node numbers handed out as nodes arrive instead of ranks
            # assigned once, to everybody at the same moment, by torchrun.
            store, rank, world, joining = self._rt._join_rendezvous(address)
            ceiling = partial(_rendezvous.registered, store)
            if not self._rt._knows_its_run():
                # GPU-135: nodes started on their own each describe a run of
                # their own unless they are told which one they are.
                _rt_mod.logger.warning(
                    "No run_id is set: this node records a run of its own, and "
                    "the platform shows as many runs as there are nodes. Give "
                    "every node the same run_id (RAVEX_RUN_ID) to make them one."
                )
        else:
            store = rendezvous_store()
            rank, world = get_rank(), get_world_size()
        if store is None:
            # Worth being precise about, because it reads like a
            # fault-tolerance limit and is not one. The process group is used
            # for its *store* — addresses and the job token — and never for
            # the exchange, so a rank dying breaks a group nothing here
            # touches. What it constrains is the start: `init_process_group`
            # is collective, so everyone has to be present once.
            raise _rt_mod.NoPeers(
                "no rendezvous store: the outer loop takes peer addresses and "
                "the job token from torch's store, which exists only after "
                "init_process_group. Launch under torchrun (across machines "
                "with --rdzv-backend=c10d), or start `ravex rendezvous` and "
                "give its address as outer_rendezvous"
            )

        if not address and world < 2:
            raise _rt_mod.NoPeers("world size is %d; a round needs peers" % world)

        # The set this node exchanges with is now asked for **per round**
        # rather than computed once (GPU-121). Computed once, a node that joins
        # a run in progress appears in it nowhere and no amount of announcing
        # helps; asked per round, membership is a function of the round number
        # and every member computes the same answer for the same round.
        self._rt._membership = Membership(store, rank, world, ceiling=ceiling)
        self._rt.store_for_joins = store
        root = self._rt._outer_root() or _rt_mod.os.path.join(self._rt._rounds_base(), str(rank))
        exchange = self._rt._open_exchange(rank, store, root)
        self._rt._exchange = exchange
        self._rt._region_exchanges = self._rt._open_region_exchanges(rank, store, root, exchange)

        loop = OuterLoop(
            models[0],
            inner_steps=self._rt.config.outer_inner_steps,
            round_seconds=self._rt.config.outer_round_seconds or None,
            lr=self._rt.config.outer_lr,
            momentum=self._rt.config.outer_momentum,
            momentum_warmup=self._rt.config.outer_momentum_warmup,
            combine_mode=self._rt.config.outer_combine,
            # **On the host, and it is not a preference** (GPU-124). A round
            # report is a moonclip snapshot and moonclip reads host memory, so
            # an outer state in VRAM is not publishable at all: with the model
            # on CUDA this raised before the seed round, Ravex said so, and the
            # run carried on training locally - which is two boxes holding two
            # models, not a degraded one. Left unpassed, the snapshot was born
            # wherever the model was, and every test and bench in this
            # repository is on CPU, so nothing ever exercised the other case.
            #
            # `snapshot` already documented the second reason: two extra copies
            # of the parameters live here, and keeping them off the accelerator
            # is the difference between a model fitting on a cheap box and not.
            # The cost is one host-device transfer per round, against a round
            # measured in seconds of network.
            device="cpu",
            node=str(rank),
        )

        # Before anything else, and it is not optional: every node has to hold
        # the same outer parameters or the difference between them is never
        # touched again. See `adopt_outer_state` for what that looks like from
        # the outside, which is a run that appears to be working.
        deadline = _rt_mod.time.monotonic() + self._rt.config.outer_deadline
        if joining:
            # A run already going. The outer parameters come from the members,
            # published for a round boundary they all agree on — not from a
            # seed round, which is long over. See `membership.join`.
            if not join_run(
                store, exchange, loop, rank, world, deadline,
                window=self._rt._membership.span(),
            ):
                raise RuntimeError(
                    "could not join the run within %ds. Nothing was published, "
                    "so the members closed their rounds without this node"
                    % self._rt.config.outer_deadline
                )
            self._rt._membership.take_in_joined()
        else:
            self._rt._load_resumed_outer(loop)
            # The node that had got furthest gives everyone its state (GPU-212):
            # resumed from checkpoints of different ages, the run goes on from
            # the newest, not from whichever node registered first. A run that
            # starts fresh has every node at round 0, and that is rank 0.
            # Before saying how far it got: nobody asks for the seed until the
            # source is decided, and nobody decides before hearing every node.
            exchange.forget_state(SEED_ROUND)
            # A node that could not read its state is never the source while
            # one that did is (GPU-618): it is healed by the seed round, and
            # only a run where none could read refuses.
            source = seed_source(
                store, exchange.scope_base or exchange.scope, rank, world,
                UNREAD if self._rt._outer_unread is not None
                else (int(loop.round_number), int(loop.model_steps)),
                deadline,
            )
            if not adopt_run_state(loop, exchange, source, rank, deadline):
                raise RuntimeError(
                    "could not take the run's starting state from node %d within "
                    "%ds. Training on this node's own would put it a fixed "
                    "distance from every peer for the rest of the run"
                    % (source, self._rt.config.outer_deadline)
                )
            # Training rounds start after the seed round, which used number 0;
            # a resumed run carries on from the round its source was in.
            loop.round_number = max(int(loop.round_number), SEED_ROUND + 1)
        # What every node now holds, saved before the first round closes: a
        # resume in between would otherwise start the loop from the weights.
        self._rt._save_outer_state(loop)
        self._rt._outer_peers = self._rt._membership.peers_at(loop.round_number)
        self._rt._say_who_is_unreachable(exchange, self._rt._outer_peers)
        _rt_mod.logger.info(
            "Outer loop on: %s, %d inner step(s) per round%s%s, reports staged "
            "in %s.",
            "node %d, joined at round %d" % (rank, loop.round_number)
            if joining
            else "rank %d of %d" % (rank, world),
            loop.inner_steps or self._rt.config.outer_inner_steps,
            " to start, moved by the link between %d and %d to wait %.0f%% "
            "of the round for the network" % (
                self._rt.config.outer_min_inner_steps,
                self._rt.config.outer_max_inner_steps,
                100.0 * self._rt.config.network_share,
            )
            if self._rt.config.outer_auto_steps
            else "",
            " or %.0fs" % self._rt.config.outer_round_seconds
            if self._rt.config.outer_round_seconds
            else "",
            root,
        )
        return loop

    def _outer_store_backend(self):
        """The store the outer loop's state is saved in, opened on first use.

        GPU-212; see :func:`ravex._backends.outer_store_config`. Not opened
        with the checkpoints' backend: by the time the loop exists the resume
        has happened, a store restored from the bucket has brought this one
        down with it, and a run that never builds an outer loop never makes
        the directory.
        """
        if self._rt._outer_store is None:
            from ravex._backends import _per_rank_config, get_backend, outer_store_config

            # One store per shard of a node (GPU-213): each process holds the
            # outer state of its own shard, in a rank directory as a per-rank
            # checkpoint's is.
            per_rank = self._rt._per_rank_active() or self._rt._node_shard() is not None
            self._rt._outer_store = get_backend(
                outer_store_config(_per_rank_config(self._rt.config, per_rank))
            )
        return self._rt._outer_store

    def _save_outer_state(self, loop) -> None:
        """Save ``loop``'s state under this step, for a resume to start from.

        GPU-212. Called where the state changes - the start, a round closing,
        a rejoin - and nowhere else, which is the whole point of keeping it
        apart from the checkpoint. Its step is the checkpoints' own: a round
        closes at a batch boundary before the checkpoint of that boundary is
        taken, so the checkpoint at step ``k`` already holds the weights the
        state saved at ``k`` goes with, and so does every one after it until
        the next round closes. Written by whichever process writes the
        checkpoints. Not copied here (GPU-443): both backends take their own
        copy before ``save`` returns - Moonclip its shadow copy, ``torch_save``
        a ``_cpu_copy`` - so a copy here was the whole state twice over, on a
        state that is already in host memory.
        """
        if not self._rt._enabled or not (self._rt._per_rank_active() or _rt_mod.is_main_process()):
            return
        step = int(self._rt.registry.step_count)
        try:
            self._rt._outer_store_backend().save(
                step,
                loop.state_dict(),
                {"step": str(step), "round": str(int(loop.round_number))},
            )
        except Exception as exc:
            # The run trains on. What is lost is a resume from here taking
            # the momentum with it, and the next round tries again.
            _rt_mod.logger.warning(
                "Could not save the outer loop's state at round %d (%s: %s); a "
                "resume before the next round starts the loop from the weights",
                loop.round_number, type(exc).__name__, exc,
            )

    @staticmethod
    def _outer_state_at(store, step: int):
        """The newest outer state ``store`` holds at or before ``step``, and
        the step it was saved at - ``(None, None)`` if there is none."""
        if store is None:
            return None, None
        earlier = [known for known in store.known_steps() if known <= step]
        if not earlier:
            return None, None
        saved = max(earlier)
        return store.load_step(saved), saved

    def _load_resumed_outer(self, loop) -> None:
        """Put the outer state the resumed checkpoint goes with into ``loop``.

        GPU-212. The newest state saved at or before the step the run resumed
        from: the state changes only when a round closes, so that one is
        what the loop held at that step. A fork brings its parent's, read by
        :meth:`_fork` while the parent's store was open. Nothing about where
        in its round the step was is kept: the seed round puts every node back
        at its round's start, the furthest node's.

        A resume takes the saved outer hyperparameters, the momentum among
        them, as it takes the inner optimizer's; a fork, or a run told to keep
        its script's hyperparameters, keeps the ones it was started with -
        changing them is what those are for. With no state saved - a run from
        before this was saved, a parent that trained on one node - the loop
        starts from the weights as it always did. State that is there and
        cannot be read is not that: the node is marked (``_outer_unread``),
        never chosen as the seed round's source while another node read its
        own, and so takes that node's state; when no node could, the run
        refuses (:func:`ravex._dist.exchange.seed_source`, GPU-618).
        """
        manager = self._rt._resume_manager
        if manager is None:
            return
        state = getattr(manager, "restored_outer", None)
        saved = getattr(manager, "restored_outer_step", None)
        resumed = getattr(manager, "restored_step", None)
        if state is None and resumed is not None and self._rt._fork_parent is None:
            try:
                store = self._rt._outer_store_backend()
                if not store.known_steps() and self._rt.config.storage.is_remote:
                    # The checkpoints came from somewhere this one did not:
                    # their own store was already here and this one was not.
                    store.restore_from_remote()
                state, saved = self._rt._outer_state_at(store, int(resumed))
            except Exception as exc:
                self._rt._outer_unread = exc
                _rt_mod.logger.warning(
                    "Could not read the outer loop's saved state (%s: %s); this "
                    "node takes the state of the furthest node that read its own",
                    type(exc).__name__, exc,
                )
                return
            if state is None:
                _rt_mod.logger.info(
                    "No outer loop state saved at or before step %d; the loop "
                    "starts from this node's weights, with no momentum.", resumed,
                )
        if not state:
            return
        chosen = loop.optimizer.state_dict()
        try:
            loop.load_state_dict(state)
        except Exception as exc:
            self._rt._outer_unread = exc
            _rt_mod.logger.warning(
                "The checkpoint's outer loop state could not be loaded (%s: %s); "
                "this node takes the state of the furthest node that read its own",
                type(exc).__name__, exc,
            )
            return
        if self._rt._fork_parent is not None or self._rt.config.keep_hyperparameters:
            for name in ("lr", "momentum", "nesterov", "momentum_warmup"):
                setattr(loop.optimizer, name, chosen[name])
        _rt_mod.logger.info(
            "Outer loop resumed at round %d, %d model step(s), from its state "
            "saved at step %s.",
            loop.round_number, loop.model_steps, saved,
        )

    def _say_who_is_unreachable(self, exchange, peers) -> None:
        """Warn, at the start, about every peer this node cannot connect to.

        Across regions it changes nothing about the run - a round closes over
        whoever answered either way - but it says *why* a node will be left
        out, and says it before the first round rather than as a peer that
        seemed slow (GPU-186).

        Within this node's own region it stops the run instead
        (:class:`RegionUnreachable`, GPU-233): a region's round is closed by
        its members together, and two that cannot connect would train as two
        models. A peer that has not said where it listens is only warned
        about: it may still be starting, and nothing says it is in the region.
        """
        try:
            missing = exchange.unreachable(peers)
        except Exception as exc:
            _rt_mod.logger.debug("Could not check which peers are reachable: %s", exc)
            return
        region = self._rt.config.outer_region
        dialled = {peer: address for peer, address in missing.items() if address is not None}
        if region and dialled:
            from ravex._dist.exchange import RegionUnreachable, regions_of

            scope = exchange.scope_base or exchange.scope
            theirs = regions_of(exchange.store, scope, dialled, _rt_mod.time.monotonic() + 10.0)
            mates = {peer: address for peer, address in dialled.items() if theirs.get(peer) == region}
            if mates:
                raise RegionUnreachable(region, exchange.rank, mates)
        for peer, address in sorted(missing.items()):
            if address is None:
                _rt_mod.logger.warning(
                    "Node %s has not said where it listens: it may still be "
                    "starting, or it never reached the rendezvous.", peer,
                )
            else:
                _rt_mod.logger.warning(
                    "This node cannot connect to node %s at %s. Every round "
                    "will close without one of the two: the network between "
                    "them does not carry it.", peer, address,
                )

    def _open_exchange(self, rank, store, root):
        from ravex._dist import rendezvous as _rendezvous
        from ravex._dist.exchange import DeltaExchange

        address = self._rt._rendezvous_at
        exchange = DeltaExchange(
            rank,
            store,
            root=root,
            node=str(rank),
            compression_level=self._rt.config.compression_level,
            save_dtype=self._rt.config.outer_save_dtype,
            route_toward=_rendezvous.parse_address(address)[0] if address else None,
        )
        if not exchange.start():
            raise RuntimeError("the round exchange could not open its listener")
        return exchange

    def _open_region_exchanges(self, rank, store, root, main) -> Optional[Dict[str, Any]]:
        """The exchanges of a round over regions, or None for a flat round.

        GPU-143. Three, each with a namespace of its own on the store - the
        region's, the delegates', the results' - so the round each one decides
        is never another's. This node's region goes on the store for the life
        of the job, where every node reads its peers' from.
        """
        region = self._rt.config.outer_region
        if not region:
            return None
        from ravex._dist import rendezvous as _rendezvous
        from ravex._dist.exchange import (
            DELEGATES_NAMESPACE, REGION_NAMESPACE, RESULTS_NAMESPACE,
            DeltaExchange, announce_region,
        )

        address = self._rt._rendezvous_at
        roles = {
            "region": (REGION_NAMESPACE % region, self._rt.config.outer_save_dtype),
            # The link between regions is the slow one: the aggregates travel
            # cast exactly as a node's delta does on a flat round.
            "delegates": (DELEGATES_NAMESPACE, self._rt.config.outer_save_dtype),
            # Exact: every node takes the step with this very tensor, and a
            # cast here would be one rounding nobody combines away.
            "results": (RESULTS_NAMESPACE, None),
        }
        opened: Dict[str, Any] = {}
        for role, (namespace, save_dtype) in roles.items():
            exchange = DeltaExchange(
                rank,
                store,
                root=_rt_mod.os.path.join(root, role),
                node=str(rank),
                compression_level=self._rt.config.compression_level,
                save_dtype=save_dtype,
                route_toward=_rendezvous.parse_address(address)[0] if address else None,
                namespace=namespace,
                inherit=main,
            )
            if not exchange.start():
                for other in opened.values():
                    other.close()
                raise RuntimeError("the %s exchange could not open its listener" % role)
            opened[role] = exchange
        announce_region(store, main.scope_base or main.scope, rank, region)
        _rt_mod.logger.info("Outer rounds over regions: this node is in region %r.", region)
        return opened

    def _close_region_exchanges(self, linger: float) -> None:
        if not self._rt._region_exchanges:
            return
        # Each waits for the peers that fetch from it, and only those. Waiting
        # on every peer of the run, as the flat exchange does, held each of
        # the three for the whole linger - nobody outside a region fetches
        # from its exchange - and a node took four minutes to leave a run on
        # four real machines (GPU-143).
        report = self._rt._last_region_report or {}
        rank = next(iter(self._rt._region_exchanges.values())).rank
        mates = [m for m in report.get("region_members") or [] if m != rank]
        expect = {
            "region": mates,
            "delegates": [d for d in report.get("delegates") or [] if d != rank],
            "results": mates if report.get("delegate") == rank else [],
        }
        for role, exchange in self._rt._region_exchanges.items():
            try:
                exchange.close(linger=linger, expect=expect.get(role) or None)
            except Exception:
                pass
        self._rt._region_exchanges = None

    def _leave_and_rejoin(self, cause: Exception, linger: bool = True) -> None:
        """This node cannot stay on the run's model: leave it, and come back.

        GPU-142. Reached when a round was decided over a set this node cannot
        average, or when anything else went wrong in a round in a way that
        leaves it unknown whether this node took the step the others took.
        Carrying on is two models; the only other honest outcome used to be
        stopping the training script.

        With a rendezvous of Ravex's own, a node can instead do what a
        relaunched one would: declare its number gone (`membership.leave`, so
        joins stop waiting for its acknowledgement), take a new number, and
        come in through `membership.join`, which hands it the outer parameters
        and momentum every member holds. The training loop sees a pause.

        Under torchrun a rank is fixed for the life of the group and there is
        no new number to take, so there it stops, and torchrun's own restart is
        what brings it back.
        """
        from functools import partial

        from ravex._dist import rendezvous as _rendezvous
        from ravex._dist.membership import Membership, leave
        from ravex._dist.membership import join as join_run

        if not self._rt.config.outer_rendezvous or self._rt.store_for_joins is None:
            raise cause
        if self._rt._rendezvous_lost():
            # Not this node off the model: the server is gone, and with it
            # every number there is to take (GPU-229).
            self._rt._fail_over(cause)
            return
        store = self._rt.store_for_joins
        old = self._rt._membership.rank
        base = self._rt._membership.base_world
        _rt_mod.logger.warning(
            "Leaving the run as node %d at round %d and rejoining under a new "
            "number: %s",
            old, self._rt._outer.round_number, cause,
        )
        try:
            leave(store, old, self._rt._outer.round_number)
        except Exception as exc:
            _rt_mod.logger.warning("Could not declare node %d gone: %s", old, exc)
        # Lingering first: a peer may still need a report relayed from here.
        # Not on an exchange opened by a failover a moment ago, which has
        # published nothing: there it waited the full minute for peers to take
        # a round nobody wrote, and the run went on without this node meanwhile.
        try:
            self._rt._exchange.close(
                linger=min(60, self._rt.config.outer_deadline) if linger else 0,
                expect=self._rt._outer_peers,
            )
        except Exception:
            pass
        self._rt._close_region_exchanges(
            min(60.0, float(self._rt.config.outer_deadline)) if linger else 0.0
        )

        node = _rendezvous.register(store)
        membership = Membership(
            store, node, base, ceiling=partial(_rendezvous.registered, store)
        )
        root = self._rt._round_root(node)
        exchange = self._rt._open_exchange(node, store, root)
        self._rt._exchange = exchange
        self._rt._region_exchanges = self._rt._open_region_exchanges(node, store, root, exchange)
        self._rt._outer.node = str(node)
        deadline = _rt_mod.time.monotonic() + self._rt.config.outer_deadline
        if not join_run(
            store, exchange, self._rt._outer, node, base, deadline,
            window=membership.span(),
        ):
            exchange.close()
            from ravex._dist.membership import RunOver, everyone_left, run_members

            # Every node that was in the run, the ones that joined too
            # (GPU-408): a run whose starting nodes all left may still be
            # going on the nodes that replaced them.
            if everyone_left(store, run_members(store, base, node, membership.span())):
                # Not a failure: the others finished while this node was out.
                raise RunOver(
                    "the run ended while node %d was out of it; every member has finished" % old
                ) from cause
            raise cause
        membership.take_in_joined()
        self._rt._membership = membership
        self._rt._outer_peers = membership.peers_at(self._rt._outer.round_number)
        _rt_mod.logger.warning(
            "Rejoined the run as node %d at round %d.", node, self._rt._outer.round_number
        )
        # The members' state, taken in place of this node's own.
        self._rt._save_outer_state(self._rt._outer)

    def _rounds_base(self) -> str:
        """Where round reports are staged unless ``outer_root`` says: beside
        the checkpoint store, ``<store>.rounds``, never inside it (GPU-240).
        Inside, the closing sync carried every report up to the bucket and a
        restore brought them back down - 24 files and 6.7 MB per node in the
        GPU-235 bench - for files that matter only while their round is open.
        Nothing reads them from the store: a peer fetches a report over the
        exchange, and a rejoin or a failover opens a directory of its own."""
        return _rt_mod.os.path.normpath(self._rt.config.storage.path) + ".rounds" + self._rt._shard_suffix()

    def _round_root(self, node: int) -> str:
        """Where node ``node`` stages its round reports. Under the epoch, after
        a failover: numbers start from zero again there, and a directory of
        the previous epoch's node with the same number is not this one's."""
        base = self._rt._outer_root() or self._rt._rounds_base()
        if self._rt._epoch:
            base = _rt_mod.os.path.join(base, "e%d" % self._rt._epoch)
        return _rt_mod.os.path.join(base, "node%d" % node) if self._rt.config.outer_root else \
            _rt_mod.os.path.join(base, str(node))

    def _rendezvous_lost(self) -> bool:
        """Whether the run's server is gone, rather than this node off the
        model. Asked twice, a few seconds apart: one read lost on a busy link
        is not worth moving the run for. Only a run given somewhere else to
        go asks at all."""
        from ravex._dist import rendezvous as _rendezvous

        if len(_rendezvous.candidates(self._rt.config.outer_rendezvous)) < 2:
            return False
        store = self._rt.store_for_joins
        for attempt in range(2):
            if _rendezvous.alive(store):
                _rendezvous.restore_timeout(store, float(self._rt.config.outer_deadline))
                return False
            if attempt == 0:
                _rt_mod.time.sleep(_rendezvous.PROBE_TIMEOUT)
        return True

    def _fail_over(self, cause: Exception) -> None:
        """Carry the run on to a new epoch of the rendezvous (GPU-229).

        The server is gone, so is every key on it, and this node cannot take a
        number anywhere. What it does instead is what the run did at its
        start, on a store elected among the candidates: register, wait for
        the others that start the epoch, and take the outer parameters from
        one of them in a seed round. See `ravex._dist.rendezvous` for why an
        epoch and not a copy of the old store.

        **The quorum is what keeps it one model.** An epoch is started by more
        than half of the nodes of the last round this node closed, and no
        more: a node that registers after them joins it in progress. Two
        servers elected at once - candidates that noticed the loss together -
        cannot both gather more than half of the same nodes, each node
        registering once, so at most one epoch ever opens. A node left on the
        other stops, as it would have without a failover.

        **The seed comes from the node that got furthest.** The server may
        have died while a round was being decided: some nodes took the step,
        some never learnt the decision. Every base member says which round it
        is at, and the one at the highest is the seed's source. A node that
        was behind holds the source's parameters after the seed but not its
        momentum, so it then leaves and rejoins, which hands it both.
        """
        from functools import partial

        from ravex._dist import rendezvous as _rendezvous
        from ravex._dist.exchange import RoundSplitError, adopt_outer_state
        from ravex._dist.membership import Membership
        from ravex._dist.membership import join as join_run

        addresses = _rendezvous.candidates(self._rt.config.outer_rendezvous)
        job = self._rt._outer_job()
        patience = float(self._rt.config.outer_deadline)
        epoch = self._rt._epoch + 1
        # The last round's peers are the others; the round was this node's too.
        size = len(set(self._rt._outer_peers or []) | {self._rt._membership.rank})
        quorum = size // 2 + 1
        mine = int(self._rt._outer.round_number)
        _rt_mod.logger.warning(
            "The rendezvous at %s does not answer (%s). Moving the run to "
            "epoch %d on one of %s; it goes on once %d of the %d node(s) of "
            "the last round are there.",
            self._rt._rendezvous_at, cause, epoch, ", ".join(addresses), quorum, size,
        )
        # The old store is gone; nothing of the exchanges is worth lingering
        # for, since no peer can learn a decision to fetch for.
        try:
            self._rt._exchange.close(linger=0)
        except Exception:
            pass
        self._rt._close_region_exchanges(0.0)

        deadline = _rt_mod.time.monotonic() + patience
        store, where, node, base = self._rt._enter_epoch(addresses, job, epoch, quorum, deadline, cause)
        self._rt._epoch, self._rt._rendezvous_at = epoch, where
        self._rt.store_for_joins = store
        membership = Membership(
            store, node, base, ceiling=partial(_rendezvous.registered, store)
        )
        root = self._rt._round_root(node)
        exchange = self._rt._open_exchange(node, store, root)
        self._rt._exchange = exchange
        self._rt._region_exchanges = self._rt._open_region_exchanges(node, store, root, exchange)
        self._rt._outer.node = str(node)

        if node >= base:
            # The epoch was started without this node: in through the join,
            # like any node arriving in a run already going.
            if not join_run(
                store, exchange, self._rt._outer, node, base,
                _rt_mod.time.monotonic() + patience, window=membership.span(),
            ):
                raise RuntimeError(
                    "could not join epoch %d of the run within %ds" % (epoch, patience)
                ) from cause
            membership.take_in_joined()
            self._rt._membership = membership
            self._rt._outer_peers = membership.peers_at(self._rt._outer.round_number)
            _rt_mod.logger.warning(
                "Joined epoch %d of the run as node %d at round %d.",
                epoch, node, self._rt._outer.round_number,
            )
            self._rt._save_outer_state(self._rt._outer)
            return

        store.set(_rt_mod._FAILOVER_ROUND_KEY % node, str(mine))
        keys = [_rt_mod._FAILOVER_ROUND_KEY % other for other in range(base)]
        while not store.check(keys):
            if _rt_mod.time.monotonic() >= deadline:
                raise RuntimeError(
                    "the nodes starting epoch %d did not all say which round "
                    "they were at within %ds" % (epoch, patience)
                ) from cause
            _rt_mod.time.sleep(_rendezvous.POLL)
        rounds = [int(store.get(key)) for key in keys]
        furthest = max(rounds)
        source = rounds.index(furthest)
        if not adopt_outer_state(self._rt._outer, exchange, source, node, deadline):
            raise RuntimeError(
                "could not take the outer parameters from node %d of epoch %d "
                "within %ds" % (source, epoch, patience)
            ) from cause
        _rendezvous.opened(where, job, epoch, store)
        self._rt._outer.round_number = furthest + 1
        self._rt._membership = membership
        self._rt._outer_peers = membership.peers_at(self._rt._outer.round_number)
        _rt_mod.logger.warning(
            "Carried on in epoch %d as node %d of %d, at round %d, rendezvous "
            "at %s; parameters from node %d.",
            epoch, node, base, self._rt._outer.round_number, where, source,
        )
        self._rt._save_outer_state(self._rt._outer)
        if mine < furthest:
            self._rt._leave_and_rejoin(RoundSplitError(
                "this node was at round %d when the rendezvous died and node "
                "%d at round %d: it holds that node's parameters now, not its "
                "momentum" % (mine, source, furthest)
            ), linger=False)

    def _enter_epoch(self, addresses, job, epoch, quorum, deadline, cause):
        """Find or open ``epoch``'s server, take a number on it and, for a node
        that starts the epoch, wait for the others that do. ``(store, address,
        node, base)``.

        Done again from the election when the server found goes away before
        the epoch opens: two candidates that noticed the loss at once may
        both have opened one, and the one placed later in the list closes
        its own on finding the other (`rendezvous.elect`). A node already
        registered on the closed one has a number nobody will count, and
        looks again rather than waiting out the deadline on it.
        """
        from ravex._dist import rendezvous as _rendezvous

        patience = float(self._rt.config.outer_deadline)
        while True:
            try:
                store, where, process = _rendezvous.elect(
                    addresses, self._rt.config.outer_member, job, epoch, deadline,
                    timeout=patience,
                )
            except TimeoutError as exc:
                raise RuntimeError(
                    "the rendezvous died and no other could be reached or opened "
                    "(%s); this node cannot stay on the run's model" % exc
                ) from cause
            if process is not None:
                self._rt._hosting = process
            try:
                node = _rendezvous.register(store)
                raw = store.compare_set(_rt_mod._FAILOVER_BASE_KEY, "", str(quorum))
                base = int(raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw)
                if node >= base or _rendezvous.wait_for_base(store, base, deadline):
                    return store, where, node, base
                count = _rendezvous.registered(store)
            except Exception as exc:
                if type(exc).__name__ != "DistNetworkError" or _rt_mod.time.monotonic() >= deadline:
                    raise
                _rt_mod.logger.warning(
                    "Epoch %d's rendezvous at %s went away before the epoch "
                    "opened; looking again.", epoch, where,
                )
                continue
            raise RuntimeError(
                "only %d of the %d node(s) needed to carry the run on reached "
                "epoch %d's rendezvous at %s within %ds: fewer than half of the "
                "last round's nodes may be on this side of the network, and "
                "going on without them could train a second model"
                % (count, base, epoch, where, patience)
            ) from cause

    def _join_rendezvous(self, address):
        """Reach a ``ravex rendezvous`` and take a node number there (GPU-129).

        Returns ``(store, node, base_world, joining)``. A base member returns
        once every base member has arrived, so that the seed round has somebody
        to take the starting parameters from. A joiner returns at once: the rest
        of its way in is `membership.join`, which needs the exchange built first.
        """
        from ravex._dist import rendezvous as _rendezvous

        job = self._rt._outer_job()
        base = int(self._rt.config.outer_min_nodes)
        addresses = _rendezvous.candidates(address)
        patience = float(self._rt.config.outer_deadline)
        if len(addresses) == 1:
            # Reached first, on its own: a rendezvous behind a network that
            # drops this node's packets is said in two minutes as the run's
            # machines being apart, not after `outer_deadline` as a generic
            # error, two GPUs paid for nothing meanwhile (GPU-242).
            _rendezvous.reach(addresses[0], _rt_mod.time.monotonic() + patience)
            store = _rendezvous.connect(addresses[0], job, timeout=patience)
            self._rt._rendezvous_at = address = addresses[0]
        else:
            # The run may have moved since it started (GPU-229): the newest
            # epoch any candidate serves is where it is now.
            store, epoch, address = _rendezvous.current(
                addresses, job, _rt_mod.time.monotonic() + patience, timeout=patience
            )
            self._rt._epoch, self._rt._rendezvous_at = epoch, address
            if epoch:
                base = int(store.get(_rt_mod._FAILOVER_BASE_KEY))
                node = _rendezvous.register(store)
                _rt_mod.logger.info(
                    "Node %d at the rendezvous %s, epoch %d of job %s: the run "
                    "is going, so this one joins it in progress.",
                    node, address, epoch, job,
                )
                return store, node, base, True
        # A base member takes its own place in the run when it knows it, not
        # the order it arrived in: on a resume the node that restored its
        # store first was rank 0, and the logs read the console's node 1 as
        # node 0 (GPU-237).
        node, joining = _rendezvous.take_number(store, base, self._rt.config.outer_member)
        if joining:
            _rt_mod.logger.info(
                "Node %d at the rendezvous %s, job %s: the %d node(s) that start "
                "the run are already there, so this one joins it in progress.",
                node, address, job, base,
            )
            return store, node, base, True
        _rt_mod.logger.info(
            "Node %d of the %d that start job %s, at the rendezvous %s.",
            node, base, job, address,
        )
        if not _rendezvous.wait_for_base(
            store, base, _rt_mod.time.monotonic() + self._rt.config.outer_deadline
        ):
            raise RuntimeError(
                "only %d of the %d node(s) that start job %s reached the "
                "rendezvous within %ds"
                % (_rendezvous.registered(store), base, job,
                   self._rt.config.outer_deadline)
            )
        return store, node, base, False

    def _warn_if_no_round_boundary(self, outer) -> None:
        """Say it when a round is due and nothing ever closes it.

        `_round_due` goes up inside `optimizer.step()` and comes down at the
        next batch boundary. A loop with no DataLoader, and whose trained
        model's forward Ravex does not see (GPU-276), is handed no boundary,
        so unless it calls `ravex.batch_boundary()` the flag stays
        up for the rest of the run: no round closes, no delta is exchanged,
        and every node trains its own model to the end while the log says
        nothing at all. The silence is the defect worth fixing here — more
        than the missing call, which the message names.

        Once per process. A run that has been told has been told.
        """
        if self._rt._round_boundary_warned or not self._rt._round_due:
            return
        if self._rt._round_due_at is None:
            return
        waited = self._rt.registry.step_count - self._rt._round_due_at
        if waited < _rt_mod._ROUND_BOUNDARY_GRACE_STEPS:
            return

        self._rt._round_boundary_warned = True
        _rt_mod.logger.warning(
            "Outer round %d has been ready to close for %d optimizer steps "
            "and nothing has closed it. Ravex takes the batch boundary from "
            "the DataLoader iterator or from the first forward of the trained "
            "model after each step, and this loop gives it neither, so that "
            "moment never arrives: no round will close before the run ends, "
            "no delta will be exchanged with the peers until then, and this "
            "node will train alone in the meantime. Call ravex.batch_boundary() "
            "at the top of each training iteration.",
            outer.round_number,
            waited,
        )

    def _close_outer_round(self) -> None:
        """Exchange deltas with the peers and take the outer step.

        A round has two acceptable outcomes for a node, and only two (GPU-140,
        GPU-142): it applies exactly the set the store decided, or it leaves
        the run. Skipping the step while the others take it - which is what
        this used to do on any failure, calling it a lost round - is a second
        model. So anything that goes wrong before the decision is absorbed
        (`close_round` then offers nothing and applies the others'), and
        anything that leaves this node off the others' model goes to
        :meth:`_leave_and_rejoin`.

        **With `outer_overlap` the round is launched, not closed (GPU-230).**
        The previous one is landed first - waited for, if the network is not
        done with it - so at most one round is ever in flight and every round
        starts from the outer parameters the last one decided. Then the joins
        are served and the peers asked for exactly as for a blocking round,
        and the exchange goes to a thread while the training goes on. Its
        failures come back through :meth:`_land_round` to the same two
        branches, on this thread.
        """
        if not self._rt._outer or self._rt._exchange is None:
            return
        if self._rt.config.outer_overlap and not self._rt._land_round(wait=True):
            # The round in flight left this node off the run's model, and it
            # has rejoined: the training since went with it, and the round it
            # would have launched was trained on parameters nobody holds.
            return
        started = _rt_mod.time.monotonic()
        # What the round cost in training, for the H the next one gets
        # (GPU-231); read before the exchange starts the next round.
        trained_seconds = self._rt._outer.trained_seconds()
        trained_steps = int(self._rt._outer.steps_this_round)
        try:
            self._rt._before_round()
            means = self._rt._round_means.take() if self._rt._round_means is not None else None
            # Kept here until the round lands, which with `outer_overlap` is at
            # the next boundary, before this line runs again (GPU-274).
            self._rt._round_histograms = (
                self._rt._round_means.take_histograms() if self._rt._round_means is not None else {}
            )
            if self._rt.config.outer_overlap:
                self._rt._launch_round(means)
                return
            report = self._rt._round_work(
                self._rt._outer, self._rt._exchange, self._rt._region_exchanges,
                self._rt._outer_peers, means,
            )
        except Exception as exc:
            self._rt._round_failed(exc)
            return
        report["stalled_seconds"] = _rt_mod.time.monotonic() - started
        self._rt._spent["comm"] += report["stalled_seconds"]
        report["trained_seconds"] = trained_seconds
        report["trained_steps"] = trained_steps
        self._rt._round_closed(report, _rt_mod.time.monotonic() - started)

    def _before_round(self) -> None:
        """What a round boundary does before the round's own work: serve the
        joins and ask who the peers are, at the round number every member
        agrees on. On the training thread, with no round in flight."""
        from ravex._dist.membership import MembershipError, serve_joins

        if self._rt._membership is None:
            return
        # Every member serves a join, a node that joined too (GPU-408): it
        # holds what the starting nodes hold, and once they have all been
        # replaced it is the only one that can take a new node in.
        try:
            serve_joins(
                self._rt.store_for_joins, self._rt._exchange, self._rt._outer,
                self._rt._membership,
            )
        except MembershipError:
            raise
        except Exception as exc:
            # A joiner waits for every acknowledgement and takes
            # state from any member, so one member failing here
            # costs it a retry, not a split.
            _rt_mod.logger.warning("Could not serve joins this round: %s", exc)
        try:
            self._rt._outer_peers = self._rt._membership.peers_at(self._rt._outer.round_number)
        except MembershipError:
            raise
        except Exception as exc:
            # Last round's peers. Who is asked no longer decides what
            # is averaged; the store does.
            _rt_mod.logger.warning("Could not refresh the peer set: %s", exc)

    def _round_work(self, loop, exchange, regions, peers, means) -> Dict[str, Any]:
        """The round itself: publish, gather, decide, recover, step.

        ``loop`` is the outer loop, or a :class:`RoundInFlight` on the
        round's own thread; everything else is passed in rather than read off
        ``self``, so a rejoin on the training thread cannot change what a
        round already under way is talking to.
        """
        from ravex._dist.exchange import close_round, close_round_regions

        if regions:
            return close_round_regions(
                loop,
                str(self._rt.config.outer_region),
                regions,
                peers,
                _rt_mod.time.monotonic() + self._rt.config.outer_deadline,
                metrics=means,
                error_feedback=self._rt.config.outer_error_feedback,
            )
        return close_round(
            loop,
            exchange,
            peers,
            _rt_mod.time.monotonic() + self._rt.config.outer_deadline,
            metrics=means,
            error_feedback=self._rt.config.outer_error_feedback,
        )

    def _round_failed(self, exc: BaseException) -> None:
        """A round that may have left this node off the others' model."""
        from ravex._dist.exchange import RoundSplitError
        from ravex._dist.membership import MembershipError

        if isinstance(exc, MembershipError):
            # `RoundSplitError` among them. Not swallowed and not abandoned:
            # the averages have differed, or would if this node carried on.
            self._rt._leave_and_rejoin(exc)
            return
        # Nothing is expected here any more - `close_round` absorbs what
        # it can - so whatever this is, it is unknown whether the others
        # took the step. Same answer.
        split = RoundSplitError("outer round failed: %s" % exc)
        split.__cause__ = exc
        self._rt._leave_and_rejoin(split)

    def _launch_round(self, means) -> None:
        """Take the round's delta and photograph, and send it off (GPU-230).

        A daemon thread: one stuck on a peer past every deadline must not keep
        the process alive after the training has ended, and the deadline it
        carries is the same `outer_deadline` a blocking round has.
        """
        flight = self._rt._outer.launch()
        holder = _RoundThread(flight)
        exchange, regions = self._rt._exchange, self._rt._region_exchanges
        peers = list(self._rt._outer_peers)

        def run() -> None:
            try:
                holder.report = self._rt._round_work(flight, exchange, regions, peers, means)
            except BaseException as exc:  # carried to the training thread
                holder.error = exc
            finally:
                holder.finished = _rt_mod.time.monotonic()
                holder.done.set()

        holder.thread = _rt_mod.threading.Thread(
            target=run, name="ravex-outer-round-%d" % flight.round_number, daemon=True
        )
        self._rt._flight = holder
        holder.thread.start()

    def _land_round(self, wait: bool = False, leaving: bool = False) -> bool:
        """Put the round in flight into the model, once it is back (GPU-230).

        ``wait`` blocks until it is: the next round's boundary does, so a
        round never starts from parameters the last decision has not reached,
        and the seconds spent there are the training's whole cost of the
        network - `stalled_seconds` in the round's report. Returns False if
        the round failed, True otherwise, including when there was nothing to
        land.

        ``leaving`` is the shutdown: a round that failed then is said and not
        acted on - the node is leaving the run anyway, and rejoining it to
        leave a moment later would only make the others wait for a join. It
        waits as long as the exchange lingers and no longer, since a shutdown
        may be a preemption with seconds to go.
        """
        holder = self._rt._flight
        if holder is None:
            return True
        if not holder.done.is_set():
            if not wait:
                return True
            stalled = _rt_mod.time.monotonic()
            holder.done.wait(
                min(60.0, float(self._rt.config.outer_deadline)) if leaving else None
            )
            holder.stalled = _rt_mod.time.monotonic() - stalled
            if not holder.done.is_set():
                self._rt._flight = None
                _rt_mod.logger.warning(
                    "Outer round %d was still in flight when the training ended; "
                    "this node leaves the run without it.",
                    holder.flight.round_number,
                )
                return False
        if holder.thread is not None:
            holder.thread.join()
        self._rt._flight = None
        if holder.error is not None:
            if leaving:
                _rt_mod.logger.warning(
                    "Outer round %d, in flight when the training ended, failed: "
                    "%s. This node leaves the run without it.",
                    holder.flight.round_number, holder.error,
                )
                return False
            self._rt._round_failed(holder.error)
            return False
        self._rt._outer.land(holder.flight)
        self._rt._outer.stalled(holder.stalled)
        report = holder.report
        report["stalled_seconds"] = holder.stalled
        self._rt._spent["comm"] += holder.stalled
        report["trained_seconds"] = holder.flight.trained_seconds
        report["trained_steps"] = holder.flight.steps
        report["landed_after_steps"] = int(self._rt._outer.steps_this_round)
        _rt_mod.logger.info(
            "Outer round %d landed %d local step(s) after it was launched; the "
            "training waited %.1fs of its %.1fs for it.",
            report["round"],
            report["landed_after_steps"],
            holder.stalled,
            holder.finished - holder.launched,
        )
        self._rt._round_closed(report, holder.finished - holder.launched)
        return True

    def _round_closed(self, report: Dict[str, Any], seconds: float) -> None:
        """Say where the round's seconds went, chart it, save the state."""
        # The split, not just the total. On loopback this line read "took
        # 0.0s" every time, which is the one number the whole architecture is
        # chosen around and it was never observed - see `close_round` and
        # GPU-117. `network` is what a slower link makes bigger; the rest is
        # the model's size, not the link's speed.
        _rt_mod.logger.info(
            "Outer round %d took %.1fs over %d node(s): %.1fs network "
            "(%.1fs of it waiting for a peer to reach the round), "
            "%.1fs delta, %.1fs publish (%.1fs waiting on a fetch), "
            "%.1fs deciding, %.1fs recovering, %.1fs outer step.",
            report["round"],
            seconds,
            report["nodes"],
            report.get("gather_seconds", 0.0),
            report.get("gather_wait_seconds", 0.0),
            report.get("delta_seconds", 0.0),
            report.get("publish_seconds", 0.0),
            report.get("publish_wait_seconds", 0.0),
            report.get("decide_seconds", 0.0),
            report.get("recover_seconds", 0.0),
            report.get("apply_seconds", 0.0),
        )
        if report.get("region") is not None:
            self._rt._last_region_report = report
            # A round over regions (GPU-143): of the network seconds above,
            # only the gather within this node's region; what the regions
            # cost is said here, apart.
            _rt_mod.logger.info(
                "Outer round %d over regions %s: this node in %r, delegate rank %s; "
                "%.1fs between regions (%.1fs of it waiting for another region).",
                report["round"],
                ",".join(report.get("regions") or []) or "-",
                report["region"],
                report.get("delegate"),
                report.get("between_seconds", 0.0),
                report.get("between_wait_seconds", 0.0),
            )
        self._rt._decide_inner_steps(report, seconds)
        self._rt._write_model_series(report, seconds)
        # The round is applied, and this is the state until the next closes.
        self._rt._save_outer_state(self._rt._outer)

    def _decide_inner_steps(self, report: Dict[str, Any], seconds: float) -> None:
        """Move H toward what the link asks for, the same on every node (GPU-231).

        ``seconds`` is the round's network as the training saw it: blocking,
        the whole exchange the training stood still for; with
        `outer_overlap`, launch to result, of which the training waited
        only ``stalled_seconds``. This node proposes from its own
        measurement, the store keeps the first proposal
        (:func:`ravex._dist.exchange.decide_inner_steps`), and every node
        takes that one, for the round now open when blocking and for the next
        one with `outer_overlap` - see :meth:`OuterLoop.set_inner_steps`.
        A round decided empty measured no exchange, and proposes no change.
        """
        loop = self._rt._outer
        exchange = self._rt._exchange
        if not self._rt.config.outer_auto_steps or loop is None or exchange is None:
            return
        if loop.inner_steps is None:
            return
        from ravex._dist.exchange import decide_inner_steps
        from ravex._dist.outer import next_inner_steps, rounds_ceiling

        overlap = bool(self._rt.config.outer_overlap)
        current = int(loop.inner_steps)
        # The run's rounds, when its length is known (GPU-282). From this
        # node's own steps: every node proposes, and every node takes the
        # first proposal on the store, so the ceiling is the same for all.
        max_steps = self._rt.config.max_steps
        ceiling = rounds_ceiling(
            max(0, int(max_steps) - int(self._rt.registry.step_count)) if max_steps else None,
            int(report["round"]) + 1,
            int(self._rt.config.outer_min_rounds),
        )
        proposal = current if ceiling is None else min(current, ceiling)
        if report.get("nodes"):
            proposal = next_inner_steps(
                current,
                trained_seconds=float(report.get("trained_seconds") or 0.0),
                trained_steps=int(report.get("trained_steps") or 0),
                network_seconds=float(seconds),
                overlap=overlap,
                share=self._rt.config.network_share,
                low=self._rt.config.outer_min_inner_steps,
                high=self._rt.config.outer_max_inner_steps,
                ceiling=ceiling,
            )
        try:
            store, scope = self._rt._inner_steps_road(exchange)
            decided = decide_inner_steps(
                store,
                scope,
                int(report["round"]),
                int(exchange.rank),
                proposal,
                _rt_mod.time.monotonic() + min(60.0, float(self._rt.config.outer_deadline)),
            )
        except Exception as exc:
            _rt_mod.logger.warning(
                "Could not read the H decided after outer round %s (%s: %s); "
                "this node keeps %d inner step(s) per round, and may wait for "
                "its peers until a later round is decided.",
                report.get("round"), type(exc).__name__, exc, current,
            )
            return
        report["inner_steps"] = decided
        loop.set_inner_steps(decided, now=not overlap)
        if decided != current:
            _rt_mod.logger.info(
                "Outer rounds go from %d to %d inner step(s) %s: round %d "
                "trained %.1fs and its network took %.1fs, against a target of "
                "%.0f%% of the round waiting.",
                current,
                decided,
                "from the next round" if overlap else "from this round",
                int(report["round"]),
                float(report.get("trained_seconds") or 0.0),
                float(seconds),
                100.0 * self._rt.config.network_share,
            )

    def _inner_steps_road(self, exchange):
        """``(store, scope)`` H is decided on: this run's, or shard 0's (GPU-213).

        The processes of an HSDP node each run in a job of their own, and the
        processes of a node have to close their rounds at the same step. Decided
        on each job's own keys, shard 1 could take another H than shard 0 and
        the node would hold shards of different rounds. So every shard decides
        on shard 0's job, under its key for the round: the first proposal of
        any process of any node is the H of all of them, with no collective
        between the processes of a node, which with `outer_overlap` land a
        round at different steps.
        """
        shard = self._rt._node_shard()
        if shard is None or shard[0] == 0:
            return exchange.store, exchange.scope_base or exchange.scope
        # shortcut: after a failover, shard 0's job on the new server may hold
        # no incarnation, and then this shard keeps its H with a warning
        # (`_decide_inner_steps`); failover under HSDP is untested.
        address = self._rt._rendezvous_at
        if self._rt._shard_zero_road is None or self._rt._shard_zero_road[0] != address:
            from ravex._dist import rendezvous as _rendezvous
            from ravex._dist.replication import RingLink

            patience = float(self._rt.config.outer_deadline)
            store = _rendezvous.connect(address, self._rt.config.outer_job + ".shard0", timeout=patience)
            # Read, never written: rank 0 of shard 0's job makes it, and a
            # process of another shard that wrote it would start a new life of
            # that job under its peers.
            deadline = _rt_mod.time.monotonic() + patience
            while not store.check([RingLink.INCARNATION_KEY]):
                if _rt_mod.time.monotonic() >= deadline:
                    raise RuntimeError("shard 0's job has no incarnation on the rendezvous yet")
                _rt_mod.time.sleep(0.05)
            self._rt._shard_zero_road = (address, store, store.get(RingLink.INCARNATION_KEY))
        return self._rt._shard_zero_road[1], self._rt._shard_zero_road[2]

    def _write_model_series(self, report: Dict[str, Any], seconds: float) -> None:
        """Log the round as a point on the model's series (GPU-135).

        **One node writes it: the lowest-numbered member of the round.** Every
        node holds the same report - the same decided set, the same reports
        in it - so every node computes the same answer to "is it me", and
        nobody has to be told. The lowest member rather than the node that
        decided, because it stays the same from round to round: the series is
        one segment for as long as that node is in the run, and when it
        leaves, the next one opens a segment starting where the model is,
        which is exactly where the previous one stopped.

        The step is the model's (:attr:`OuterLoop.model_steps`), every step
        taken by every node in every round applied, so the chart of a run on
        four nodes and one on a single node are on the same axis.
        """
        if self._rt._metrics is None or self._rt._exchange is None or not report.get("nodes"):
            return
        members = report.get("members") or []
        if not members or int(self._rt._exchange.rank) != min(members):
            return
        try:
            from ravex._metrics import MODEL_RANK, MetricsWriter, Scalar

            round_steps = sum(max(int(s), 0) for s in report.get("steps") or [])
            model_steps = int(report.get("model_steps", getattr(self._rt._outer, "model_steps", 0)))
            if self._rt._model_writer is None:
                self._rt._model_writer = MetricsWriter(
                    self._rt.config.storage.path,
                    MODEL_RANK,
                    model_steps - round_steps,
                    self._rt._metrics.chunk_every,
                    self._rt._metrics_uploader,
                )
            values: Dict[str, Any] = {
                "train/outer/round": report.get("round", 0),
                "train/outer/nodes": report.get("nodes", 0),
                "train/outer/steps": round_steps,
                "train/outer/seconds": seconds,
                # What the training waited for the round: all of it when
                # blocking, only what the network outlasted the next round's
                # training by with `outer_overlap` (GPU-230).
                "train/outer/stalled_seconds": report.get("stalled_seconds", seconds),
            }
            if report.get("inner_steps"):
                # The H decided after this round (GPU-231): what the link
                # led `outer_auto_steps` to, beside the steps it measured.
                values["train/outer/inner_steps"] = report["inner_steps"]
            values.update(report.get("model_metrics") or {})
            prepared: Dict[str, Any] = {name: Scalar(float(value)) for name, value in values.items()}
            # This node's own histograms of the round: not averaged, see
            # `RoundMeans` (GPU-274).
            prepared.update(self._rt._round_histograms)
            self._rt._model_writer.put(model_steps, _rt_mod.time.time(), prepared)
        except Exception as exc:
            # The round is applied; a chart missing a point is the whole cost.
            _rt_mod.logger.warning("Could not log outer round %s: %s", report.get("round"), exc)

