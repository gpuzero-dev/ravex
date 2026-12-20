"""The Ravex runtime.

One instance per process. It owns the registry, the checkpoint backend and the
resume logic, and it is what the PyTorch patches call into.

Two invariants shape everything here:

*Never break the training run.* Every entry point is wrapped; on an unexpected
error the user's code carries on as if Ravex were not installed
(``fallback_on_error``). A failed checkpoint costs that checkpoint and is tried
again at the next one — it does not turn the runtime off, because the runtime
is per process and one rank switching itself off is how the other seven end up
waiting in a collective it will never enter.

*Never write to stdout.* Training output belongs to the user. Logs go to the
configured file, or to stderr at WARNING and above when no file is set —
silently swallowing a checkpoint failure would be worse than three lines of
stderr.
"""

from __future__ import annotations

import collections
import json
import logging
import os
import signal
import sys
import shutil
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from ravex._backends import get_backend
from ravex._config import RavexConfig
from ravex._dist.collectives import (
    all_ranks_agree,
    get_rank,
    get_world_size,
    is_main_process,
)
from ravex._patches import install_all_patches
from ravex._registry import ObjectRegistry
from ravex._resume import NothingToResume, ResumeManager, ResumeRefused, ResumeStepMissing

logger = logging.getLogger("ravex")

#: On an epoch's store after a failover (GPU-229): how many nodes start it,
#: proposed by each from the last round it closed and decided by the first.
_FAILOVER_BASE_KEY = "ravex/gpu229/base"

#: On an epoch's store: the round each node that starts it had reached.
_FAILOVER_ROUND_KEY = "ravex/gpu229/round/%d"

_LOG_FORMAT = "%(asctime)s [ravex] %(levelname)s %(message)s"


def _duration(seconds: float) -> str:
    """A time a reader can take in: milliseconds under a second. "0.0s of
    handoff per 0.0s step" was a warning about two numbers it did not show
    (GPU-308)."""
    if seconds < 1:
        return "%d ms" % round(seconds * 1000)
    return "%.1f s" % seconds


#: How many further optimizer steps a due round may survive before the
#: runtime says out loud that nobody is closing it. The dataloader path
#: cannot reach this: the boundary is the top of the next iteration, which
#: comes before the next `optimizer.step()` even under gradient
#: accumulation. The slack is for a loop that steps the same optimizer
#: more than once per iteration, which is unusual but not wrong.
_ROUND_BOUNDARY_GRACE_STEPS = 2


def _staging_root(store: str) -> Optional[str]:
    """Where a fork's parent comes down from a bucket: beside this run's
    store, on the disk the stores are on, when that folder can be written;
    otherwise the process's temporary folder (``None`` to ``mkdtemp``).

    A node can run the training as a user that owns its store and not the
    folder the stores are in: the copy beside the store failed there with
    EACCES, and the fork with it (GPU-577).
    """
    root = os.path.dirname(os.path.abspath(store))
    return root if root and os.access(root, os.W_OK | os.X_OK) else None


def _bucket_uri(source: str) -> Optional[Tuple[str, str]]:
    """``(bucket, prefix)`` when ``source`` names a store in a bucket.

    The form is the one a run reports as its ``store_uri`` - ``s3://bucket``
    or ``s3://bucket/prefix`` - so a platform can hand a fork the parent's
    address exactly as the parent gave it. ``s3`` whatever the provider: R2
    and the rest speak the same protocol, and the endpoint is a setting.
    """
    if not source.startswith("s3://"):
        return None
    bucket, _, prefix = source[len("s3://") :].partition("/")
    if not bucket:
        raise ValueError("fork_from=%r names no bucket" % source)
    return bucket, prefix.strip("/")


def _drain_accelerator() -> None:
    """Wait for this rank's queued device work, and let the caller bill it.

    The training loop is asynchronous: Python runs ahead of the device, so when
    a checkpoint is taken there is still work in flight, and none of the state
    can be read until it lands. Something has to wait for it. The question is
    only what the waiting gets called.

    Measured on 8x RTX 5060 Ti with a 1.5B model, FSDP2 per-rank: this drain is
    2.98 s at the first checkpoint of a run and ~7.1 s at every one after, while
    the collection it precedes — `get_state_dict` plus the device-to-host copy —
    is 1.55 s and does not move. Folded together, as they were, `collect` read
    5 s and then 10 s, and the doubling looked like a defect in the collection.
    It was the loop's lead over the device growing from one queued step to two.

    Timing it separately costs nothing and stops the phase breakdown from
    charging training compute to the checkpoint. The wall time is unchanged:
    this synchronize is the one `collect_state` would have done implicitly a
    moment later.

    Silent when there is no accelerator, and deliberately not `torch.cuda`
    specific — a CPU run has nothing to drain and must not import cuda to find
    that out.
    """
    torch = sys.modules.get("torch")
    if torch is None:  # pragma: no cover - checkpointing implies torch
        return
    try:
        accelerator = getattr(torch, "accelerator", None)
        if accelerator is not None and accelerator.is_available():
            accelerator.synchronize()
        elif torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("Could not drain the accelerator queue: %s", exc)


def _seconds(value: float) -> str:
    """A duration for a log line: 0.00687, 4.2, 130, 3600 — never 0.0 or 3.6e+03."""
    return "%.3g" % value if value < 1000 else "%.0f" % value


class NoPeers(RuntimeError):
    """The outer loop was asked for where there is nobody to run it with: no
    rendezvous, or a world of one. The one failure of its start after which
    a node trains alone, since alone is all it ever was (GPU-459)."""


class Preempted(BaseException):
    """SIGTERM arrived, and the training stops at the first safe point (GPU-294).

    Raised from inside the training loop, at the top of the iteration after
    the signal, on every run the coordinated emergency path does not cover:
    one process, a replicated (DDP) job, a sharded model on one machine.
    ``ravex.train_loop`` catches it, lets its teardown write the final
    checkpoint and flush, records the run as interrupted, and then lets
    SIGTERM do what it came to do. A ``BaseException``, like
    ``KeyboardInterrupt``, so a script's own ``except Exception`` around its
    step does not swallow it and train on until SIGKILL.
    """


class RavexRuntime:
    """Singleton runtime. Build it through :func:`get_runtime`."""

    #: Defaults at class level as well as in `__init__`, because the tests —
    #: and any future caller — build a runtime with `__new__` to exercise one
    #: method without standing up the whole thing. False is the safe reading:
    #: a job that has not established a transport has not got one.
    _byte_transport_ok = False
    _byte_group = None
    #: None means the socket ring has not been tried yet, False that it was
    #: and could not be had. Both roads move the same bytes, so a runtime
    #: built with `__new__` starting on the collective one is the right
    #: reading rather than a degraded one.
    _ring_link = None
    #: Set only from `_install_signal_handler`'s closure - the one thing that
    #: code is allowed to do. See `on_step` for why.
    _emergency_requested = False
    #: The SIGTERM handler this runtime installed, kept so `shutdown` removes
    #: exactly that one and nothing the script installed since (GPU-294).
    _sigterm_handler = None
    #: Whether this rank participates in the SIGTERM detection channel at
    #: all: sharded, multi-machine, and turned on. Decided once from facts
    #: identical on every rank (config plus launcher environment), the same
    #: way `_storage_split` is - so it needs no agreement collective of its
    #: own to be safe to branch on.
    _emergency_active: Optional[bool] = None
    _emergency_group = None
    #: The rendezvous store the alarm is announced on, once asked for. `False`
    #: is "asked and could not be had", the same distinction `_ring_link`
    #: makes above; `None` at class level so a `__new__`-built runtime asks.
    _emergency_store = None
    #: The step every rank has agreed to save at, once one has been announced.
    _emergency_round: Optional[int] = None
    #: Set once the announced round is behind this rank, whether it attended
    #: it or read the alarm too late to. Both mean the same thing to
    #: `_emergency_round_has_come`: there is nothing further to do on this
    #: road, and a second attempt would be a rendezvous nobody announced.
    _emergency_settled = False
    #: What the last checkpoint cost, in seconds, skew included: the estimate
    #: a preempted rank weighs against `preemption_notice` (GPU-132).
    _last_checkpoint_cost: Optional[float] = None
    #: Whether this rank, preempted, decided the coordinated save would not
    #: fit in the notice. Decided once, on the first cadence that sees the
    #: flag.
    _emergency_declined: Optional[bool] = None

    def __init__(self, config: Optional[RavexConfig] = None):
        self.config = config or RavexConfig.load()
        self.registry = ObjectRegistry()

        self._enabled = self.config.enabled
        self._patches = None
        self._backend = None
        #: Rank 0's steps between two saves in a window, as it said at the
        #: last checkpoint, and the last step this rank saved by it (GPU-520).
        #: See `_follow_rank_zero`.
        self._rank_zero_every: Optional[int] = None
        #: Shard 0's job as `_inner_steps_road` reached it: the address, the
        #: store and its incarnation (GPU-213).
        self._shard_zero_road: Optional[Tuple[str, Any, bytes]] = None
        self._followed_save: Optional[int] = None
        #: Where the outer loop's state is saved, once a round (GPU-212). See
        #: `_outer_store_backend`.
        self._outer_store = None
        #: Why this node could not read the outer state its checkpoint goes
        #: with, when it could not: it then takes the seed round's (GPU-618).
        self._outer_unread: Optional[BaseException] = None
        self._resume_manager: Optional[ResumeManager] = None
        self._storage_announced = False
        #: Set by the probe: storage is local *and* each machine has its own.
        self._storage_split = False
        #: Whether this job can move bytes between ranks at all, and the group
        #: to do it on. Settled once at activation; see `byte_transport_group`.
        self._byte_transport_ok = False
        self._byte_group = None
        #: The socket ring, built on the first replication round that wants it
        #: and kept for the process. `False` means it was tried and could not
        #: be had, which is not the same as "not tried yet" and must not be
        #: retried every round — see `_replication_link`.
        self._ring_link: Any = None
        self._leader_optimizer_id: Optional[int] = None
        self._checkpoint_due = False
        self._resume_attempted = False
        self._restoring = False
        #: The thread that opened the runtime, the training's: the only one a
        #: resume runs on. Another that asks `ravex.step()` (a probe, a
        #: progress bar) reads the count and leaves the restore to the loop,
        #: which would otherwise train from 0 beside it (GPU-577).
        self._training_thread = threading.current_thread()
        self._last_saved_step: Optional[int] = None
        # For the cadence warning: when the previous handoff finished,
        # and whether the observation has already been made.
        self._last_checkpoint_end: Optional[float] = None
        self._cadence_warned = False
        # The step of this process's first handoff, which its warm-up is
        # counted from, and the last handoffs' (cost, interval) after it.
        self._cadence_first_step: Optional[int] = None
        self._cadence_samples: collections.deque = collections.deque(maxlen=self._CADENCE_WINDOW)
        self._emergency_requested = False
        self._emergency_active: Optional[bool] = None
        self._emergency_group = None
        self._emergency_store: Any = None
        self._emergency_round: Optional[int] = None
        self._emergency_settled = False
        self._last_checkpoint_cost: Optional[float] = None
        self._emergency_declined: Optional[bool] = None
        #: The outer loop and its transport (GPU-113), built on the first step
        #: that wants them. `False` means it was tried and could not be had —
        #: not the same as "not tried yet", and not retried every step, the
        #: same distinction `_ring_link` makes.
        self._outer: Any = None
        #: Why the outer loop could not start, when that ends the job
        #: (GPU-501): the exit then saves no checkpoint of its own.
        self._outer_refused: Optional[str] = None
        self._exchange: Any = None
        #: The three exchanges of a round over regions (GPU-143), by role:
        #: ``region``, ``delegates``, ``results``. None for a flat round, which
        #: uses ``_exchange`` alone; with regions ``_exchange`` stays open for
        #: the joins it serves.
        self._region_exchanges: Optional[Dict[str, Any]] = None
        #: The last round over regions' report: who fetches from which
        #: exchange, for the linger when they close.
        self._last_region_report: Optional[Dict[str, Any]] = None
        self._outer_peers: List[int] = []
        #: Who is in the run, evaluated per round. None until the outer loop is
        #: built, because it needs the rendezvous store the exchange takes its
        #: addresses from.
        self._membership: Any = None
        #: Kept so the round boundary does not go looking for the store again
        #: on a path that runs once per round.
        self.store_for_joins: Any = None
        #: Which epoch of the rendezvous this node is on, and where it is
        #: (GPU-229): 0 and the first address until the run loses its server.
        self._epoch = 0
        self._rendezvous_at: Optional[str] = None
        #: The server this node started when it was elected, if it was.
        self._hosting: Any = None
        #: The round launched and not landed yet, with `outer_overlap`
        #: (GPU-230): a `_RoundThread`. None when no round is in flight, which
        #: is always the case without it.
        self._flight: Any = None
        self._round_due = False
        #: The step the round came due at, for the warning below. Only
        #: meaningful while `_round_due` is up.
        self._round_due_at: Optional[int] = None
        self._round_boundary_warned = False
        #: Whether anything is handing us the top of the iteration — the
        #: dataloader wrapper, or `ravex.batch_boundary()` called by hand.
        self._boundary_delivered = False
        #: Up from the start and after every counted step, down at the batch
        #: boundary: the first forward of a watched model while it is up is
        #: the top of an iteration (GPU-276).
        self._iteration_armed = True
        #: The forward pre-hooks of `watch_iterations`, by model, so that each
        #: model gets one and all of them come off when the run ends.
        self._iteration_hooks: Dict[int, Any] = {}
        self._shutdown_done = False
        self._lock = threading.RLock()
        self._framework = "unknown"
        #: The adapter for that framework, from activation onward. None before
        #: it, and on a run whose activation failed.
        self._adapter: Any = None
        #: The adapter's answer to `should_intercept_step`, asked once at
        #: activation. See `on_step` for what a False costs.
        self._count_steps = True
        #: The audit trail, built at the first save when `audit_log` is on.
        self._audit: Any = None
        #: Where `ravex.log_metrics` goes (GPU-147). None with `metrics: false`.
        self._metrics: Any = None
        #: This run's `run.json`, once the store has one (GPU-148). Only rank 0
        #: writes it: one store, one document, and eight ranks racing to create
        #: it would mean eight ids for one run.
        self._run_record: Any = None
        # Whether the store's ``run.json`` was there before this execution:
        # a resume's, brought back from the bucket, rather than one this
        # execution made with an id of its own (GPU-238).
        self._run_record_inherited = False
        #: The sentence for whoever looks at the run when this execution
        #: resumed from an older checkpoint than the newest, because the newest
        #: would not read (GPU-241). Written into every ``status.json`` of this
        #: execution, so the platform shows it while the run is the one that
        #: came back that way, and not after the next clean resume.
        self._resume_notice: Optional[str] = None
        #: ``{run, step}`` of the run this one forked from, once the fork has
        #: happened; written into ``run.json`` (GPU-149).
        self._fork_parent: Optional[Dict[str, Any]] = None
        #: Whether this execution has said where it stands, on stderr: that it
        #: came back at a step, or where its first checkpoint went (GPU-308).
        #: One line per execution, never one per checkpoint.
        self._announced = False
        #: Sends the run to the platform's backend (GPU-156). None without
        #: `metrics_endpoint`.
        self._shipper: Any = None
        #: Stops the thread that keeps the backend's checkpoint list current
        #: (`_keep_listing`, GPU-504); None while there is no shipper.
        self._listing_stop: Optional[threading.Event] = None
        self._listing_thread: Optional[threading.Thread] = None
        #: Wakes `_keep_listing` for a list now rather than at its next turn:
        #: set at each checkpoint, whose own thread must not list (GPU-517).
        self._listing_now = threading.Event()
        #: How the run ended, for `status.json`: set by the train_loop wrapper
        #: when the function raised, so a crash does not read as "finished".
        self.exit_state = "finished"
        #: For the automatic step metrics: the step and the clock at the last
        #: record, so the time per step is an average over the interval rather
        #: than the one step that happened to land on the cadence.
        self._metrics_mark: Optional[Tuple[int, float, int, int]] = None
        #: Tokens the watched models were called with in training, counted at
        #: their forward from the token ids' shape (GPU-436), and the last
        #: sequence length and autocast dtype seen there, for the MFU.
        self._tokens = 0
        #: The sequences of those forwards: the ids' first dimension (GPU-522).
        self._samples = 0
        #: Seconds the loop spent on no step, by cause, since the process
        #: started: waiting for a batch, blocked on a save, waiting for an
        #: outer round. The step metrics report each per step, and goodput
        #: takes all three out of the wall-clock (GPU-522).
        self._spent: Dict[str, float] = {"data_wait": 0.0, "checkpoint": 0.0, "comm": 0.0}
        self._spent_mark: Dict[str, float] = dict(self._spent)
        #: Seconds a step takes, saves left out, as a moving average of this
        #: process's own steps: what ``status.json`` multiplies by the steps
        #: left to say how long the run has to go (GPU-549). None until a
        #: step has been measured, so a resumed process says nothing it has
        #: not seen itself.
        self._step_seconds: Optional[float] = None
        #: The run's goodput accounting, carried in the checkpoint (GPU-522),
        #: and when this process started: its start and its resume are
        #: wall-clock that trains nothing.
        from ravex._goodput import Goodput

        self._goodput = Goodput()
        #: When `goodput.json` was last written. At most once a second: it
        #: only bounds the tail a crash throws away, and on NTFS a write
        #: costs ~0.5 ms, which every `metrics_every` steps was a quarter of
        #: a small model's step (GPU-568).
        self._goodput_written = float("-inf")
        #: The check against the benchmarks' n-grams (GPU-437): None until
        #: the first training forward reads the index, False with none.
        self._contamination: Any = None
        self._contamination_step = -1
        self._born = time.perf_counter()
        self._sequence: Optional[int] = None
        self._autocast_dtype: Any = None
        #: The MFU's per-token cost and the GPU's peak, worked out at the
        #: first throughput point; False when this run has none to report.
        self._flops: Any = None
        #: Per model: the parameters charted per layer (GPU-436), worked out
        #: once, and the hooks on the blocks whose outputs are charted.
        self._layer_params: Dict[int, List[Tuple[str, Any]]] = {}
        self._activation_hooks: List[Any] = []
        #: Up while the forward of a histogram step runs: the watched blocks
        #: chart their outputs into `_activations`, once each.
        self._activations_due = False
        self._activations: Dict[str, Any] = {}
        #: Samples of the charted parameters taken before a histogram step's
        #: `optimizer.step()`, for the update-to-weight ratios (GPU-436).
        self._update_samples: List[Tuple[str, Any, Any]] = []
        #: Whether this process takes the gradient norm and the parameter
        #: histograms: settled at the first step they are due, once the
        #: process group is up and the models are known (GPU-274).
        self._training_metrics_apply: Optional[bool] = None
        #: The norms `clip_grad_norm_` returned since the last step: the
        #: gradients before clipping, already computed (GPU-274).
        self._noted_grad_norms: List[Any] = []
        #: In a multi-node run, where the script's metrics wait for the end of
        #: the round (GPU-135): they are the model's, one value per name over
        #: every node, and not this node's. None otherwise.
        self._round_means: Any = None
        #: The histograms this node logged in the round being closed, which the
        #: round's writer adds to the model's series (GPU-274).
        self._round_histograms: Dict[str, Any] = {}
        #: The model's series, when this node is the one writing it. Opened at
        #: the first round it writes; see `_write_model_series`.
        self._model_writer: Any = None
        #: What sends a file beside the checkpoints on - the bucket, the
        #: backend - kept for the model writer, which opens later.
        self._metrics_uploader: Any = None

        self._setup_logging()

        for problem in self.config.problems:
            logger.warning("Configuration: %s", problem)

    # ─── lifecycle ──────────────────────────────────────────────────

    def _setup_logging(self) -> None:
        logger.handlers.clear()
        logger.propagate = False  # the user's root logger stays untouched

        level = getattr(logging, self.config.log_level, logging.INFO)
        if self.config.log_file:
            try:
                handler: logging.Handler = logging.FileHandler(
                    self.config.log_file, encoding="utf-8"
                )
                handler.setLevel(level)
            except OSError:
                handler = logging.StreamHandler(sys.stderr)
                handler.setLevel(logging.WARNING)
        else:
            # No log file: stay out of the way, but do not hide failures.
            handler = logging.StreamHandler(sys.stderr)
            handler.setLevel(max(level, logging.WARNING))

        handler.setFormatter(logging.Formatter(_LOG_FORMAT))
        logger.addHandler(handler)
        logger.setLevel(level)

    def activate(self) -> None:
        """Install the PyTorch patches and get ready to checkpoint."""
        if not self._enabled:
            logger.debug("Ravex is disabled by configuration")
            return

        if self.config.backend == "moonclip":
            # Before the try below, which turns any failure into a run that
            # trains without Ravex: a Moonclip older than the floor stops the
            # run before its first step instead (GPU-400). The backend is
            # built only at the first checkpoint, and a refusal there would be
            # logged and the training would go on with nothing saved.
            from ravex._backends import check_moonclip_version

            check_moonclip_version()

        # Before the first save allocates anything large, so memory a save
        # frees goes back to the system (GPU-443, ravex._memory). Only with
        # CUDA: training on the CPU, every activation over the threshold
        # became an mmap and a munmap per step, and 8 DDP ranks ran at 31
        # steps/s instead of 52. On a GPU activations are CUDA's, not malloc's.
        # shortcut: a CPU run on a CUDA machine still pays it; check the
        # model's device at the first save if that case ever matters.
        from ravex._memory import hold_the_threshold

        try:
            import torch

            cuda = torch.cuda.is_available()
        except Exception:
            cuda = False
        if cuda:
            hold_the_threshold()

        try:
            from ravex._frameworks import detect_framework, get_adapter

            self._framework = detect_framework()
            self._adapter = get_adapter(self._framework)
            self._resolve_step_interception()
            self._patches = install_all_patches(self.registry, self)
            self._install_signal_handler()
            if self.config.metrics:
                from ravex._metrics import MetricsSession

                self._metrics = MetricsSession(
                    self.config.storage.path,
                    self.config.system_metrics_every,
                    self.config.metrics_chunk_every,
                    node=bool(self.config.outer_loop),
                )
                if self.config.outer_loop:
                    from ravex._metrics import RoundMeans

                    self._round_means = RoundMeans()

            logger.info(
                "Ravex active - %s framework=%s rank=%d/%d",
                self.config.describe(),
                self._framework,
                get_rank(),
                get_world_size(),
            )
        except Exception as exc:
            logger.error("Activation failed: %s", exc, exc_info=True)
            self._disable("activation failed")

    def _resolve_step_interception(self) -> None:
        """Ask the adapter, once, whether ``optimizer.step()`` is the loop's step.

        Once rather than per step. The answer is a property of the framework,
        the framework is settled here and cannot change under a running loop,
        and `on_step` is the hottest path Ravex has: a bool test belongs in it,
        a dispatch through an adapter does not.

        Asking *here* is worth something the autoloader could not have had.
        Detection reads ``sys.modules``, and the decorator runs when the
        training function is called — with transformers, or Lightning, or
        DeepSpeed already imported by the script above it. The autoloader asked
        at interpreter startup, before the script had imported anything, and
        the honest answer at that point was always "vanilla".
        """
        try:
            self._count_steps = bool(self._adapter.should_intercept_step())
        except Exception as exc:
            logger.warning(
                "Adapter %s could not say whether to count optimizer steps "
                "(%s: %s) - counting them, which is what every framework "
                "Ravex ships an adapter for asks for",
                self._framework,
                type(exc).__name__,
                exc,
            )
            self._count_steps = True
            return

        if not self._count_steps:
            logger.warning(
                "Adapter %s has taken over step counting: Ravex will not count "
                "optimizer.step(), and nothing is checkpointed until something "
                "else advances the step count",
                self._framework,
            )

    def _announce_storage_topology(self) -> None:
        """Say which of the three situations this multi-machine job is in.

        A shared filesystem and a local disk are indistinguishable from the
        configuration — both are ``storage.type: local`` pointing at a
        directory that exists — so this asks the filesystem instead of
        guessing. Guessing wrong costs either a false alarm on a cluster that
        is perfectly safe, or silence on a job whose checkpoint is being split
        across disks that cannot see each other.

        Said before the first checkpoint, which is the only moment it can
        prevent anything: after that the shards have been written to the wrong
        places and the warning has nothing left to do. Not at activation
        though — Ravex activates on import, before the training script calls
        ``init_process_group``, and the probe is a collective.

        Every rank probes; one rank per machine speaks. Gating the probe on the
        local rank would leave the others waiting inside a collective the
        speaker alone entered.
        """
        from ravex._dist.collectives import (
            byte_transport_group,
            is_local_main_process,
            local_world_size,
            spans_several_machines,
            storage_is_shared,
        )

        if self._storage_announced:
            return
        self._storage_announced = True

        # Both conditions come from config and launcher environment, identical
        # on every rank, so the ranks take this branch together or not at all.
        if self.config.storage.is_remote or not spans_several_machines():
            return

        shared = storage_is_shared(self.config.storage.path)
        # Kept: it is the difference between needing replication and not, and
        # asking again per checkpoint would be a collective per checkpoint.
        self._storage_split = not shared

        # Before the announcement, because what it is allowed to promise
        # depends on the answer — and collective, so it happens on every rank
        # rather than only on the one that logs. Reached by all of them: the
        # branches above are taken together or not at all.
        if self._storage_split:
            self._byte_transport_ok, self._byte_group = byte_transport_group()

        if not is_local_main_process():
            return

        machines = -(-get_world_size() // max(local_world_size(), 1))
        if shared:
            logger.info(
                "Checkpoint storage (%s) is shared across all %d machines - "
                "per-rank checkpoints resume no matter which machine gets "
                "which ranks.",
                self.config.storage.path,
                machines,
            )
            return

        from ravex._dist.replication import replication_ring

        ring = replication_ring(get_rank(), get_world_size(), local_world_size())
        replicating = (
            self.config.replicate_every > 0
            and ring is not None
            and self._byte_transport_ok
        )

        if replicating:
            logger.info(
                "This job spans %d machines and each writes checkpoints to its "
                "own local storage (%s) - verified, not assumed. Each rank's "
                "store is copied to a peer on another machine every %d "
                "checkpoints, so losing one machine costs at most that much "
                "progress. Keeping the checkpoints after the run ends is "
                "yours: copy them off before the machines go away, or point "
                "storage at S3.",
                machines,
                self.config.storage.path,
                self.config.replicate_every,
            )
            return

        # Off, and the two reasons are not the same. Saying which one matters:
        # a layout that cannot be replicated looks exactly like one nobody
        # asked to replicate, and only one of them is the user's doing.
        if ring is None and self.config.replicate_every > 0:
            reason = (
                "copies between machines are switched on but cannot be placed "
                "here: the ranks are not spread evenly over the machines, so "
                "no peer can be shown to be on a different one"
            )
        elif not self._byte_transport_ok and self.config.replicate_every > 0:
            reason = (
                "copies between machines are switched on but there is no way "
                "to move bytes between the ranks: this job's backend does not "
                "carry host tensors and no gloo group could be opened"
            )
        else:
            reason = "copies between machines are off (replicate_every=0)"

        logger.warning(
            "This job spans %d machines and each writes checkpoints to its own "
            "local storage (%s) - verified, not assumed. Every machine holds "
            "only its own ranks' shards, and %s, so the checkpoint resumes "
            "only if every machine is given the same ranks again - which no "
            "launcher promises - and not at all if one machine is lost. Set "
            "replicate_every, or point storage at a filesystem every node "
            "shares.",
            machines,
            self.config.storage.path,
            reason,
        )

    def _ensure_backend(self) -> bool:
        """Build the checkpoint backend on first real use.

        Not at activation time. A `torchrun` launcher, a dataloader worker, or
        any other helper process that happens to import torch inside a project
        with a ravex.yaml would otherwise each construct a checkpoint manager —
        creating directories and, with S3 or R2 configured, opening connections
        on behalf of a process that will never train a single step.
        """
        if self._backend is not None:
            return True
        if not self._enabled:
            return False
        self._resolve_declared_save_dtype()
        try:
            self._backend = get_backend(self.config, per_rank=self._per_rank_active())
            self._resume_manager = ResumeManager(
                self._backend, self.registry, self.config
            )
        except Exception as exc:
            # Reported, not disabled. This runs inside `checkpoint`, between
            # the collective collect and the verdict every rank agrees on, and
            # turning *this* process off there is the asymmetry that strands
            # the others. The caller folds the False into that verdict.
            logger.error("Could not open the checkpoint backend: %s", exc)
            return False
        return True

    def _resolve_declared_save_dtype(self) -> None:
        """Turn the ``@ravex.save_dtype`` annotations into globs, for the backend.

        Here because this is the first point where both halves are known: the
        models are registered — the backend is built on first real use, which
        comes after them — and Moonclip takes its rules once, when the manager
        is constructed. A model registered after that point is checkpointed
        without its annotations; see ``ravex/_precision.py``.

        A failure costs the annotations and not the checkpoint.
        """
        from ravex._precision import declared_rules

        try:
            rules = declared_rules(
                self.registry, self.config.naming_save_dtype_globs()
            )
        except Exception as exc:
            logger.warning(
                "Could not read the @ravex.save_dtype annotations (%s: %s); "
                "checkpointing without them",
                type(exc).__name__,
                exc,
            )
            rules = {}
        self.config.declared_save_dtype = rules or None

    def _per_rank_active(self) -> bool:
        """Whether this run really is checkpointing per rank.

        Asking the config is not enough: ``per_rank`` downgrades to a gather
        for a model whose shards are not DTensors, and then rank 0 is again the
        only writer. Store layout and write path have to agree — a rank writing
        into ``rank_3/`` that never writes leaves a store the resume will find
        empty — so both ask the registry the same structural question.

        **World size one is not automatically "not per rank".** It used to be,
        and that cost an elastic job everything it had done: a cluster that
        shrinks to a single node comes back, finds ``per_rank`` switched off by
        the world size alone, looks in ``checkpoints/`` instead of in
        ``checkpoints/rank_<n>/``, and reports *No checkpoint found - starting
        from scratch* while the shards sit right there beside it. The reshard
        planner has always handled ``N -> 1`` — ``tests/unit/test_dist_reshard.py`` calls
        it "the shrink taken to its limit" — but the resume path never asked it
        to, because this method answered before the question was reached.
        Reproduced end to end in ``integration/elastic/probe.sh``: at
        ``AGENTS=3`` the survivors resume, at ``AGENTS=2`` they silently do not.

        So a lone rank still takes the per-rank path when per-rank stores are
        already on disk — meaning this run is continuing a wider one. That
        keeps reading and writing on the same layout, which matters as much as
        the read itself: resuming from ``rank_<n>/`` and then writing to
        ``checkpoints/`` would leave the next resume choosing between two
        histories, and it would choose the stale one.

        A lone rank with no such stores is an ordinary single-rank run and
        writes an ordinary store, exactly as before. Remote storage answers
        False for the same reason :func:`~ravex._backends.visible_rank_stores`
        returns nothing there — every node sees the same bucket, so the
        question carries no information — and resharding refuses remote storage
        one layer down in any case.
        """
        if self.config.sharded_checkpoints != "per_rank":
            return False
        if self.registry.sharded_layout("per_rank") != "per_rank":
            return False
        if get_world_size() > 1:
            return True

        from ravex._backends import visible_rank_stores

        return bool(visible_rank_stores(self.config))

    def _disable(self, reason: str) -> None:
        if not self._enabled:
            return
        self._enabled = False
        logger.error("Ravex disabled (%s) - training continues unaffected", reason)
        # "Unaffected" includes being stoppable: `shutdown` returns at once
        # on a disabled runtime, so the handler it would have removed stayed,
        # and SIGTERM set a flag nobody read until the SIGKILL (GPU-469).
        try:
            self._remove_signal_handler()
        except Exception:  # pragma: no cover - defensive
            pass

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def backend(self):
        return self._backend

    @property
    def step(self) -> int:
        return self.registry.step_count

    # ─── hooks called from the patches ──────────────────────────────

    def on_step(self, optimizer: Any) -> None:
        """Called after every ``optimizer.step()``.

        The counter advances in optimizer steps, not micro-batches, so gradient
        accumulation needs no special handling: ``step()`` fires once per
        accumulation cycle by construction.

        With several optimizers (a GAN's generator and discriminator, say) only
        the first one registered drives the counter, so one training iteration
        stays one step.
        """
        if not self._enabled:
            return

        # Loading sharded optimizer state calls optimizer.step() with zero
        # gradients, to allocate the state tensors before filling them in
        # (torch.distributed.checkpoint.state_dict._init_optim_state). That
        # step changes nothing and must not be counted: left unguarded, every
        # FSDP resume silently burns one step of the budget and misnumbers
        # every checkpoint after it, compounding on each restart.
        if self._restoring:
            return

        if self._leader_optimizer_id is None:
            self._leader_optimizer_id = id(optimizer)
        elif id(optimizer) != self._leader_optimizer_id:
            return

        # Last chance to resume: reached only when the run has no DataLoader,
        # since DataLoader.__iter__ fires earlier.
        if not self._resume_attempted:
            self._try_resume()

        # The adapter's veto, settled once at activation. After the resume
        # above rather than before it: a framework that counts its own steps
        # still has to be resumed, and for a loop with no DataLoader this is
        # the last point where that can happen.
        if not self._count_steps:
            return

        self.registry.step_count += 1
        # The next forward of a watched model is the top of the next
        # iteration; see `watch_iterations` (GPU-276).
        self._iteration_armed = True
        if self.config.track_rng and not self.registry.dataloaders:
            # The checkpoint of this step is taken at that forward, after the
            # next batch is drawn: it takes the RNG from here (GPU-367). A
            # stop is taken there too - the exception is raised after the
            # draw - so this capture is the only record of the step's own
            # state either way.
            self.registry.keep_rng_at_step()
        if self._metrics is not None:
            self._log_step_metrics(optimizer)
            self._log_training_metrics(optimizer)

        if self.config.outer_loop:
            outer = self._outer_loop()
            if outer is not None:
                self._warn_if_no_round_boundary(outer)
                outer.record_step()
                if outer.round_is_over():
                    # Flagged, not closed. Same discipline as `_checkpoint_due`
                    # right below and for a stronger version of the same
                    # reason: this is the middle of `optimizer.step()`, before
                    # the LR scheduler has run, and closing a round here would
                    # write the outer parameters into the model underneath an
                    # optimizer that is still mid-step — after having spent
                    # however many minutes of network inside it.
                    if not self._round_due:
                        # The transition, not the state: `round_is_over()`
                        # stays true from the step it first answers yes until
                        # a round actually closes, so re-stamping it here
                        # would reset the clock every step and the warning
                        # below would never come due.
                        self._round_due_at = self.registry.step_count
                    self._round_due = True

        if self._emergency_coordination_active():
            if self.registry.step_count % self.config.emergency_check_every == 0:
                self._check_emergency_signal()

        if self._save_due(self.registry.step_count):
            # Not here: this is the middle of the iteration, before the LR
            # scheduler has stepped. Flag it and collect at the top of the next
            # one — see _BatchBoundaryIterator.
            self._checkpoint_due = True
            if not self.registry.dataloaders and not self._boundary_delivered:
                # No dataloader to give us that boundary (a loop over
                # pre-batched tensors) and nobody calling
                # `ravex.batch_boundary()` either. Mid-iteration is then the
                # best available point — at the cost this hatch has always
                # had, a saved learning rate one step stale.
                self._checkpoint_due = False
                self.checkpoint()

        if not self.registry.dataloaders and not self._boundary_delivered:
            # The same hatch as the checkpoint just above, for the same loop:
            # with no iteration top ever delivered, the stop has nowhere
            # better to happen than here, mid-step, and waiting for a
            # boundary that never comes is the bug this exists to fix.
            self._stop_if_preempted()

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
        if not self._emergency_requested or self._emergency_coordination_active():
            return
        logger.warning(
            "SIGTERM received: stopping at step %d. The final checkpoint and "
            "the flush run on the way out, then the process exits.",
            self.registry.step_count,
        )
        raise Preempted("SIGTERM at step %d" % self.registry.step_count)

    def _saves_every_step(self) -> bool:
        """Whether Moonclip chooses the saves between two checkpoints
        (GPU-517): the backend's answer once it is open, and before that the
        configured one's, Moonclip with deltas on. If Moonclip then turns out
        to be unavailable, the fallback answers no from then on."""
        if self._backend is not None:
            return bool(getattr(self._backend, "saves_every_step", False))
        return self.config.backend == "moonclip" and self.config.delta

    def _save_due(self, step: int) -> bool:
        """Whether to save at the end of ``step``.

        In a window Moonclip's choice (GPU-517), asked at every step: how
        often to save between checkpoints is what saving costs, and Moonclip
        is what measures that - the copy, the write, the upload. Otherwise
        every ``checkpoint_every`` steps. Before the backend is open only a
        checkpoint, whose save opens it; Moonclip takes nothing else in its
        first window either.
        """
        if self._backend is not None and self._saves_every_step():
            if self._saves_together() and get_rank() != 0:
                return self._follow_rank_zero(step)
            return self._backend.wants(step)
        return step % self.config.checkpoint_every == 0

    def _saves_together(self) -> bool:
        """Whether a save here is a collective every rank has to enter.

        A sharded model over several ranks: collecting is a gather, and the
        save ends on a verdict all of them take. Replicated ranks other than 0
        leave `checkpoint` at its first lines, so whatever they decide costs
        nothing.
        """
        return get_world_size() > 1 and self.registry.has_sharded_models()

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
        every = self._rank_zero_every or self.config.checkpoint_every
        due = self._is_checkpoint_step(step) or (
            self._followed_save is not None and step >= self._followed_save + every
        )
        if due:
            self._followed_save = step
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
        if get_rank() == 0 and self._backend is not None:
            mine = self._backend.cadence()
        every = _broadcast_object(_dist(), mine, src=0)
        if get_rank() != 0:
            self._rank_zero_every = every

    def _is_checkpoint_step(self, step: int) -> bool:
        """Whether ``step`` is a checkpoint, and not one of the deltas between."""
        return step % self.config.checkpoint_every == 0

    def watch_iterations(self, optimizer: Any) -> None:
        """Take the top of each iteration from the models ``optimizer`` trains (GPU-276).

        The batch boundary is the moment between one ``optimizer.step()`` and
        the next batch: the LR scheduler has stepped, no gradient is in
        flight. A dataloader hands it over at each ``next()``; a loop over
        tensors it already holds used to have to call ``ravex.batch_boundary()``
        or get checkpoints taken mid-step and, on several nodes, rounds that
        never close. Every loop has another moment that is the same one: the
        first forward of the model after a step. Gradient accumulation does not
        move it - the micro-batches after the first have no step before them -
        and an evaluation between steps is still between steps.

        So each root model whose parameters ``optimizer`` holds gets a forward
        pre-hook, first in line - ahead of FSDP's own, which unshards the
        parameters this boundary may checkpoint or replace. It does nothing
        unless a step has happened since the last boundary, and the very first
        forward of a run counts as one, which is where a run with no
        dataloader resumes. The hooks come off when the run ends.
        """
        try:
            models = [
                model for model in self.registry.models
                if id(model) not in self._iteration_hooks
                and self.registry._optimizer_owns(optimizer, model)
            ]
        except Exception as exc:
            logger.debug("Could not find the models of an optimizer: %s", exc)
            return
        if not models:
            return
        hook: Any = self._forward_boundary
        try:
            import torch._dynamo

            # Run as Python, not traced into a compiled graph: a checkpoint is
            # file I/O, and a round is network.
            hook = torch._dynamo.disable(hook)
        except Exception:
            pass
        for model in models:
            # With the keyword arguments, where a Hugging Face model gets
            # its `input_ids`: the tokens the throughput counts (GPU-436).
            self._iteration_hooks[id(model)] = model.register_forward_pre_hook(
                hook, prepend=True, with_kwargs=True
            )
            self._watch_activations(model)

    def _forward_boundary(self, module: Any, args: Any, kwargs: Any = None) -> None:
        if not self._enabled or self._shutdown_done:
            return
        if self._iteration_armed:
            self.on_batch_boundary()
        if self._metrics is not None and getattr(module, "training", False):
            self._count_tokens(args, kwargs)

    def _count_tokens(self, args: Any, kwargs: Any) -> None:
        """Count the tokens of a forward in training, from the ids' shape (GPU-436).

        A forward under ``no_grad`` is an evaluation, whose tokens are no
        training throughput. Only shapes are read: no wait for the GPU.
        """
        try:
            import torch

            if not torch.is_grad_enabled():
                return
            from ravex._pretraining import token_ids

            ids = token_ids(args or (), kwargs)
            if ids is None:
                return
            self._tokens += int(ids.numel())
            self._check_contamination(ids)
            self._samples += int(ids.shape[0]) if ids.dim() > 1 else 1
            self._sequence = int(ids.shape[-1]) if ids.dim() > 0 else None
            self._autocast_dtype = _autocast_dtype(torch, ids.device.type)
            # The forward of a histogram step: its blocks' outputs are charted.
            every = self.config.histograms_every
            if (
                self.config.training_metrics and every > 0
                and (self.registry.step_count + 1) % every == 0
                and not self._activations
            ):
                self._activations_due = True
        except Exception as exc:
            logger.debug("Could not count the tokens of a forward: %s", exc)

    def _watch_activations(self, model: Any) -> None:
        """Chart the outputs of the first, middle and last block (GPU-436).

        A forward hook per block that does nothing but test a flag, except in
        the forward of a histogram step. Not on a compiled model: a hook that
        sometimes works is a graph that recompiles, which costs more than any
        chart is worth.
        """
        if not self.config.training_metrics or self.config.histograms_every <= 0:
            return
        try:
            from ravex._dist.collectives import unwrap_model
            from ravex._pretraining import _blocks

            if _compiled(model):
                logger.info("No activation histograms: the model is compiled.")
                return
            name, blocks = _blocks(unwrap_model(model))
            for index in sorted({0, len(blocks) // 2, len(blocks) - 1}) if blocks else []:
                block = blocks[index]
                if _compiled(block):
                    continue
                key = "train/activations/" + ("%s.%d" % (name, index) if name else str(index))
                self._activation_hooks.append(block.register_forward_hook(self._activation_hook(key)))
        except Exception as exc:
            logger.debug("Could not watch the activations of %s: %s", type(model).__name__, exc)

    def _activation_hook(self, key: str) -> Any:
        def hook(_module: Any, _args: Any, output: Any) -> None:
            if not self._activations_due or key in self._activations:
                return
            tensor = output[0] if isinstance(output, (tuple, list)) and output else output
            dtype = getattr(tensor, "dtype", None)
            if dtype is None or not dtype.is_floating_point:
                return
            from ravex._metrics import _histogram

            try:
                self._activations[key] = _histogram(tensor)
            except Exception as exc:
                logger.debug("Could not chart %s: %s", key, exc)

        return hook

    def unwatch_iterations(self) -> None:
        for handle in list(self._iteration_hooks.values()) + self._activation_hooks:
            try:
                handle.remove()
            except Exception:  # pragma: no cover - defensive
                pass
        self._iteration_hooks.clear()
        self._activation_hooks = []
        # And the step hooks on the optimizers, which outlive the run with
        # the optimizer (GPU-476): a step taken after it would be counted
        # by a runtime that is over.
        from ravex._patches import detach_step_hook

        for optimizer in self.registry.optimizers:
            if getattr(optimizer, "_ravex_hooked", None) is self:
                detach_step_hook(optimizer)

    def resume_if_ready(self) -> None:
        """Resume now if it has not happened and the run can be restored.

        Ready means an optimizer exists: what a resume restores is the model
        and the optimizer together, and one asked for before the optimizer is
        built would restore the model and leave the optimizer's state behind.
        Called from the batch boundary and from `ravex.step()`, the two places
        a loop without a dataloader reaches before its first step (GPU-275).
        """
        if not self._enabled or self._resume_attempted or self._restoring:
            return
        if threading.current_thread() is not self._training_thread:
            return
        if not self.registry.optimizers:
            return
        self._try_resume()

    def on_batch_boundary(self) -> None:
        """Called at the top of each training iteration, before the batch.

        Two callers: the dataloader wrapper, which gets this moment for free,
        and `ravex.batch_boundary()`, which is how a loop without a dataloader
        hands it over.
        """
        if not self._enabled:
            return
        # The top of the first iteration, for a loop with no dataloader: the
        # model and the optimizer exist and no batch has gone through them.
        # Left to the first `optimizer.step()` instead, the resume landed
        # after a forward and backward on the fresh weights - the restored
        # state overwrote that update, the step was counted anyway, and the
        # batch it should have trained on never was (GPU-275).
        self.resume_if_ready()
        # The outer loop at the top of the first iteration, before any step
        # (GPU-213). Built at the first `optimizer.step()` instead, each node
        # had already trained one step on its own data, so no two held the
        # same parameters at the seed round: the source's state always had to
        # be downloaded - 40 s for 0.5 GB on a RunPod private network, the
        # source training meanwhile - even when every node had built the same
        # model from the same seed. Here they hold what they built, and a node
        # whose state matches the source's skips the download
        # (`adopt_run_state`). A model registered later is taken at its first
        # step, as before.
        if self.config.outer_loop and self._outer is None and self.registry.models:
            self._outer_loop()
        # Whoever delivered it - a dataloader, the script, a forward - the
        # iteration's top has been taken, and the forward hook stands down
        # until the next step.
        self._iteration_armed = False
        # Remembered because the *checkpoint* hatch in `on_step` reads "no
        # dataloader" as "no boundary". A loop that calls
        # `ravex.batch_boundary()` has the boundary without having a
        # dataloader, and its checkpoints belong here rather than mid-step.
        self._boundary_delivered = True
        if self._flight is not None and self._flight.done.is_set():
            # Back from the network: into the model at the first boundary
            # after, not at the next round's, so it is as little late as the
            # link allows (GPU-230).
            self._land_round()
        if self._round_due:
            self._round_due = False
            self._close_outer_round()
        if self._checkpoint_due:
            self._checkpoint_due = False
            self.checkpoint()
        # Last, so a checkpoint that was due anyway is the one the teardown
        # finds already written: the stop costs no second save of this step.
        self._stop_if_preempted()

    # ─── metrics, GPU-147 ───────────────────────────────────────────────

    def log_metrics(self, values: Dict[str, Any], step: Optional[int] = None) -> None:
        """Queue already-prepared metrics. See `ravex.log_metrics`."""
        if self._metrics is None or not self._enabled:
            return
        from ravex._pretraining import with_perplexity

        # Beside the loss, under the names charts look for (GPU-436).
        values = with_perplexity(values)
        local_step = self.registry.step_count if step is None else int(step)
        if self._round_means is not None:
            # A multi-node run: the model's metrics, averaged over the nodes
            # at the end of the round (GPU-135), on the model's axis - its
            # steps over every node, known only then.
            self._round_means.add(values)
            # And this node's own line, on its own steps (GPU-232). Scalars
            # only: the round's writer already logs one node's histograms on
            # the model's series, and a copy per node is bins nobody compares.
            from ravex._metrics import Scalar

            scalars = {key: value for key, value in values.items() if isinstance(value, Scalar)}
            if scalars:
                self._metrics.log(local_step, scalars)
            return
        self._metrics.log(local_step, values)

    def _open_run_record(self, uploader: Any) -> None:
        """Write `run.json` if this store is new, and say the run is running.

        At the same moment the metrics segment opens, and for the same reason:
        this is the first point where the resume has happened, so the step is
        the real one, and where the process group is up, so rank 0 is known.
        """
        if not is_main_process():
            return
        try:
            from ravex import __version__
            from ravex._runs import RUN_FILE, STATUS_FILE, ensure_run, read_json, write_status

            directory = self.config.storage.path
            self._run_record_inherited = read_json(os.path.join(directory, RUN_FILE)) is not None
            self._run_record = ensure_run(
                directory,
                run_id=self.config.run_id,
                name=self.config.name,
                config=self.config,
                parent=self._fork_parent,
                version=__version__,
            )
            self._run_uploader = uploader
            self._upload_store_file(RUN_FILE)
            write_status(
                directory,
                state="running",
                step=self.registry.step_count,
                run_id=self._run_record.get("run_id"),
                extra=self._status_extra(),
            )
            self._upload_store_file(STATUS_FILE)
        except Exception as exc:
            # A run that cannot describe itself still trains. The dashboard is
            # the thing that loses, and it says so by having nothing to show.
            logger.warning("Cannot record this run: %s", exc)

    def _status_extra(self) -> Optional[Dict[str, Any]]:
        """What ``status.json`` says beyond the state and the step: a resume's
        notice, and where the run stops and how long it has to go (GPU-549).

        ``final_step`` is ``max_steps``, the only end Ravex knows for sure: a
        run that ends with its data or its epochs has none, and says none
        rather than a guess. ``remaining_seconds`` is the steps left times
        this process's pace (:attr:`_step_seconds`), so after a resume or a
        fork it counts only what is left; absent until a step is measured.
        """
        extra: Dict[str, Any] = {}
        if self._resume_notice is not None:
            extra["notice"] = self._resume_notice
        if self.config.max_steps:
            final = int(self.config.max_steps)
            extra["final_step"] = final
            if self._step_seconds is not None:
                extra["remaining_seconds"] = round(max(0, final - self.registry.step_count) * self._step_seconds, 1)
        return extra or None

    def _record_status(self, state: str) -> None:
        """Overwrite `status.json`. Cheap enough for every checkpoint."""
        if self._run_record is None:
            return
        try:
            from ravex._runs import STATUS_FILE, write_status

            write_status(
                self.config.storage.path,
                state=state,
                step=self.registry.step_count,
                run_id=self._run_record.get("run_id"),
                extra=self._status_extra(),
            )
            self._upload_store_file(STATUS_FILE)
        except Exception as exc:
            logger.debug("Cannot update the run's status: %s", exc)
        # Not on this thread while the run trains: listing the store waits for
        # the write in flight, and at a checkpoint that is the checkpoint's own.
        # On deepseek-1b a 9.5 GB full held the training loop for the 80 s of
        # its write, every checkpoint (GPU-517). The listing thread sends it
        # instead, woken now; at the end of the run there is no training to
        # hold up, and the last list must be sent before the store closes.
        if state == "running" and self._listing_thread is not None:
            self._listing_now.set()
        else:
            self._ship_checkpoints()

    def _open_shipper(self) -> Any:
        """Start sending this run to the platform's backend, if one is configured.

        Returns the shipper's ``notify``, which takes the same paths the bucket
        uploader does. The first process on each machine also picks up what an
        earlier execution on this store left unsent (GPU-156).
        """
        if not self.config.metrics_endpoint or self._shipper is not None:
            return self._shipper.notify if self._shipper is not None else None
        try:
            from ravex._metrics import _environment_rank
            from ravex._ship import Shipper, describe_store

            path, uri = describe_store(self.config.storage)
            self._shipper = Shipper(
                self.config.metrics_endpoint,
                path,
                token=self.config.metrics_token,
                store_uri=uri,
                recover=(_environment_rank("LOCAL_RANK") or 0) == 0,
            )
            logger.info("Sending this run to %s", self.config.metrics_endpoint)
        except Exception as exc:
            logger.warning("Cannot send this run to %s: %s", self.config.metrics_endpoint, exc)
            return None
        self._listing_stop = threading.Event()
        self._listing_thread = threading.Thread(
            target=self._keep_listing, args=(self._listing_stop,), name="ravex-checkpoint-list", daemon=True
        )
        self._listing_thread.start()
        return self._shipper.notify

    #: How often the backend's checkpoint list is brought up to date between
    #: checkpoints (GPU-504). A class attribute so a test can shorten it.
    LIST_EVERY_SECONDS = 30.0

    def _keep_listing(self, stop: threading.Event) -> None:
        """Send the store's checkpoint list every `LIST_EVERY_SECONDS`.

        The list used to go only with `status.json`, at each `checkpoint_every`
        step. A run that saves a delta at every step, and a full whose write
        finishes minutes after it started, then had checkpoints in its store
        the backend never heard of: on 2026-11-22 a two-node run stopped at
        step 69, before its first step 100, left a complete 9.6 GB full with
        no row, no resume to offer and no way to delete it but the whole run
        (GPU-504). On a thread of its own because the store's listing waits
        for the writes in flight, which can take minutes, and Moonclip lets
        the GIL go while it waits: training is never held up by it. An
        unchanged list is not sent again (`Shipper.checkpoints`).
        """
        while not stop.is_set():
            # At its turn, or sooner when a checkpoint asks (`_record_status`).
            self._listing_now.wait(self.LIST_EVERY_SECONDS)
            self._listing_now.clear()
            if stop.is_set():
                return
            self._ship_checkpoints()

    def _stop_listing(self) -> None:
        """Stop `_keep_listing` and wait for it, before the backend closes."""
        if self._listing_stop is None:
            return
        self._listing_stop.set()
        self._listing_now.set()
        if self._listing_thread is not None and self._listing_thread is not threading.current_thread():
            self._listing_thread.join()
        self._listing_stop = None
        self._listing_thread = None

    def _ship_checkpoints(self) -> None:
        """Tell the backend which steps the store holds: what a resume can pick."""
        if self._shipper is None or self._backend is None or not is_main_process():
            return
        try:
            self._shipper.checkpoints(self._backend.known_checkpoints())
        except Exception as exc:
            logger.debug("Cannot list the checkpoints for the backend: %s", exc)

    def _upload_store_file(self, name: str) -> None:
        uploader = getattr(self, "_run_uploader", None)
        if uploader is None:
            return
        try:
            uploader(name)
        except Exception as exc:
            logger.debug("Cannot queue %s for the remote store: %s", name, exc)

    def _store_uploader(self) -> Any:
        """What sends a file written beside the checkpoints to the remote store, or None.

        Moonclip's ``sync_prefix`` (GPU-152): the chunk goes up on Moonclip's
        own sync thread, over the S3 client that already carries the
        checkpoints, so there is one set of credentials and one code path
        talking to the bucket. None when the store is local, or when the
        backend cannot do it - and that second case says so, because the
        metrics would then be on a machine a dashboard cannot see.
        """
        if not self.config.storage.is_remote:
            return None
        if not self._ensure_backend():
            return None
        backend = self._backend
        manager = getattr(backend, "_manager", None)
        if manager is None:
            logger.warning(
                "Metrics stay in %s and do not reach the bucket: the %s cannot "
                "upload them",
                self.config.storage.path,
                type(backend).__name__,
            )
            return None
        sync_prefix = manager.sync_prefix
        root = getattr(backend, "store_root", None)
        if root is None or os.path.abspath(root) != os.path.abspath(self.config.storage.path):
            # A per-rank store: the metrics directory is not inside the store
            # Moonclip syncs, and a path relative to one is not to the other.
            logger.warning(
                "Metrics stay in %s and do not reach the bucket: the store "
                "Moonclip syncs is %s",
                self.config.storage.path,
                root,
            )
            return None
        return sync_prefix

    def _check_contamination(self, ids: Any) -> None:
        """Compare this forward's token ids with the benchmarks' n-grams, on
        one forward every ``contamination_every`` steps (GPU-437). The index
        is read at the first one; a missing or unreadable index is said once
        and the run trains on without the check."""
        if not self.config.contamination_index or not is_main_process():
            return
        if self._contamination is None:
            from ravex._contamination import Check, read_index

            try:
                index = read_index(self.config.contamination_index, self.config.storage)
            except Exception as exc:
                logger.warning("No contamination check: %s could not be read (%s)", self.config.contamination_index, exc)
                self._contamination = False
                return
            logger.info(
                "Checking for contamination against %s (%s), made with the tokenizer %s",
                ", ".join(b["name"] for b in index.benchmarks), self.config.contamination_index, index.tokenizer,
            )
            self._contamination = Check(index, max(1, self.config.contamination_rows))
        if self._contamination is False:
            return
        step = self.registry.step_count
        every = max(1, self.config.contamination_every)
        if step % every == 0 and step != self._contamination_step:
            self._contamination_step = step
            self._contamination.observe(ids)

    def waited_for_data(self, seconds: float) -> None:
        """The loop waited this long for a batch (GPU-522)."""
        self._spent["data_wait"] += seconds

    def _log_step_metrics(self, optimizer: Any) -> None:
        """The learning rates, the time per step and where it went, and the
        compute figures, every `metrics_every` steps."""
        step = self.registry.step_count
        now = time.perf_counter()
        if self._metrics_mark is None:
            # The time before the first step's end - the start, the resume,
            # the first step's own warm-up - counts as no step's; its tokens
            # are in the model all the same.
            self._goodput.add(now - self._born, now - self._born, self._tokens, self.config.price_per_hour)
            self._metrics_mark = (step, now, self._tokens, self._samples)
            self._spent_mark = dict(self._spent)
            return
        if step % self.config.metrics_every != 0:
            return
        from ravex._metrics import prepare

        mark_step, mark_time, mark_tokens, mark_samples = self._metrics_mark
        self._metrics_mark = (step, now, self._tokens, self._samples)
        spent_mark, self._spent_mark = self._spent_mark, dict(self._spent)
        values: Dict[str, Any] = {}
        if step > mark_step:
            values["train/step_seconds"] = prepare(
                "train/step_seconds", (now - mark_time) / (step - mark_step)
            )
            # A save's block is not the steps' pace: a checkpoint in the window
            # would otherwise push the estimate up for the windows after it.
            pace = max(0.0, now - mark_time - (self._spent["checkpoint"] - spent_mark["checkpoint"])) / (step - mark_step)
            self._step_seconds = pace if self._step_seconds is None else 0.8 * self._step_seconds + 0.2 * pace
            # Where the steps' time went besides the steps: per step, so the
            # three sit on the same scale as train/step_seconds (GPU-522).
            for cause, value in self._spent.items():
                name = "perf/%s_s" % cause
                values[name] = prepare(name, (value - spent_mark[cause]) / (step - mark_step))
        tokens = self._tokens - mark_tokens
        lost = sum(self._spent.values()) - sum(spent_mark.values())
        self._goodput.add(now - mark_time, lost, tokens, self.config.price_per_hour)
        if tokens > 0 and now > mark_time:
            # This process's tokens over its own time: per GPU, with no
            # collective, since each rank feeds its one GPU its own batch.
            from ravex._pretraining import MFU, SAMPLES_PER_SECOND, TFLOPS, TOKENS_PER_SECOND

            rate = tokens / (now - mark_time)
            values[TOKENS_PER_SECOND] = prepare(TOKENS_PER_SECOND, rate)
            values[SAMPLES_PER_SECOND] = prepare(
                SAMPLES_PER_SECOND, (self._samples - mark_samples) / (now - mark_time)
            )
            flops = self._model_flops()
            if flops:
                values[MFU] = prepare(MFU, flops.mfu(rate, self._sequence))
                values[TFLOPS] = prepare(TFLOPS, flops.tflops(rate, self._sequence))
        if self._contamination:
            for name, value in self._contamination.figures().items():
                values[name] = prepare(name, value)
        gpus = int(os.environ.get("LOCAL_WORLD_SIZE", "1") or 1)
        for name, value in self._goodput.metrics(gpus).items():
            values[name] = prepare(name, value)
        if now - self._goodput_written >= 1.0 and is_main_process():
            self._goodput_written = now
            try:
                self._goodput.write(self.config.storage.path, step)
            except OSError as exc:
                logger.debug("Cannot write the goodput file: %s", exc)
        groups = getattr(optimizer, "param_groups", None) or []
        for index, group in enumerate(groups):
            lr = group.get("lr") if isinstance(group, dict) else None
            if lr is None:
                continue
            name = "train/lr" if len(groups) == 1 else "train/lr/group%d" % index
            try:
                values[name] = prepare(name, lr)
            except (TypeError, ValueError):
                continue
        if values:
            self.log_metrics(values, step)

    def _model_flops(self) -> Any:
        """What a token costs the watched models, and the GPU's peak for it (GPU-436).

        Settled once. False off CUDA, on a GPU or a dtype
        :data:`ravex._pretraining.PEAKS` has no peak for, and on a sharded
        model, whose rank holds a fraction of the parameters it would count.
        """
        if self._flops is not None:
            return self._flops
        self._flops = False
        try:
            import torch

            if not torch.cuda.is_available() or self.registry.has_sharded_models():
                return self._flops
            from ravex._dist.collectives import unwrap_model
            from ravex._pretraining import Flops, flops_for, peaks_for

            name = torch.cuda.get_device_name(torch.cuda.current_device())
            peaks = peaks_for(name)
            if peaks is None:
                logger.info("No MFU: %s is not in Ravex's table of GPU peaks.", name)
                return self._flops
            tf32 = bool(torch.backends.cuda.matmul.allow_tf32) or (
                torch.get_float32_matmul_precision() != "highest"
            )
            models = [m for m in self.registry.models if id(m) in self._iteration_hooks]
            found = [flops_for(unwrap_model(m), peaks, self._autocast_dtype, tf32) for m in models]
            parts = [part for part in found if part is not None]
            if not parts or len(parts) != len(found):
                return self._flops
            per_token = sum(part.per_token for part in parts)
            seconds = sum(part.per_token / part.peak_tflops for part in parts)
            attention = sum(part.attention_per_position for part in parts)
            self._flops = Flops(per_token, attention, per_token / seconds)
        except Exception as exc:
            logger.debug("Could not work out the model's FLOPs: %s", exc)
        return self._flops

    def note_grad_norm(self, norm: Any) -> None:
        """Keep what ``clip_grad_norm_`` returned, for this step's chart (GPU-274).

        A device tensor, kept as it is: reading it here would wait for the GPU
        inside the script's own call. Bounded, for a script that clips on every
        micro-batch of a long accumulation.
        """
        if self._enabled and self.config.training_metrics and len(self._noted_grad_norms) < 64:
            self._noted_grad_norms.append(norm)

    def _log_training_metrics(self, optimizer: Any) -> None:
        """The gradient norm and the largest parameters' histograms (GPU-274).

        What a script with nothing but the decorator still gets to see about
        its model. Here, after ``optimizer.step()``, because it is the one
        moment Ravex holds the gradients the step used: before the next
        ``zero_grad()``, whenever the script calls it. Only queued device work,
        as for anything logged: the writer thread reads it back.

        Rank 0 only - the other ranks' records are dropped anyway, so they do
        not pay for them. Not on a sharded model: rank 0 holds one shard, a
        norm or a histogram of it would be a fraction of the model presented
        as the whole, and gathering the rest is a collective that this
        rank-0-only path cannot start.

        The norm is the one ``clip_grad_norm_`` returned in this step when the
        script clipped: taken before the clip, it says how large the gradients
        were, where one measured here would read ``max_norm`` on every step
        that clipped. Measured on the gradients when the script did not clip.
        """
        noted, self._noted_grad_norms = self._noted_grad_norms, []
        if not self.config.training_metrics:
            return
        step = self.registry.step_count
        norm_due = step % self.config.metrics_every == 0
        every = self.config.histograms_every
        histograms_due = every > 0 and step % every == 0
        if not (norm_due or histograms_due):
            return
        samples, self._update_samples = self._update_samples, []
        activations, self._activations = self._activations, {}
        self._activations_due = False
        if not self._training_metrics_applies():
            return
        from ravex._metrics import combined_norm, grad_norm, parameter_histograms, prepare, update_ratios

        values: Dict[str, Any] = {}
        try:
            if norm_due:
                norm = combined_norm(noted) if noted else grad_norm(optimizer)
                if norm is not None:
                    values["train/grad_norm"] = prepare("train/grad_norm", norm)
            if histograms_due:
                values.update(parameter_histograms(self._charted(optimizer)))
                values.update(update_ratios(samples))
                values.update(activations)
        except Exception as exc:
            # A chart missing a point is the whole cost; the step went through.
            logger.debug("Could not take the training metrics at step %d: %s", step, exc)
            return
        if values:
            self.log_metrics(values, step)

    def _training_metrics_applies(self) -> bool:
        """Whether this process takes the training metrics, settled once (GPU-274)."""
        if self._training_metrics_apply is None:
            from ravex._dist.collectives import get_rank

            sharded = self.registry.has_sharded_models()
            if sharded:
                logger.info(
                    "No automatic gradient norm or parameter histograms: the "
                    "model is sharded, and this rank holds only its shard."
                )
            self._training_metrics_apply = get_rank() == 0 and not sharded
        return self._training_metrics_apply

    def _charted(self, optimizer: Any) -> List[Tuple[str, Any]]:
        """The parameters charted per layer that ``optimizer`` steps (GPU-436), in the models' names."""
        from ravex._dist.collectives import unwrap_model
        from ravex._pretraining import layer_parameters

        stepped = {
            id(param)
            for group in getattr(optimizer, "param_groups", None) or []
            for param in group.get("params", [])
        }
        models = self.registry.models
        out: List[Tuple[str, Any]] = []
        for index, model in enumerate(models):
            chosen = self._layer_params.get(id(model))
            if chosen is None:
                try:
                    chosen = layer_parameters(unwrap_model(model))
                except Exception as exc:
                    logger.debug("Could not choose the layers of %s: %s", type(model).__name__, exc)
                    chosen = []
                self._layer_params[id(model)] = chosen
            prefix = "" if len(models) == 1 else "model%d." % index
            out.extend((prefix + name, param) for name, param in chosen if id(param) in stepped)
        return out

    def before_step(self, optimizer: Any) -> None:
        """Before a histogram step's ``optimizer.step()``: sample the charted weights (GPU-436).

        The update-to-weight ratio needs the weights before the step and
        after: a strided copy of a few thousand elements of each charted
        parameter, on the device, and only on the steps that chart.
        """
        if not self._enabled or self._restoring or self._metrics is None or not self.config.training_metrics:
            return
        if self._leader_optimizer_id is not None and id(optimizer) != self._leader_optimizer_id:
            return
        every = self.config.histograms_every
        if every <= 0 or (self.registry.step_count + 1) % every != 0:
            return
        try:
            if not self._training_metrics_applies():
                return
            from ravex._metrics import update_sample

            self._update_samples = [
                (name, param, update_sample(param)) for name, param in self._charted(optimizer)
            ]
        except Exception as exc:
            logger.debug("Could not sample the weights before a step: %s", exc)
            self._update_samples = []

    # ─── the outer loop, GPU-113 ────────────────────────────────────────

    def _outer_loop(self):
        """The outer loop and its exchange, built once. None if unavailable.

        Built here rather than at activation because it needs a model, and at
        activation there may not be one yet — the registry fills up as the
        training loop runs. First step that has one is the earliest honest
        moment, and it is before any round could be due.

        ``False`` is remembered as "asked and could not be had", so a job
        without a rendezvous does not retry, and log, every step of the run.
        """
        if self._outer is False:
            return None
        if self._outer is not None:
            return self._outer

        if not self.registry.models:
            # Not a refusal, and this distinction is load bearing: a model
            # built inside the decorated function is registered by the patches
            # partway through, so "none yet" at step one is ordinary and
            # remembering it as a failure would leave the run training alone
            # for a reason that stopped being true immediately after.
            return None

        try:
            self._outer = self._build_outer_loop()
        except NoPeers as exc:
            # The one case a node goes on alone: nobody was ever there to
            # train with. Anything else rises - a region out of reach
            # (GPU-233), a peer gone silent (GPU-443), and equally a
            # rendezvous too few nodes reached, a run this node could not
            # join or whose state it could not take (GPU-459): there were
            # peers, and training this node alone for the whole run is a
            # second model, paid for, under the run's name. The job ends,
            # and its machine with it. The exchanges' threads are daemons
            # and go with it.
            logger.warning(
                "Could not start the outer loop (%s). Training continues "
                "locally, which for a job that expected to train with peers "
                "is not a degraded mode - it is a different run.",
                exc,
            )
            self._outer = False
            return None
        except Exception as exc:
            # Said here, as it happens (GPU-501). The traceback only comes out
            # after the exit, and on gpu501-001 the exit was a full checkpoint
            # of deepseek-1b going up to the bucket: minutes of a job saying
            # nothing, with its last line a checkpoint at step 1.
            self._outer_refused = str(exc)
            logger.error(
                "The outer loop could not start: %s. Ending the job, without a "
                "checkpoint: this node's steps were never the run's.",
                exc,
            )
            raise
        return self._outer or None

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
        if self.config.run_id:
            return True
        if self._run_record is not None:
            return bool(self._run_record_inherited and self._run_record.get("run_id"))
        from ravex._runs import RUN_FILE, read_json

        record = read_json(os.path.join(self.config.storage.path, RUN_FILE))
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
        if not self.config.outer_rendezvous:
            return None
        world = get_world_size()
        if world < 2:
            return None
        return get_rank(), world

    def _shard_suffix(self) -> str:
        """What sets one shard's job, rounds and outer state apart from another
        on the same node: nothing on a node of one process."""
        shard = self._node_shard()
        return "" if shard is None else ".shard%d" % shard[0]

    def _outer_job(self) -> str:
        return self.config.outer_job + self._shard_suffix()

    def _outer_root(self) -> Optional[str]:
        root = self.config.outer_root
        return root + self._shard_suffix() if root else root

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
        shard = self._node_shard()
        if shard is None:
            return
        reasons = []
        if self.config.outer_round_seconds:
            reasons.append("outer_round_seconds closes rounds on each process's clock")
        if self.config.outer_member is None:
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

        models = self.registry.models
        if len(models) > 1:
            raise RuntimeError(
                "%d models are registered and the outer loop averages one. "
                "Name the one being trained with ravex.track(model=...)"
                % len(models)
            )

        self._check_node_shards()
        address = self.config.outer_rendezvous
        joining = False
        ceiling = None
        if address:
            # GPU-129: a store of Ravex's own, outside every training process,
            # and node numbers handed out as nodes arrive instead of ranks
            # assigned once, to everybody at the same moment, by torchrun.
            store, rank, world, joining = self._join_rendezvous(address)
            ceiling = partial(_rendezvous.registered, store)
            if not self._knows_its_run():
                # GPU-135: nodes started on their own each describe a run of
                # their own unless they are told which one they are.
                logger.warning(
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
            raise NoPeers(
                "no rendezvous store: the outer loop takes peer addresses and "
                "the job token from torch's store, which exists only after "
                "init_process_group. Launch under torchrun (across machines "
                "with --rdzv-backend=c10d), or start `ravex rendezvous` and "
                "give its address as outer_rendezvous"
            )

        if not address and world < 2:
            raise NoPeers("world size is %d; a round needs peers" % world)

        # The set this node exchanges with is now asked for **per round**
        # rather than computed once (GPU-121). Computed once, a node that joins
        # a run in progress appears in it nowhere and no amount of announcing
        # helps; asked per round, membership is a function of the round number
        # and every member computes the same answer for the same round.
        self._membership = Membership(store, rank, world, ceiling=ceiling)
        self.store_for_joins = store
        root = self._outer_root() or os.path.join(self._rounds_base(), str(rank))
        exchange = self._open_exchange(rank, store, root)
        self._exchange = exchange
        self._region_exchanges = self._open_region_exchanges(rank, store, root, exchange)

        loop = OuterLoop(
            models[0],
            inner_steps=self.config.outer_inner_steps,
            round_seconds=self.config.outer_round_seconds or None,
            lr=self.config.outer_lr,
            momentum=self.config.outer_momentum,
            momentum_warmup=self.config.outer_momentum_warmup,
            combine_mode=self.config.outer_combine,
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
        deadline = time.monotonic() + self.config.outer_deadline
        if joining:
            # A run already going. The outer parameters come from the members,
            # published for a round boundary they all agree on — not from a
            # seed round, which is long over. See `membership.join`.
            if not join_run(
                store, exchange, loop, rank, world, deadline,
                window=self._membership.span(),
            ):
                raise RuntimeError(
                    "could not join the run within %ds. Nothing was published, "
                    "so the members closed their rounds without this node"
                    % self.config.outer_deadline
                )
            self._membership.take_in_joined()
        else:
            self._load_resumed_outer(loop)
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
                UNREAD if self._outer_unread is not None
                else (int(loop.round_number), int(loop.model_steps)),
                deadline,
            )
            if not adopt_run_state(loop, exchange, source, rank, deadline):
                raise RuntimeError(
                    "could not take the run's starting state from node %d within "
                    "%ds. Training on this node's own would put it a fixed "
                    "distance from every peer for the rest of the run"
                    % (source, self.config.outer_deadline)
                )
            # Training rounds start after the seed round, which used number 0;
            # a resumed run carries on from the round its source was in.
            loop.round_number = max(int(loop.round_number), SEED_ROUND + 1)
        # What every node now holds, saved before the first round closes: a
        # resume in between would otherwise start the loop from the weights.
        self._save_outer_state(loop)
        self._outer_peers = self._membership.peers_at(loop.round_number)
        self._say_who_is_unreachable(exchange, self._outer_peers)
        logger.info(
            "Outer loop on: %s, %d inner step(s) per round%s%s, reports staged "
            "in %s.",
            "node %d, joined at round %d" % (rank, loop.round_number)
            if joining
            else "rank %d of %d" % (rank, world),
            loop.inner_steps or self.config.outer_inner_steps,
            " to start, moved by the link between %d and %d to wait %.0f%% "
            "of the round for the network" % (
                self.config.outer_min_inner_steps,
                self.config.outer_max_inner_steps,
                100.0 * self.config.network_share,
            )
            if self.config.outer_auto_steps
            else "",
            " or %.0fs" % self.config.outer_round_seconds
            if self.config.outer_round_seconds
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
        if self._outer_store is None:
            from ravex._backends import _per_rank_config, get_backend, outer_store_config

            # One store per shard of a node (GPU-213): each process holds the
            # outer state of its own shard, in a rank directory as a per-rank
            # checkpoint's is.
            per_rank = self._per_rank_active() or self._node_shard() is not None
            self._outer_store = get_backend(
                outer_store_config(_per_rank_config(self.config, per_rank))
            )
        return self._outer_store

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
        if not self._enabled or not (self._per_rank_active() or is_main_process()):
            return
        step = int(self.registry.step_count)
        try:
            self._outer_store_backend().save(
                step,
                loop.state_dict(),
                {"step": str(step), "round": str(int(loop.round_number))},
            )
        except Exception as exc:
            # The run trains on. What is lost is a resume from here taking
            # the momentum with it, and the next round tries again.
            logger.warning(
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
        manager = self._resume_manager
        if manager is None:
            return
        state = getattr(manager, "restored_outer", None)
        saved = getattr(manager, "restored_outer_step", None)
        resumed = getattr(manager, "restored_step", None)
        if state is None and resumed is not None and self._fork_parent is None:
            try:
                store = self._outer_store_backend()
                if not store.known_steps() and self.config.storage.is_remote:
                    # The checkpoints came from somewhere this one did not:
                    # their own store was already here and this one was not.
                    store.restore_from_remote()
                state, saved = self._outer_state_at(store, int(resumed))
            except Exception as exc:
                self._outer_unread = exc
                logger.warning(
                    "Could not read the outer loop's saved state (%s: %s); this "
                    "node takes the state of the furthest node that read its own",
                    type(exc).__name__, exc,
                )
                return
            if state is None:
                logger.info(
                    "No outer loop state saved at or before step %d; the loop "
                    "starts from this node's weights, with no momentum.", resumed,
                )
        if not state:
            return
        chosen = loop.optimizer.state_dict()
        try:
            loop.load_state_dict(state)
        except Exception as exc:
            self._outer_unread = exc
            logger.warning(
                "The checkpoint's outer loop state could not be loaded (%s: %s); "
                "this node takes the state of the furthest node that read its own",
                type(exc).__name__, exc,
            )
            return
        if self._fork_parent is not None or self.config.keep_hyperparameters:
            for name in ("lr", "momentum", "nesterov", "momentum_warmup"):
                setattr(loop.optimizer, name, chosen[name])
        logger.info(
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
            logger.debug("Could not check which peers are reachable: %s", exc)
            return
        region = self.config.outer_region
        dialled = {peer: address for peer, address in missing.items() if address is not None}
        if region and dialled:
            from ravex._dist.exchange import RegionUnreachable, regions_of

            scope = exchange.scope_base or exchange.scope
            theirs = regions_of(exchange.store, scope, dialled, time.monotonic() + 10.0)
            mates = {peer: address for peer, address in dialled.items() if theirs.get(peer) == region}
            if mates:
                raise RegionUnreachable(region, exchange.rank, mates)
        for peer, address in sorted(missing.items()):
            if address is None:
                logger.warning(
                    "Node %s has not said where it listens: it may still be "
                    "starting, or it never reached the rendezvous.", peer,
                )
            else:
                logger.warning(
                    "This node cannot connect to node %s at %s. Every round "
                    "will close without one of the two: the network between "
                    "them does not carry it.", peer, address,
                )

    def _open_exchange(self, rank, store, root):
        from ravex._dist import rendezvous as _rendezvous
        from ravex._dist.exchange import DeltaExchange

        address = self._rendezvous_at
        exchange = DeltaExchange(
            rank,
            store,
            root=root,
            node=str(rank),
            compression_level=self.config.compression_level,
            save_dtype=self.config.outer_save_dtype,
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
        region = self.config.outer_region
        if not region:
            return None
        from ravex._dist import rendezvous as _rendezvous
        from ravex._dist.exchange import (
            DELEGATES_NAMESPACE, REGION_NAMESPACE, RESULTS_NAMESPACE,
            DeltaExchange, announce_region,
        )

        address = self._rendezvous_at
        roles = {
            "region": (REGION_NAMESPACE % region, self.config.outer_save_dtype),
            # The link between regions is the slow one: the aggregates travel
            # cast exactly as a node's delta does on a flat round.
            "delegates": (DELEGATES_NAMESPACE, self.config.outer_save_dtype),
            # Exact: every node takes the step with this very tensor, and a
            # cast here would be one rounding nobody combines away.
            "results": (RESULTS_NAMESPACE, None),
        }
        opened: Dict[str, Any] = {}
        for role, (namespace, save_dtype) in roles.items():
            exchange = DeltaExchange(
                rank,
                store,
                root=os.path.join(root, role),
                node=str(rank),
                compression_level=self.config.compression_level,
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
        logger.info("Outer rounds over regions: this node is in region %r.", region)
        return opened

    def _close_region_exchanges(self, linger: float) -> None:
        if not self._region_exchanges:
            return
        # Each waits for the peers that fetch from it, and only those. Waiting
        # on every peer of the run, as the flat exchange does, held each of
        # the three for the whole linger - nobody outside a region fetches
        # from its exchange - and a node took four minutes to leave a run on
        # four real machines (GPU-143).
        report = self._last_region_report or {}
        rank = next(iter(self._region_exchanges.values())).rank
        mates = [m for m in report.get("region_members") or [] if m != rank]
        expect = {
            "region": mates,
            "delegates": [d for d in report.get("delegates") or [] if d != rank],
            "results": mates if report.get("delegate") == rank else [],
        }
        for role, exchange in self._region_exchanges.items():
            try:
                exchange.close(linger=linger, expect=expect.get(role) or None)
            except Exception:
                pass
        self._region_exchanges = None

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

        if not self.config.outer_rendezvous or self.store_for_joins is None:
            raise cause
        if self._rendezvous_lost():
            # Not this node off the model: the server is gone, and with it
            # every number there is to take (GPU-229).
            self._fail_over(cause)
            return
        store = self.store_for_joins
        old = self._membership.rank
        base = self._membership.base_world
        logger.warning(
            "Leaving the run as node %d at round %d and rejoining under a new "
            "number: %s",
            old, self._outer.round_number, cause,
        )
        try:
            leave(store, old, self._outer.round_number)
        except Exception as exc:
            logger.warning("Could not declare node %d gone: %s", old, exc)
        # Lingering first: a peer may still need a report relayed from here.
        # Not on an exchange opened by a failover a moment ago, which has
        # published nothing: there it waited the full minute for peers to take
        # a round nobody wrote, and the run went on without this node meanwhile.
        try:
            self._exchange.close(
                linger=min(60, self.config.outer_deadline) if linger else 0,
                expect=self._outer_peers,
            )
        except Exception:
            pass
        self._close_region_exchanges(
            min(60.0, float(self.config.outer_deadline)) if linger else 0.0
        )

        node = _rendezvous.register(store)
        membership = Membership(
            store, node, base, ceiling=partial(_rendezvous.registered, store)
        )
        root = self._round_root(node)
        exchange = self._open_exchange(node, store, root)
        self._exchange = exchange
        self._region_exchanges = self._open_region_exchanges(node, store, root, exchange)
        self._outer.node = str(node)
        deadline = time.monotonic() + self.config.outer_deadline
        if not join_run(
            store, exchange, self._outer, node, base, deadline,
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
        self._membership = membership
        self._outer_peers = membership.peers_at(self._outer.round_number)
        logger.warning(
            "Rejoined the run as node %d at round %d.", node, self._outer.round_number
        )
        # The members' state, taken in place of this node's own.
        self._save_outer_state(self._outer)

    def _rounds_base(self) -> str:
        """Where round reports are staged unless ``outer_root`` says: beside
        the checkpoint store, ``<store>.rounds``, never inside it (GPU-240).
        Inside, the closing sync carried every report up to the bucket and a
        restore brought them back down - 24 files and 6.7 MB per node in the
        GPU-235 bench - for files that matter only while their round is open.
        Nothing reads them from the store: a peer fetches a report over the
        exchange, and a rejoin or a failover opens a directory of its own."""
        return os.path.normpath(self.config.storage.path) + ".rounds" + self._shard_suffix()

    def _round_root(self, node: int) -> str:
        """Where node ``node`` stages its round reports. Under the epoch, after
        a failover: numbers start from zero again there, and a directory of
        the previous epoch's node with the same number is not this one's."""
        base = self._outer_root() or self._rounds_base()
        if self._epoch:
            base = os.path.join(base, "e%d" % self._epoch)
        return os.path.join(base, "node%d" % node) if self.config.outer_root else \
            os.path.join(base, str(node))

    def _rendezvous_lost(self) -> bool:
        """Whether the run's server is gone, rather than this node off the
        model. Asked twice, a few seconds apart: one read lost on a busy link
        is not worth moving the run for. Only a run given somewhere else to
        go asks at all."""
        from ravex._dist import rendezvous as _rendezvous

        if len(_rendezvous.candidates(self.config.outer_rendezvous)) < 2:
            return False
        store = self.store_for_joins
        for attempt in range(2):
            if _rendezvous.alive(store):
                _rendezvous.restore_timeout(store, float(self.config.outer_deadline))
                return False
            if attempt == 0:
                time.sleep(_rendezvous.PROBE_TIMEOUT)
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

        addresses = _rendezvous.candidates(self.config.outer_rendezvous)
        job = self._outer_job()
        patience = float(self.config.outer_deadline)
        epoch = self._epoch + 1
        # The last round's peers are the others; the round was this node's too.
        size = len(set(self._outer_peers or []) | {self._membership.rank})
        quorum = size // 2 + 1
        mine = int(self._outer.round_number)
        logger.warning(
            "The rendezvous at %s does not answer (%s). Moving the run to "
            "epoch %d on one of %s; it goes on once %d of the %d node(s) of "
            "the last round are there.",
            self._rendezvous_at, cause, epoch, ", ".join(addresses), quorum, size,
        )
        # The old store is gone; nothing of the exchanges is worth lingering
        # for, since no peer can learn a decision to fetch for.
        try:
            self._exchange.close(linger=0)
        except Exception:
            pass
        self._close_region_exchanges(0.0)

        deadline = time.monotonic() + patience
        store, where, node, base = self._enter_epoch(addresses, job, epoch, quorum, deadline, cause)
        self._epoch, self._rendezvous_at = epoch, where
        self.store_for_joins = store
        membership = Membership(
            store, node, base, ceiling=partial(_rendezvous.registered, store)
        )
        root = self._round_root(node)
        exchange = self._open_exchange(node, store, root)
        self._exchange = exchange
        self._region_exchanges = self._open_region_exchanges(node, store, root, exchange)
        self._outer.node = str(node)

        if node >= base:
            # The epoch was started without this node: in through the join,
            # like any node arriving in a run already going.
            if not join_run(
                store, exchange, self._outer, node, base,
                time.monotonic() + patience, window=membership.span(),
            ):
                raise RuntimeError(
                    "could not join epoch %d of the run within %ds" % (epoch, patience)
                ) from cause
            membership.take_in_joined()
            self._membership = membership
            self._outer_peers = membership.peers_at(self._outer.round_number)
            logger.warning(
                "Joined epoch %d of the run as node %d at round %d.",
                epoch, node, self._outer.round_number,
            )
            self._save_outer_state(self._outer)
            return

        store.set(_FAILOVER_ROUND_KEY % node, str(mine))
        keys = [_FAILOVER_ROUND_KEY % other for other in range(base)]
        while not store.check(keys):
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    "the nodes starting epoch %d did not all say which round "
                    "they were at within %ds" % (epoch, patience)
                ) from cause
            time.sleep(_rendezvous.POLL)
        rounds = [int(store.get(key)) for key in keys]
        furthest = max(rounds)
        source = rounds.index(furthest)
        if not adopt_outer_state(self._outer, exchange, source, node, deadline):
            raise RuntimeError(
                "could not take the outer parameters from node %d of epoch %d "
                "within %ds" % (source, epoch, patience)
            ) from cause
        _rendezvous.opened(where, job, epoch, store)
        self._outer.round_number = furthest + 1
        self._membership = membership
        self._outer_peers = membership.peers_at(self._outer.round_number)
        logger.warning(
            "Carried on in epoch %d as node %d of %d, at round %d, rendezvous "
            "at %s; parameters from node %d.",
            epoch, node, base, self._outer.round_number, where, source,
        )
        self._save_outer_state(self._outer)
        if mine < furthest:
            self._leave_and_rejoin(RoundSplitError(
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

        patience = float(self.config.outer_deadline)
        while True:
            try:
                store, where, process = _rendezvous.elect(
                    addresses, self.config.outer_member, job, epoch, deadline,
                    timeout=patience,
                )
            except TimeoutError as exc:
                raise RuntimeError(
                    "the rendezvous died and no other could be reached or opened "
                    "(%s); this node cannot stay on the run's model" % exc
                ) from cause
            if process is not None:
                self._hosting = process
            try:
                node = _rendezvous.register(store)
                raw = store.compare_set(_FAILOVER_BASE_KEY, "", str(quorum))
                base = int(raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw)
                if node >= base or _rendezvous.wait_for_base(store, base, deadline):
                    return store, where, node, base
                count = _rendezvous.registered(store)
            except Exception as exc:
                if type(exc).__name__ != "DistNetworkError" or time.monotonic() >= deadline:
                    raise
                logger.warning(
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

        job = self._outer_job()
        base = int(self.config.outer_min_nodes)
        addresses = _rendezvous.candidates(address)
        patience = float(self.config.outer_deadline)
        if len(addresses) == 1:
            # Reached first, on its own: a rendezvous behind a network that
            # drops this node's packets is said in two minutes as the run's
            # machines being apart, not after `outer_deadline` as a generic
            # error, two GPUs paid for nothing meanwhile (GPU-242).
            _rendezvous.reach(addresses[0], time.monotonic() + patience)
            store = _rendezvous.connect(addresses[0], job, timeout=patience)
            self._rendezvous_at = address = addresses[0]
        else:
            # The run may have moved since it started (GPU-229): the newest
            # epoch any candidate serves is where it is now.
            store, epoch, address = _rendezvous.current(
                addresses, job, time.monotonic() + patience, timeout=patience
            )
            self._epoch, self._rendezvous_at = epoch, address
            if epoch:
                base = int(store.get(_FAILOVER_BASE_KEY))
                node = _rendezvous.register(store)
                logger.info(
                    "Node %d at the rendezvous %s, epoch %d of job %s: the run "
                    "is going, so this one joins it in progress.",
                    node, address, epoch, job,
                )
                return store, node, base, True
        # A base member takes its own place in the run when it knows it, not
        # the order it arrived in: on a resume the node that restored its
        # store first was rank 0, and the logs read the console's node 1 as
        # node 0 (GPU-237).
        node, joining = _rendezvous.take_number(store, base, self.config.outer_member)
        if joining:
            logger.info(
                "Node %d at the rendezvous %s, job %s: the %d node(s) that start "
                "the run are already there, so this one joins it in progress.",
                node, address, job, base,
            )
            return store, node, base, True
        logger.info(
            "Node %d of the %d that start job %s, at the rendezvous %s.",
            node, base, job, address,
        )
        if not _rendezvous.wait_for_base(
            store, base, time.monotonic() + self.config.outer_deadline
        ):
            raise RuntimeError(
                "only %d of the %d node(s) that start job %s reached the "
                "rendezvous within %ds"
                % (_rendezvous.registered(store), base, job,
                   self.config.outer_deadline)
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
        if self._round_boundary_warned or not self._round_due:
            return
        if self._round_due_at is None:
            return
        waited = self.registry.step_count - self._round_due_at
        if waited < _ROUND_BOUNDARY_GRACE_STEPS:
            return

        self._round_boundary_warned = True
        logger.warning(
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
        if not self._outer or self._exchange is None:
            return
        if self.config.outer_overlap and not self._land_round(wait=True):
            # The round in flight left this node off the run's model, and it
            # has rejoined: the training since went with it, and the round it
            # would have launched was trained on parameters nobody holds.
            return
        started = time.monotonic()
        # What the round cost in training, for the H the next one gets
        # (GPU-231); read before the exchange starts the next round.
        trained_seconds = self._outer.trained_seconds()
        trained_steps = int(self._outer.steps_this_round)
        try:
            self._before_round()
            means = self._round_means.take() if self._round_means is not None else None
            # Kept here until the round lands, which with `outer_overlap` is at
            # the next boundary, before this line runs again (GPU-274).
            self._round_histograms = (
                self._round_means.take_histograms() if self._round_means is not None else {}
            )
            if self.config.outer_overlap:
                self._launch_round(means)
                return
            report = self._round_work(
                self._outer, self._exchange, self._region_exchanges,
                self._outer_peers, means,
            )
        except Exception as exc:
            self._round_failed(exc)
            return
        report["stalled_seconds"] = time.monotonic() - started
        self._spent["comm"] += report["stalled_seconds"]
        report["trained_seconds"] = trained_seconds
        report["trained_steps"] = trained_steps
        self._round_closed(report, time.monotonic() - started)

    def _before_round(self) -> None:
        """What a round boundary does before the round's own work: serve the
        joins and ask who the peers are, at the round number every member
        agrees on. On the training thread, with no round in flight."""
        from ravex._dist.membership import MembershipError, serve_joins

        if self._membership is None:
            return
        # Every member serves a join, a node that joined too (GPU-408): it
        # holds what the starting nodes hold, and once they have all been
        # replaced it is the only one that can take a new node in.
        try:
            serve_joins(
                self.store_for_joins, self._exchange, self._outer,
                self._membership,
            )
        except MembershipError:
            raise
        except Exception as exc:
            # A joiner waits for every acknowledgement and takes
            # state from any member, so one member failing here
            # costs it a retry, not a split.
            logger.warning("Could not serve joins this round: %s", exc)
        try:
            self._outer_peers = self._membership.peers_at(self._outer.round_number)
        except MembershipError:
            raise
        except Exception as exc:
            # Last round's peers. Who is asked no longer decides what
            # is averaged; the store does.
            logger.warning("Could not refresh the peer set: %s", exc)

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
                str(self.config.outer_region),
                regions,
                peers,
                time.monotonic() + self.config.outer_deadline,
                metrics=means,
                error_feedback=self.config.outer_error_feedback,
            )
        return close_round(
            loop,
            exchange,
            peers,
            time.monotonic() + self.config.outer_deadline,
            metrics=means,
            error_feedback=self.config.outer_error_feedback,
        )

    def _round_failed(self, exc: BaseException) -> None:
        """A round that may have left this node off the others' model."""
        from ravex._dist.exchange import RoundSplitError
        from ravex._dist.membership import MembershipError

        if isinstance(exc, MembershipError):
            # `RoundSplitError` among them. Not swallowed and not abandoned:
            # the averages have differed, or would if this node carried on.
            self._leave_and_rejoin(exc)
            return
        # Nothing is expected here any more - `close_round` absorbs what
        # it can - so whatever this is, it is unknown whether the others
        # took the step. Same answer.
        split = RoundSplitError("outer round failed: %s" % exc)
        split.__cause__ = exc
        self._leave_and_rejoin(split)

    def _launch_round(self, means) -> None:
        """Take the round's delta and photograph, and send it off (GPU-230).

        A daemon thread: one stuck on a peer past every deadline must not keep
        the process alive after the training has ended, and the deadline it
        carries is the same `outer_deadline` a blocking round has.
        """
        flight = self._outer.launch()
        holder = _RoundThread(flight)
        exchange, regions = self._exchange, self._region_exchanges
        peers = list(self._outer_peers)

        def run() -> None:
            try:
                holder.report = self._round_work(flight, exchange, regions, peers, means)
            except BaseException as exc:  # carried to the training thread
                holder.error = exc
            finally:
                holder.finished = time.monotonic()
                holder.done.set()

        holder.thread = threading.Thread(
            target=run, name="ravex-outer-round-%d" % flight.round_number, daemon=True
        )
        self._flight = holder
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
        holder = self._flight
        if holder is None:
            return True
        if not holder.done.is_set():
            if not wait:
                return True
            stalled = time.monotonic()
            holder.done.wait(
                min(60.0, float(self.config.outer_deadline)) if leaving else None
            )
            holder.stalled = time.monotonic() - stalled
            if not holder.done.is_set():
                self._flight = None
                logger.warning(
                    "Outer round %d was still in flight when the training ended; "
                    "this node leaves the run without it.",
                    holder.flight.round_number,
                )
                return False
        if holder.thread is not None:
            holder.thread.join()
        self._flight = None
        if holder.error is not None:
            if leaving:
                logger.warning(
                    "Outer round %d, in flight when the training ended, failed: "
                    "%s. This node leaves the run without it.",
                    holder.flight.round_number, holder.error,
                )
                return False
            self._round_failed(holder.error)
            return False
        self._outer.land(holder.flight)
        self._outer.stalled(holder.stalled)
        report = holder.report
        report["stalled_seconds"] = holder.stalled
        self._spent["comm"] += holder.stalled
        report["trained_seconds"] = holder.flight.trained_seconds
        report["trained_steps"] = holder.flight.steps
        report["landed_after_steps"] = int(self._outer.steps_this_round)
        logger.info(
            "Outer round %d landed %d local step(s) after it was launched; the "
            "training waited %.1fs of its %.1fs for it.",
            report["round"],
            report["landed_after_steps"],
            holder.stalled,
            holder.finished - holder.launched,
        )
        self._round_closed(report, holder.finished - holder.launched)
        return True

    def _round_closed(self, report: Dict[str, Any], seconds: float) -> None:
        """Say where the round's seconds went, chart it, save the state."""
        # The split, not just the total. On loopback this line read "took
        # 0.0s" every time, which is the one number the whole architecture is
        # chosen around and it was never observed - see `close_round` and
        # GPU-117. `network` is what a slower link makes bigger; the rest is
        # the model's size, not the link's speed.
        logger.info(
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
            self._last_region_report = report
            # A round over regions (GPU-143): of the network seconds above,
            # only the gather within this node's region; what the regions
            # cost is said here, apart.
            logger.info(
                "Outer round %d over regions %s: this node in %r, delegate rank %s; "
                "%.1fs between regions (%.1fs of it waiting for another region).",
                report["round"],
                ",".join(report.get("regions") or []) or "-",
                report["region"],
                report.get("delegate"),
                report.get("between_seconds", 0.0),
                report.get("between_wait_seconds", 0.0),
            )
        self._decide_inner_steps(report, seconds)
        self._write_model_series(report, seconds)
        # The round is applied, and this is the state until the next closes.
        self._save_outer_state(self._outer)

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
        loop = self._outer
        exchange = self._exchange
        if not self.config.outer_auto_steps or loop is None or exchange is None:
            return
        if loop.inner_steps is None:
            return
        from ravex._dist.exchange import decide_inner_steps
        from ravex._dist.outer import next_inner_steps, rounds_ceiling

        overlap = bool(self.config.outer_overlap)
        current = int(loop.inner_steps)
        # The run's rounds, when its length is known (GPU-282). From this
        # node's own steps: every node proposes, and every node takes the
        # first proposal on the store, so the ceiling is the same for all.
        max_steps = self.config.max_steps
        ceiling = rounds_ceiling(
            max(0, int(max_steps) - int(self.registry.step_count)) if max_steps else None,
            int(report["round"]) + 1,
            int(self.config.outer_min_rounds),
        )
        proposal = current if ceiling is None else min(current, ceiling)
        if report.get("nodes"):
            proposal = next_inner_steps(
                current,
                trained_seconds=float(report.get("trained_seconds") or 0.0),
                trained_steps=int(report.get("trained_steps") or 0),
                network_seconds=float(seconds),
                overlap=overlap,
                share=self.config.network_share,
                low=self.config.outer_min_inner_steps,
                high=self.config.outer_max_inner_steps,
                ceiling=ceiling,
            )
        try:
            store, scope = self._inner_steps_road(exchange)
            decided = decide_inner_steps(
                store,
                scope,
                int(report["round"]),
                int(exchange.rank),
                proposal,
                time.monotonic() + min(60.0, float(self.config.outer_deadline)),
            )
        except Exception as exc:
            logger.warning(
                "Could not read the H decided after outer round %s (%s: %s); "
                "this node keeps %d inner step(s) per round, and may wait for "
                "its peers until a later round is decided.",
                report.get("round"), type(exc).__name__, exc, current,
            )
            return
        report["inner_steps"] = decided
        loop.set_inner_steps(decided, now=not overlap)
        if decided != current:
            logger.info(
                "Outer rounds go from %d to %d inner step(s) %s: round %d "
                "trained %.1fs and its network took %.1fs, against a target of "
                "%.0f%% of the round waiting.",
                current,
                decided,
                "from the next round" if overlap else "from this round",
                int(report["round"]),
                float(report.get("trained_seconds") or 0.0),
                float(seconds),
                100.0 * self.config.network_share,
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
        shard = self._node_shard()
        if shard is None or shard[0] == 0:
            return exchange.store, exchange.scope_base or exchange.scope
        # shortcut: after a failover, shard 0's job on the new server may hold
        # no incarnation, and then this shard keeps its H with a warning
        # (`_decide_inner_steps`); failover under HSDP is untested.
        address = self._rendezvous_at
        if self._shard_zero_road is None or self._shard_zero_road[0] != address:
            from ravex._dist import rendezvous as _rendezvous
            from ravex._dist.replication import RingLink

            patience = float(self.config.outer_deadline)
            store = _rendezvous.connect(address, self.config.outer_job + ".shard0", timeout=patience)
            # Read, never written: rank 0 of shard 0's job makes it, and a
            # process of another shard that wrote it would start a new life of
            # that job under its peers.
            deadline = time.monotonic() + patience
            while not store.check([RingLink.INCARNATION_KEY]):
                if time.monotonic() >= deadline:
                    raise RuntimeError("shard 0's job has no incarnation on the rendezvous yet")
                time.sleep(0.05)
            self._shard_zero_road = (address, store, store.get(RingLink.INCARNATION_KEY))
        return self._shard_zero_road[1], self._shard_zero_road[2]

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
        if self._metrics is None or self._exchange is None or not report.get("nodes"):
            return
        members = report.get("members") or []
        if not members or int(self._exchange.rank) != min(members):
            return
        try:
            from ravex._metrics import MODEL_RANK, MetricsWriter, Scalar

            round_steps = sum(max(int(s), 0) for s in report.get("steps") or [])
            model_steps = int(report.get("model_steps", getattr(self._outer, "model_steps", 0)))
            if self._model_writer is None:
                self._model_writer = MetricsWriter(
                    self.config.storage.path,
                    MODEL_RANK,
                    model_steps - round_steps,
                    self._metrics.chunk_every,
                    self._metrics_uploader,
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
            prepared.update(self._round_histograms)
            self._model_writer.put(model_steps, time.time(), prepared)
        except Exception as exc:
            # The round is applied; a chart missing a point is the whole cost.
            logger.warning("Could not log outer round %s: %s", report.get("round"), exc)

    def should_stop(self) -> bool:
        """Whether the configured step budget has been spent.

        A resumed script re-runs its own loop bounds from the top — it has no
        idea 3000 of its 5000 steps already happened in a previous process. So
        when ``max_steps`` is set, the dataloaders start returning empty:
        remaining epochs fall through instantly and the script exits on its own
        terms, without Ravex raising anything into user code.
        """
        if not self._enabled or self.config.max_steps is None:
            return False
        return self.registry.step_count >= self.config.max_steps

    def on_dataloader_iter(self, _loader: Any) -> None:
        """Called on ``iter(dataloader)``.

        This is the moment to resume: the model, the optimizer and the loader
        all exist, and no batch has been drawn yet — so the restored dataset
        position and RNG state are applied before they are used.
        """
        if not self._enabled or self._resume_attempted:
            return
        if self.registry.is_empty():
            return  # nothing to restore into yet
        if not self.registry.optimizers:
            # Not yet, as `resume_if_ready` waits: a pass over the loader
            # before the optimizer is built - an evaluation, a warm-up of the
            # data - resumed the model alone, and the optimizer made after it
            # started from nothing under a step counter that said otherwise
            # (GPU-458). The loop's own `iter(loader)` comes back here.
            return
        self._try_resume(defer_rng=True)

    def after_dataloader_iter(self) -> None:
        """Called once the loader's iterator exists.

        Constructing it draws a worker base seed from the global RNG, so the
        restored RNG state is applied here rather than in
        :meth:`on_dataloader_iter` — otherwise the first resumed step would run
        one draw ahead of the run it is meant to continue.
        """
        if self._enabled:
            self.registry.apply_pending_rng()

    def _try_resume(self, defer_rng: bool = False) -> None:
        refused = False
        try:
            self._try_resume_body(defer_rng)
        except NothingToResume:
            refused = True
            raise
        finally:
            # Whatever the resume did or did not do, the step it left is the
            # one this execution's metrics continue from - see
            # `ravex.metrics.read` for why the header has to say so. Except a
            # start that must resume and found nothing: it writes no
            # `run.json`, opens no segment and sends nothing. An empty local
            # store would get a new identity and upload it over the bucket's -
            # the very overwrite `require_resume` is there to prevent.
            # (Not a `return` here: in a `finally` it would swallow the
            # exception the refusal is.)
            if not refused:
                self._open_segment()

    def _open_segment(self) -> None:
        """Open this execution's metrics segment and its ``run.json``."""
        from ravex._ship import combine

        uploader = combine(self._store_uploader(), self._open_shipper())
        self._metrics_uploader = uploader
        self._open_run_record(uploader)
        if self._metrics is not None:
            self._metrics.begin(
                self.registry.step_count,
                lambda: self.registry.step_count,
                uploader,
            )

    def _try_resume_body(self, defer_rng: bool) -> None:
        self._resume_attempted = True
        # The first moment the model, the optimizer and the loader all exist,
        # which is what makes it the first pin: a run shorter than one cadence
        # has no checkpoint to pin at and still owes a final one.
        self.registry.pin_live()
        # Before the `resume` guard: a run that never resumes still deserves to
        # be told its checkpoints are being split, and this is the first point
        # where the process group is up to find out.
        self._announce_storage_topology()
        if not self.config.resume:
            return
        if not self._ensure_backend():
            return
        # Before anything asks what is on disk: a machine that was replaced has
        # nothing of its own. With a bucket the way back is a download; without
        # one it is a peer that has been holding a copy.
        self._restore_from_remote_if_empty()
        self._recover_missing_stores()
        # Bound locally: `_ensure_backend` sets it, but only a local name makes
        # that visible to a type checker, and the package ships `py.typed`.
        resume_manager = self._resume_manager
        if resume_manager is None:  # pragma: no cover - _ensure_backend sets it
            return
        try:
            # Anything the loading machinery does to the optimizer is not
            # training; see the guard in on_step.
            self._restoring = True
            # A fork's first start: this store is empty, and the state comes
            # from the parent's. Every later start finds the child's own
            # checkpoints and takes the ordinary path below.
            if self._fork(defer_rng):
                return
            # Before the ordinary resume, not instead of it: a foreign
            # checkpoint is converted here and the normal path is skipped only
            # when that succeeded. If it did not, the run falls through and
            # `try_resume` says what it finds, which for a directory that is
            # not a Ravex store is "nothing to resume" — the right answer.
            if self._convert_foreign(defer_rng):
                return
            # Taken before the restore overwrites it: what the script says now,
            # for a restart whose parameters somebody changed.
            chosen = self._hyperparameters() if self.config.keep_hyperparameters else None
            resumed = resume_manager.try_resume(
                defer_rng=defer_rng, per_rank=self._per_rank_active()
            )
            self._resume_notice = resume_manager.notice
            if resumed:
                self._announce_resume("resumed from step %d" % self.registry.step_count)
                # What was just loaded is saved already: without this a run
                # stopped before its first step wrote that step again, inside
                # the grace a preemption leaves, and a crash loop spent the
                # retention on copies of one checkpoint (GPU-469).
                self._last_saved_step = self.registry.step_count
            if not resumed and self.config.require_resume:
                raise NothingToResume(
                    "This run must resume (require_resume), and its store %s holds no "
                    "checkpoint%s. It is stopping instead of training from step 0 under "
                    "the same name"
                    % (
                        self.config.storage.path,
                        ", here or in its remote" if self.config.storage.is_remote else "",
                    )
                )
            # A resume somebody asked for is that run carrying on, so a model
            # the checkpoint has no state for stops it, as for a fork: with
            # the step counter restored around fresh weights it would be a new
            # model filed under the old run's history. The platform no longer
            # knows which parameters change the model, so this is the one
            # place that can say it (GPU-497).
            if resumed and (chosen is not None or self.config.require_resume):
                self._require_everything_restored()
            if resumed and chosen is not None:
                self._keep_hyperparameters(chosen)
                logger.info("Resumed with this script's hyperparameters, as keep_hyperparameters asks")
            self._restore_extra_state(resume_manager.restored_extra)
            if resumed:
                saved = resume_manager.backend.metadata_of(self.registry.step_count).get("goodput")
                self._goodput.restore(json.loads(saved) if saved else None)
                self._goodput.count_lost_tail(self.config.storage.path, self.registry.step_count)
        except (ResumeStepMissing, NothingToResume):
            # Not caught here: `resume_step` is a number somebody typed, and
            # "starting from scratch" is the one outcome they did not ask for;
            # nor is it for a run that must resume.
            raise
        except Exception as exc:
            if self.config.fork_from or self.config.keep_hyperparameters or self.config.require_resume:
                # Asked for by name: carry on from *that* checkpoint, with
                # these parameters. When it does not fit - a model of another
                # shape, most often, because a parameter that changes the
                # model was changed - starting from scratch would be a new
                # model filed under the old run's history, which is a corrupt
                # run and not a restart. Stop, and say why.
                raise ResumeRefused(
                    "The checkpoint this run was asked to continue from does not fit it (%s). "
                    "If a parameter that changes the model was changed, start a new run "
                    "from scratch instead" % exc
                ) from exc
            if self.registry.step_count != 0:
                # It failed part of the way in: the step counter is the
                # checkpoint's, and so are the weights restored before the
                # failure, while whatever came after it - the optimizer's
                # moments, the scheduler, the data's position - is this
                # process's fresh one. "From scratch" would be a lie about a
                # run that is neither, and trains on as a third thing under
                # the run's name (GPU-476). Nothing here can undo the half
                # that was loaded, so the run stops.
                raise ResumeRefused(
                    "The resume failed part of the way in (%s): the model is the "
                    "checkpoint's and the rest is not. Stopping instead of training "
                    "on from a state that is neither the checkpoint nor a fresh start" % exc
                ) from exc
            logger.warning("Resume failed (%s) - starting from scratch", exc)
        finally:
            self._restoring = False

    def _fork(self, defer_rng: bool) -> bool:
        """Start this run from another run's checkpoint (GPU-149).

        Only while this run's own store is empty: from its first checkpoint on
        a fork is a run like any other, and resumes from what it wrote. The
        parent's store is opened read-only, with the backend the parent was
        written with, and nothing is written into it except a pin.

        A step the parent does not hold stops the run, for the reason
        ``resume_step`` does: somebody chose that point, and training from
        scratch or from another step is the one thing they did not ask for.
        """
        source = self.config.fork_from
        if not source:
            return False
        backend = self._backend
        if backend is not None and backend.has_checkpoint():
            return False
        if self._per_rank_active():
            raise ValueError(
                "fork_from with sharded_checkpoints: per_rank is not supported yet; "
                "fork from a gathered checkpoint"
            )

        from ravex._resume import ResumeStepMissing
        from ravex._runs import RUN_FILE, read_json

        bucket = _bucket_uri(source)
        staging: Optional[str] = None
        if bucket is not None:
            # A parent in a bucket, written on another machine (GPU-159): a
            # copy of its store comes down beside this run's, is read like a
            # local one, and goes away once the step is in memory.
            staging = tempfile.mkdtemp(prefix=".fork-parent-", dir=_staging_root(self.config.storage.path))
            try:
                parent = self._open_remote_parent(source, bucket, staging)
            except BaseException:
                shutil.rmtree(staging, ignore_errors=True)
                raise
            parent_record = read_json(os.path.join(staging, RUN_FILE)) or {}
        else:
            parent_record = read_json(os.path.join(source, RUN_FILE)) or {}
            parent = self._open_parent_store(source, parent_record)
        try:
            step = self.config.fork_step
            if step is None:
                step = parent.latest_step()
                if step is None:
                    raise ResumeStepMissing(
                        "fork_from=%s holds no checkpoint to fork from" % source, -1, []
                    )
            state = parent.load_step(step)
            if not state:
                raise ResumeStepMissing(
                    "fork_step=%d is not in %s" % (step, source), step, parent.known_steps()
                )
            if staging is not None:
                # A pin lives beside the manifest of the machine that trains
                # the parent, and this copy is not that machine's.
                logger.info(
                    "Step %d of %s is not pinned: the parent is in a bucket, and a pin "
                    "reaches only the machine it is made on. Retention there may take it "
                    "before this run writes a checkpoint of its own",
                    step,
                    source,
                )
            elif not parent.pin(step):
                logger.info(
                    "Step %d of %s could not be pinned (%s backend); retention there may "
                    "take it before this run writes a checkpoint of its own",
                    step,
                    source,
                    parent_record.get("config", {}).get("backend") or "this",
                )
            outer_state, outer_step = self._parent_outer_state(
                staging or source, step, pin=staging is None
            )
        finally:
            if staging is not None:
                # Discarded rather than closed: closing a store with a remote
                # syncs it, and this copy has nothing to give back.
                parent.discard()
                shutil.rmtree(staging, ignore_errors=True)
            else:
                parent.close()

        manager = self._resume_manager
        if manager is None:  # pragma: no cover - _ensure_backend sets it
            return False
        chosen = self._hyperparameters()
        applied = manager._apply(state, defer_rng)
        if applied:
            self._require_everything_restored()
            self._keep_hyperparameters(chosen)
            self._fork_parent = {"run": parent_record.get("run_id"), "step": int(step)}
            manager.restored_outer = outer_state
            manager.restored_outer_step = outer_step
            logger.info(
                "Forked from %s at step %d; this run writes to %s",
                parent_record.get("run_id") or source,
                step,
                self.config.storage.path,
            )
            self._announce_resume(
                "forked from %s at step %d" % (parent_record.get("run_id") or source, step)
            )
        return applied

    #: A scheduler's state that is *progress* - how far along its schedule the
    #: run is - rather than configuration. Everything else in its state dict is
    #: the schedule itself, and that is the script's to choose.
    _SCHEDULE_PROGRESS = frozenset(
        {"last_epoch", "_step_count", "_last_lr", "_get_lr_called_within_step", "_is_initial"}
    )

    def _hyperparameters(self) -> Dict[str, Any]:
        """What this script chose for its optimizers and schedulers, before a
        restore overwrites it with what the checkpoint was written with."""
        groups = [
            [{k: v for k, v in group.items() if k != "params"} for group in optimizer.param_groups]
            for _key, optimizer in self.registry.keyed_optimizers()
        ]
        schedules = []
        for scheduler in self.registry.schedulers:
            try:
                state = dict(scheduler.state_dict())
            except Exception:  # pragma: no cover - a scheduler without one
                state = {}
            schedules.append(
                {k: v for k, v in state.items() if k not in self._SCHEDULE_PROGRESS}
            )
        return {"groups": groups, "schedules": schedules}

    def _keep_hyperparameters(self, chosen: Dict[str, Any]) -> None:
        """Put this script's hyperparameters back after a restore.

        A plain resume restores everything, the learning rate included: it is
        the same run coming back with the same configuration. Two cases are
        not. A fork (GPU-149) - changing the learning rate or the schedule from
        a point of another run is what a fork is usually *for*. And a run
        restarted with parameters somebody changed (``keep_hyperparameters``,
        the platform's "save"). In both, the checkpoint gives the weights, the
        optimizer's state (the moments, the step counts) and how far along the
        schedule the run is; the script gives the hyperparameters and the
        shape of the schedule - a cosine's ``T_max`` included, which a longer
        run changes.

        The learning rate at the restart step is then the script's schedule
        evaluated there, where the scheduler can say it in closed form;
        otherwise it is the script's initial one, and the log says so.
        """
        for (_key, optimizer), groups in zip(self.registry.keyed_optimizers(), chosen["groups"]):
            for live, mine in zip(optimizer.param_groups, groups):
                live.update(mine)
        for scheduler, schedule in zip(self.registry.schedulers, chosen["schedules"]):
            if not schedule:
                continue
            # load_state_dict, not __dict__.update: LambdaLR and MultiplicativeLR
            # keep None for a plain function in their state, and only their own
            # load knows to leave the script's function in place (GPU-487).
            scheduler.load_state_dict(dict(schedule))
            closed = getattr(scheduler, "_get_closed_form_lr", None)
            if closed is None:
                logger.info(
                    "%s has no closed form, so the learning rate restarts from the "
                    "script's own rather than from its schedule at this step",
                    type(scheduler).__name__,
                )
                continue
            try:
                lrs = closed()
            except Exception as exc:  # pragma: no cover - a scheduler's own business
                logger.info("Could not place %s at this step: %s", type(scheduler).__name__, exc)
                continue
            for group, lr in zip(scheduler.optimizer.param_groups, lrs):
                group["lr"] = lr
            scheduler._last_lr = list(lrs)

    def _require_everything_restored(self) -> None:
        """For a restore somebody asked for by name: every model got its state.

        A model of a shape the checkpoint does not have is skipped by the
        restore and keeps its fresh weights, with the step counter restored
        around it. For an ordinary resume that is one warning; for a fork or a
        restart with changed parameters it is a new model filed under an old
        history, and it stops the run.
        """
        missing = getattr(self.registry, "unrestored_models", None) or []
        if missing:
            raise RuntimeError(
                "model(s) %s have no state in that checkpoint: their shape differs from "
                "the one it was written with" % ", ".join(missing)
            )

    def _parent_outer_state(self, root: str, step: int, pin: bool):
        """The outer loop's state a parent saved at or before ``step``, and the
        step it was saved at (GPU-212).

        ``root`` is the parent's store on this machine - its own directory, or
        the copy a bucket parent was brought down into, which brought this
        along with it. A parent that trained on one node never saved one, and
        ``(None, None)`` starts the fork's outer loop from the weights. The
        directory is looked for before anything is opened: opening a store
        makes it, and nothing is written into a parent but a pin.
        """
        import copy

        from ravex._backends import OUTER_STORE, get_backend, outer_store_config

        if not os.path.isdir(os.path.join(root, OUTER_STORE)):
            return None, None
        config = copy.deepcopy(self.config)
        config.storage.type = "local"
        config.storage.path = root
        config.storage.prefix = ""
        config.fork_from = None
        store = None
        try:
            store = get_backend(outer_store_config(config))
            state, saved = self._outer_state_at(store, step)
            if saved is not None and pin and not store.pin(saved):
                logger.info(
                    "The outer loop state %s saved at step %d could not be pinned; "
                    "retention there may take it before this run saves its own",
                    root, saved,
                )
            return state, saved
        except Exception as exc:
            logger.warning(
                "Could not read the outer loop state of %s (%s: %s); the fork's "
                "outer loop starts from the weights, with no momentum",
                root, type(exc).__name__, exc,
            )
            return None, None
        finally:
            if store is not None:
                store.close()

    def _open_parent_store(self, source: str, record: Dict[str, Any]) -> Any:
        """The parent's store, as the backend that wrote it would read it."""
        import copy

        from ravex._backends import get_backend

        written = record.get("config") or {}
        config = copy.deepcopy(self.config)
        config.storage.type = "local"
        config.storage.path = source
        config.backend = written.get("backend") or self.config.backend
        config.fork_from = None
        return get_backend(config)

    def _open_remote_parent(self, source: str, bucket: Tuple[str, str], staging: str) -> Any:
        """The parent's store from a bucket, copied into ``staging`` (GPU-159).

        Reached with this run's own storage settings - endpoint, region,
        credentials - because a platform keeps its runs in one bucket, and a
        run that forks is one of them. Moonclip, and Moonclip only: it is what
        writes to a bucket, and ``get_backend``'s fallback to ``torch_save``
        would open an empty directory and report a parent with no checkpoints.
        """
        import copy

        from ravex._backends import MoonclipBackend
        from ravex._resume import ResumeStepMissing

        config = copy.deepcopy(self.config)
        storage = config.storage
        if not storage.is_remote:
            storage.type = "s3"
        storage.bucket, storage.prefix = bucket
        storage.path = staging
        config.backend = "moonclip"
        config.fork_from = None
        parent = MoonclipBackend(config)
        try:
            if not parent.restore_from_remote():
                raise ResumeStepMissing(
                    "fork_from=%s holds no checkpoint to fork from" % source, -1, []
                )
        except BaseException:
            parent.discard()
            raise
        return parent

    def _convert_foreign(self, defer_rng: bool) -> bool:
        """Restore from a checkpoint another framework wrote, if there is one
        and the config allows it. **Collective when it acts.**

        The work is in :mod:`ravex._interop.resume`, next to the readers whose
        output it consumes; what stays here is the call, so that the attempt
        reads in order alongside the ordinary resume above.
        """
        from ravex._interop.resume import convert_on_resume

        return convert_on_resume(self.config, self.registry, defer_rng)

    def _collect_extra_state(self) -> Optional[dict]:
        """The adapter's own state, or None when there is none to have.

        Runs inside the collective window of `checkpoint`, which is why it does
        not get to fail loudly: an adapter raising here would take the weights
        down with it, and on a sharded run it would take them down on one rank
        while the other seven wrote theirs — a checkpoint that exists in pieces
        is worse than one that does not exist.

        The framework's name travels with the state because a resume has to be
        able to tell "nothing extra was saved" from "something was saved by a
        framework this run is not using".
        """
        adapter = self._adapter
        if adapter is None:
            return None

        try:
            collected = adapter.collect_extra_state()
        except Exception as exc:
            logger.warning(
                "Adapter %s could not collect its framework state (%s: %s) - "
                "the checkpoint is written without it",
                self._framework,
                type(exc).__name__,
                exc,
            )
            return None

        if not collected:
            return None
        return {"framework": self._framework, "state": collected}

    def _restore_extra_state(self, extra: Optional[dict]) -> None:
        """Hand back what `_collect_extra_state` saved, if it is this run's.

        Called once the model, the optimizer, the schedulers and the dataset
        position are back: an adapter restoring loop counters is entitled to
        assume the run around them exists.

        Three things arrive here and only one of them is state to restore. A
        checkpoint written before this seam existed — or by an adapter that
        collects nothing, which is every adapter Ravex ships today — has no
        `extra` at all, and must resume exactly as it always did. A checkpoint
        written under another framework holds state this adapter has no way to
        read, and saying so is more useful than either ignoring it or dying on
        it. Only the third is ours.
        """
        adapter = self._adapter
        if adapter is None or not extra:
            return

        written_by = extra.get("framework")
        if written_by != self._framework:
            logger.warning(
                "This checkpoint carries framework state written under %s and "
                "this run is %s, so it is being skipped. Everything else - "
                "weights, optimizer, RNG, dataset position - resumed normally",
                written_by,
                self._framework,
            )
            return

        try:
            adapter.restore_extra_state(extra.get("state") or {})
        except Exception as exc:
            logger.warning(
                "Adapter %s could not restore its framework state (%s: %s) - "
                "the run continues from the framework's own defaults, with "
                "everything else resumed",
                self._framework,
                type(exc).__name__,
                exc,
            )

    # ─── checkpointing ──────────────────────────────────────────────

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
        if not self._enabled:
            return False

        # Before anything reads the registry, and on every rank: what this
        # checkpoint sees has to still be alive for the final one, which is
        # written after the training function's locals are gone. See
        # `ObjectRegistry.pin_live`.
        if not final:
            self.registry.pin_live()

        # Checked here rather than at activation because at activation there is
        # no model yet to look at. Safe to act on unilaterally despite the rule
        # about one rank switching itself off: this is a property of the
        # DeepSpeed configuration, identical on every rank, so they all reach
        # the same verdict at the same checkpoint and none is left waiting.
        if self.registry.parameters_are_partitioned_away():
            self._disable(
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
        sharded = self.registry.has_sharded_models()
        # Before the rank gate, on every rank and with no peer involved: rank 0
        # alone writes the checkpoint, and its random state is only rank 0's.
        # Each rank keeps its own beside the store for the resume (GPU-548).
        # Not under the outer loop, where every node has a store of its own and
        # resumes on its own clock. Only at a checkpoint and on the way out, not
        # at the saves of a delta window: those come at every step on a rank
        # whose own Moonclip writes nothing, and rewriting the file there
        # halved the run's speed. A rank killed outright resumes at the last
        # checkpoint either way, since it writes nothing on the way out.
        if (
            (final or emergency or self.registry.step_count % self.config.checkpoint_every == 0)
            and self.config.track_rng and get_world_size() > 1
            and not self._per_rank_active() and not self.config.outer_loop
        ):
            from ravex import _rank_rng

            _rank_rng.save(
                self.config.storage.path, get_rank(), self.registry.step_count,
                self.registry.rng_for_checkpoint(),
            )
        if not sharded and not is_main_process():
            return False

        step = self.registry.step_count
        if self._last_saved_step == step and not final:
            return False

        started = time.perf_counter()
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
        if sharded and get_world_size() > 1:
            from ravex._dist.collectives import barrier

            barrier()
            skew_done = time.perf_counter()
            phases["skew"] = skew_done - started
            started = skew_done
        _drain_accelerator()
        collect_started = time.perf_counter()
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
            state = self.registry.collect_state(
                track_rng=self.config.track_rng,
                sharded_layout=self.config.sharded_checkpoints,
            )
            phases["collect"] = time.perf_counter() - collect_started

            # Under its own key on purpose. `models`, `sharded` and `rng` have
            # formats this run's readers understand; a framework's own state is
            # opaque to everything except the adapter that produced it, and
            # mixing it into a tree the reshard walks would make it a shape
            # error waiting for a topology change.
            extra = self._collect_extra_state()
            if extra is not None:
                state["extra"] = extra

            # Under `per_rank` there is nothing on rank 0 to write for the
            # other ranks — each holds its own shard and writes it into its own
            # store. The layout is read back from what was collected rather
            # than from the config: the registry downgrades to a gather when
            # the model cannot be split that way, and then rank 0 is once again
            # the only one holding anything.
            if not self._collected_per_rank(state) and not is_main_process():
                pass  # nothing of its own to write; still answers below
            else:
                backend = self._backend if self._ensure_backend() else None
                if backend is None:
                    ok = False
                else:
                    metadata = {
                        "step": str(step),
                        "framework": self._framework,
                        "world_size": str(get_world_size()),
                    }
                    if self.config.run_id:
                        metadata["run_id"] = self.config.run_id
                    # The goodput sums follow the model, so a resume gets them
                    # as they were at this step; in the metadata, not the
                    # state, because they are timings and the audit's
                    # fingerprint is of the state (GPU-522).
                    metadata["goodput"] = json.dumps(self._goodput.state())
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
                    self._record_audit(backend, step, metadata)
        except Exception as exc:
            logger.error("Checkpoint at step %d failed: %s", step, exc, exc_info=True)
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
        if sharded and get_world_size() > 1:
            ok = all_ranks_agree(ok)
            # Past the verdict every rank of this save is here, whatever it
            # says, so this is where the ranks agree on the saves to come too.
            if not final and self._is_checkpoint_step(step) and self._saves_every_step():
                self._share_cadence()

        if not ok:
            if not self.config.fallback_on_error:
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
            logger.warning(
                "Checkpoint at step %d failed on at least one rank - skipped "
                "on all of them; retrying at the next checkpoint",
                step,
            )
            return False

        self._last_saved_step = step
        # A delta between two checkpoints is a save and nothing else (GPU-209):
        # the replication, the status, the steps reported to a metrics
        # endpoint and the log line belong to the checkpoint, and at every step
        # they would cost the loop and the backend a request each for no
        # reader.
        checkpoint = final or emergency or self._is_checkpoint_step(step)
        replicate_started = time.perf_counter()
        if checkpoint:
            self._replicate_if_due(step)
        # Named, because on a slow link this *is* the handoff. Measured on two
        # machines with a 100 Mbps link between them: 151s of a 186s handoff,
        # absent from this breakdown and therefore absent from the cadence
        # observation below, which sums what this dict names. It stayed silent
        # while the run spent 64% of its wall time stopped here.
        #
        # On one machine the copy goes over loopback and this reads 0.000s.
        # Worth printing anyway: a phase that costs nothing is the fastest way
        # to rule it out.
        phases["replicate"] = time.perf_counter() - replicate_started
        # On every rank, the ones that did not write included: past the
        # verdict above they have all waited for the same handoff, so the
        # number is theirs too — and the rank a SIGTERM lands on is anyone's
        # guess. See `_emergency_is_declined`.
        cost = phases.get("skew", 0.0) + (time.perf_counter() - started)
        self._last_checkpoint_cost = cost
        self._spent["checkpoint"] += cost
        if not wrote:
            return False

        # The breakdown, not just the total: a handoff that costs seconds is
        # seconds the training loop is stopped, and every investigation of one
        # so far has started by re-running the job to find out which phase it
        # was. Two perf_counter calls per phase is a cheap way not to.
        finished = time.perf_counter()
        logger.log(
            logging.INFO if checkpoint else logging.DEBUG,
            "%s at step %d handed off in %.3fs (%s)",
            "Checkpoint" if checkpoint else "Delta",
            step,
            finished - started,
            ", ".join("%s %.3fs" % item for item in phases.items()),
        )
        self._warn_if_cadence_is_expensive(step, started, finished, phases)
        if checkpoint and not self._announced:
            self._announced = True
            self._announce(
                "first checkpoint at step %d, in %s. Run the same command again after a "
                "crash or a stop and it resumes from the newest"
                % (step, self.config.storage.path)
            )
        if checkpoint:
            # Every checkpoint, not every step: it is a small file, and a
            # reader judging whether a run is alive needs the timestamp
            # refreshed on a cadence it can reason about.
            self._record_status("running")
        if self._metrics is not None:
            from ravex._metrics import Scalar

            self.log_metrics({"train/checkpoint_seconds": Scalar(finished - started)}, step)
        return True

    def _record_audit(self, backend: Any, step: int, metadata: dict) -> None:
        """Tell the audit trail a save for ``step`` returned (GPU-93).

        On the rank that wrote, right after the backend took the copy. The
        entry itself comes later — see `ravex._audit.AuditTrail` — so nothing
        here waits for a disk. And nothing here can fail the checkpoint: an
        audit trail that cost a run its weights would have its priorities
        backwards.
        """
        if not self.config.audit_log:
            return
        try:
            if self._audit is None:
                from ravex._audit import AuditTrail

                if hasattr(backend, "fingerprints") and backend.fingerprints is None:
                    backend.fingerprints = {}
                self._audit = AuditTrail(backend.store_root, self.config, backend.fingerprint)
            self._audit.saved(step, metadata)
        except Exception as exc:
            logger.warning(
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
        if not self.config.storage.is_remote or self._backend is None:
            return
        try:
            if self._backend.has_checkpoint():
                return
            if not self._backend.restore_from_remote():
                return
        except Exception as exc:
            raise ResumeRefused(
                "This rank has no store of its own and could not fetch it from the "
                "bucket (%s). Stopping instead of starting from scratch, which would "
                "write over the bucket's history at the first save" % exc
            ) from exc

        logger.info(
            "This rank had no store of its own and fetched one back from remote "
            "storage."
        )

    def _reread_store(self) -> None:
        """Build the backend again over a store that appeared under it.

        The backend read the directory when it was empty and its answer is now
        wrong. Cheap to drop: nothing has trained yet at this point.
        """
        self._backend = None
        self._resume_manager = None
        self._ensure_backend()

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

        if not self._storage_split or not self._per_rank_active():
            return

        rank = get_rank()
        ring = replication_ring(rank, get_world_size(), local_world_size())
        if ring is None:
            return
        send_to, receive_from = ring

        own = per_rank_store_path(self.config, rank)
        held = replica_store_path(self.config, receive_from)
        mine_here = replica_store_path(self.config, rank)

        try:
            needs_mine = rank not in visible_rank_stores(self.config)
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
                logger.info(
                    "This rank had no store of its own and rebuilt one from the "
                    "copy that came back on this machine's disk - nothing had to "
                    "be fetched."
                )
                self._reread_store()
            else:
                logger.warning(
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
        if not self._byte_transport_ok:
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
                group=self._byte_group,
                link=self._replication_link(send_to, receive_from),
                # The copy travels to the rank it belongs to, so this round
                # runs against the ring. On the socket road that cannot be read
                # off the rank numbers - on two ranks the successor and the
                # predecessor are the same peer - so it is said here.
                forward=False,
            )
        except Exception as exc:
            logger.warning("Recovering this rank's store from a copy failed: %s", exc)
            return

        if do_receive and ok:
            # The copy has come home, so this directory is now this rank's own
            # store and not a copy of anybody's. `StoreWriter` marked it whole
            # on the way in, which was the right thing to do while the bytes
            # were still arriving and the wrong thing to leave behind. Removing
            # it here is what `promote_copy` does at the end of the local road.
            unmark_replica(own)
            logger.info(
                "This rank had no store of its own and took one back from rank "
                "%d, where a copy had been kept.",
                send_to,
            )
            self._reread_store()
        elif do_receive:
            logger.warning(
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
        if self.config.replication_transport == "collectives":
            return None
        if self._ring_link is False:
            return None
        if self._ring_link is not None:
            return self._ring_link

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
            if self.config.replication_transport == "sockets":
                logger.warning(
                    "replication_transport=sockets, but there is no rendezvous "
                    "store to advertise addresses on - falling back to the "
                    "collectives for this run"
                )
            self._ring_link = False
            return None

        link = RingLink.connect(get_rank(), send_to, receive_from, store)
        # The road is the ring's, not each rank's (GPU-618): a rank that could
        # not connect would wait in `dist.recv` for a neighbour still on its
        # socket, for the process group's whole timeout, every interval.
        from ravex._dist.collectives import all_ranks_agree

        if not all_ranks_agree(link is not None):
            if link is not None:
                link.close()
                logger.warning(
                    "Replication: a rank of the ring could not open its sockets, so "
                    "every rank uses the collectives for this run"
                )
            link = None
        self._ring_link = link if link is not None else False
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

        if not self._replication_due(step):
            return

        ring = replication_ring(
            get_rank(), get_world_size(), local_world_size()
        )
        if ring is None:
            return
        send_to, receive_from = ring

        source = per_rank_store_path(self.config, get_rank())
        destination = replica_store_path(self.config, receive_from)

        # Before anything this rank alone can fail at: building the link is
        # agreed by every rank, and one that skipped it would hold the others.
        link = self._replication_link(send_to, receive_from)
        ok = True
        try:
            # The copy has to stand on its own once it lands. See
            # `CheckpointBackend.consolidate`.
            if self._backend is not None:
                self._backend.consolidate()
            ok = exchange_stores(
                source,
                destination,
                send_to,
                receive_from,
                group=self._byte_group,
                link=link,
            )
        except Exception as exc:
            logger.warning("Replication at step %d failed here: %s", step, exc)
            ok = False

        # One rank short and nobody has a recovery point at this step.
        if not all_ranks_agree(ok):
            logger.warning(
                "Replication at step %d did not complete on every rank - this "
                "step is not a recovery point. Training continues; the "
                "previous replicated step still stands.",
                step,
            )
            return

        logger.info(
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

        if self.config.replicate_every <= 0 or not self._storage_split:
            return False
        if not self._byte_transport_ok:
            # Said once at activation rather than once per checkpoint.
            return False
        if not self._per_rank_active():
            return False
        if get_world_size() <= max(local_world_size(), 1):
            return False

        taken = step // max(self.config.checkpoint_every, 1)
        return taken % self.config.replicate_every == 0

    def _announce(self, message: str) -> None:
        """One line on stderr, whatever the log level, on rank 0 (GPU-308).

        For the two moments somebody running a script wants to see without
        asking: that a restart came back where it stopped, and that the run
        is being kept at all. The log is for everything else, and without a
        log file it shows only warnings, which neither of these is.
        ``announce: false`` turns them off; nothing is sent anywhere.
        """
        if not self.config.announce or get_rank() != 0:
            return
        try:
            sys.stderr.write("ravex: %s\n" % message)
            sys.stderr.flush()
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
        self._announced = True
        if self.config.max_steps is not None:
            until = "it stops at step %d (max_steps)" % self.config.max_steps
        else:
            until = (
                "no max_steps is set, so the script's own loop decides how many more steps "
                "it trains, counting from its start"
            )
        self._announce("%s in %s; %s" % (what, self.config.storage.path, until))

    def announce_stopped(self) -> None:
        """Say where a run stopped with Ctrl-C can be taken up again.

        Called after the teardown, so the final checkpoint is written. The
        ``KeyboardInterrupt`` goes on to print its traceback, which a new user
        reads as a crash; this line, just above it, says it was not and what
        to do next (GPU-367)."""
        step = self._last_saved_step
        if step is None:
            self._announce("stopped before the first checkpoint; the same command starts over")
            return
        self._announce(
            "stopped; step %d is saved in %s, and the same command resumes from it"
            % (step, self.config.storage.path)
        )

    #: Fraction of wall time going into checkpoint handoff above which the
    #: cadence is worth mentioning. A fifth is the point where a reader would
    #: rather have been told: below it the cost reads as overhead, above it as
    #: a choice.
    _CADENCE_WARN_FRACTION = 0.2

    #: Not before this many steps after this process's first handoff: the
    #: first handoffs pay for warming up (the first full, the writer starting,
    #: allocations), and a ratio taken there said "37% of wall time" at step
    #: 12 of a run that settled far below it. Counted from this process's
    #: start and not from step 0, because a resumed run warms up again: the
    #: README's quickstart, resumed at step 600, warned at step 602 (GPU-367).
    _CADENCE_WARN_AFTER_STEP = 50

    #: The ratio is taken over the last this many handoffs, not one: a single
    #: interval where the writer pushed back read as the run's cost, and the
    #: quickstart, whose handoff averages 4 ms, warned of "79% of wall time"
    #: on a 12 ms one (GPU-367).
    _CADENCE_WINDOW = 20

    #: Nor for a handoff shorter than this, in seconds. A model small enough
    #: to step in a millisecond spends a large share of nothing on its
    #: checkpoints, and a warning about it only frightens. 10 ms was not
    #: enough: the README's quickstart on Windows hands off in 11 ms per 12 ms
    #: step and warned "88% of wall time" to the first thing a new user runs
    #: (GPU-448). The runs this is for hand off in hundreds of milliseconds or
    #: seconds (a third of wall time on a 1.5B model, above), far above 50 ms.
    _CADENCE_WARN_MIN_COST = 0.05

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
        previous = self._last_checkpoint_end
        self._last_checkpoint_end = finished
        if self._cadence_first_step is None:
            self._cadence_first_step = step
        if previous is None or self._cadence_warned:
            return
        if step - self._cadence_first_step < self._CADENCE_WARN_AFTER_STEP:
            return

        excluded = {"drain", "backpressure"} if self._saves_every_step() else {"drain"}
        self._cadence_samples.append(
            (sum(v for k, v in phases.items() if k not in excluded), finished - previous)
        )
        count = len(self._cadence_samples)
        cost = sum(sample[0] for sample in self._cadence_samples) / count
        interval = sum(sample[1] for sample in self._cadence_samples) / count
        if cost < self._CADENCE_WARN_MIN_COST:
            return
        if interval <= 0 or cost / interval < self._CADENCE_WARN_FRACTION:
            return

        self._cadence_warned = True
        if self._saves_every_step():
            # `checkpoint_every` is not the lever here: it moves the syncs, and
            # the cost is the copy of the state, which Moonclip already counts
            # in choosing how often to save.
            logger.warning(
                "The saves between checkpoints are costing %.0f%% of wall time: "
                "%s of handoff per %s between saves, at step %d. The run will "
                "still complete. What a save costs the loop is the copy of the "
                "state; save_dtype for the optimizer state halves it, and "
                "delta: false goes back to a full save every checkpoint_every.",
                100 * cost / interval,
                _duration(cost),
                _duration(interval),
                step,
            )
            return
        logger.warning(
            "checkpoint_every=%d is costing %.0f%% of wall time: %s of "
            "handoff per %s between checkpoints, at step %d. The run will "
            "still complete and checkpoints are still durable - it is just "
            "spending that share on them. Raising checkpoint_every reduces it "
            "proportionally; the trade is how much progress a crash costs.",
            self.config.checkpoint_every,
            100 * cost / interval,
            _duration(cost),
            _duration(interval),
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
        if self._backend is not None:
            try:
                self._backend.flush()
            except Exception as exc:
                logger.warning("Flush failed: %s", exc)

    # ─── shutdown ───────────────────────────────────────────────────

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
        if not self.config.handle_sigterm or os.name == "nt":
            return
        if threading.current_thread() is not threading.main_thread():
            return
        try:
            existing = signal.getsignal(signal.SIGTERM)
            if existing is not signal.SIG_DFL:
                # A warning, not a debug line (GPU-366): the run then does not
                # save on a stop, which is what a launcher's SIGTERM is for,
                # and nothing else would say so.
                logger.warning(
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
                self._emergency_requested = True

            signal.signal(signal.SIGTERM, handler)
            self._sigterm_handler = handler
        except (ValueError, OSError) as exc:  # pragma: no cover - platform dependent
            logger.debug("Could not install SIGTERM handler: %s", exc)

    def _remove_signal_handler(self) -> None:
        """Give SIGTERM back to the default once the run is over (GPU-294).

        Left installed, the handler outlived the run: after `train_loop`
        returned, SIGTERM set a flag on a runtime nobody read any more and the
        process could no longer be stopped with it. And the next `train_loop`
        in the same process found the signal already claimed and installed
        nothing. Only our own handler is removed; one the script installed
        since then is the script's.
        """
        handler = getattr(self, "_sigterm_handler", None)
        if handler is None:
            return
        self._sigterm_handler = None
        try:
            if signal.getsignal(signal.SIGTERM) is handler:
                signal.signal(signal.SIGTERM, signal.SIG_DFL)
        except (ValueError, OSError) as exc:  # pragma: no cover - not the main thread
            logger.debug("Could not remove the SIGTERM handler: %s", exc)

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
        if self._emergency_active is None:
            from ravex._dist.collectives import spans_several_machines

            self._emergency_active = bool(
                self.config.handle_sigterm
                and self.config.emergency_coordination
                and self.registry.has_sharded_models()
                and spans_several_machines()
            )
        return self._emergency_active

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
        if self._emergency_store is False:
            return None
        if self._emergency_store is not None:
            return self._emergency_store

        wanted = str(self.config.emergency_transport)
        if wanted == "collectives":
            self._emergency_store = False
            return None

        from ravex._dist.agreement import rendezvous_store

        store = rendezvous_store()
        if store is None:
            if wanted == "store":
                logger.warning(
                    "emergency_transport=store, but there is no rendezvous "
                    "store to announce on. Falling back to the detection "
                    "collective, which is what this channel did before "
                    "GPU-111 and is not a degraded mode."
                )
            self._emergency_store = False
            return None
        self._emergency_store = store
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
        if self._emergency_settled:
            return False

        if self._emergency_round is None:
            from ravex._dist.agreement import announce_emergency, announced_emergency

            store = self._emergency_store_road()
            cadence = self.config.emergency_check_every
            if self._emergency_requested:
                self._emergency_round = announce_emergency(
                    store, self.registry.step_count, cadence
                )
            else:
                self._emergency_round = announced_emergency(store)
            if self._emergency_round is None:
                return False

            if self._emergency_round < self.registry.step_count:
                # Read too late to attend. Said as a warning rather than
                # swallowed: this rank is about to *not* take part in a save
                # the others are attempting, and a silent non-participation is
                # the failure that looks like nothing happening.
                self._emergency_settled = True
                logger.warning(
                    "An emergency checkpoint was announced for step %d and "
                    "this rank only read the announcement at step %d. Too "
                    "late to join it: no coordinated save here, and the last "
                    "periodic checkpoint stands.",
                    self._emergency_round,
                    self.registry.step_count,
                )
                return False

            logger.warning(
                "SIGTERM reported on this job: every rank saves together at "
                "step %d, and this rank is at %d.",
                self._emergency_round,
                self.registry.step_count,
            )

        if self.registry.step_count < self._emergency_round:
            return False

        # The announced step, reached once. Settled before the collective
        # rather than after it, because "we tried and it timed out" and "we
        # tried and it worked" are the same answer to the question of whether
        # to try again: no. Retrying would be a second rendezvous that nobody
        # announced and that the ranks which already saved are not attending.
        self._emergency_settled = True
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
        if self._emergency_group is None:
            from ravex._dist.collectives import emergency_group, emergency_partition

            # Asked unconditionally, by every rank, before the `new_group`
            # below — both are collective and a rank that skipped either would
            # leave the others inside one. `emergency_partition` is given None
            # rather than skipped when this rank somehow has no sharded model,
            # because the gather inside it is what makes every rank reach the
            # same verdict, and a rank that did not join it cannot.
            models = [model for _name, model, _owners in self.registry.sharded_groups()]
            partition = emergency_partition(models[0] if models else None)
            if partition is not None:
                logger.info(
                    "SIGTERM detection runs per machine: %d group(s) of "
                    "%s rank(s). The save it coordinates is collective on the "
                    "model's group, which does not leave this machine, so "
                    "neither does this (GPU-125).",
                    len(partition),
                    "/".join(str(len(members)) for members in partition),
                )
            usable, self._emergency_group = emergency_group(
                self.config.emergency_timeout, partition
            )
            if not usable:
                # Asked once and remembered, the same as a failed byte
                # transport: retrying every cadence would just repeat the
                # same failure and the same log line for the rest of the run.
                self._emergency_active = False
                return

        if self._emergency_requested and self._emergency_is_declined():
            # Out without joining anything: not the announcement, not the
            # detection collective. A "no" posted to the collective would be
            # outvoted by any other preempted rank's "yes", and the survivors
            # would enter a sharded save this rank never joins — a hang on the
            # default group's timeout. Absent, it is a missing participant in
            # a round on the short-timeout group, which fails in seconds and
            # is read as "no emergency" by everyone.
            self._exit_preempted()
            return

        if self._emergency_store_road() is not None:
            # The cheap half. On every step of every run that is not being
            # preempted this is one `check` on a key that is not there, and
            # the function below returns False without any rank having waited
            # for any other. The collective under it is reached once per run.
            if not self._emergency_round_has_come():
                return

        try:
            from ravex._dist.collectives import emergency_signalled

            signalled = emergency_signalled(
                self._emergency_requested, self._emergency_group
            )
        except Exception as exc:
            logger.warning(
                "Emergency-signal check failed (%s) - continuing without a "
                "coordinated preemption checkpoint this round.",
                exc,
            )
            return

        if not signalled:
            return

        logger.warning(
            "SIGTERM reported by at least one rank - attempting a "
            "coordinated emergency checkpoint across %d ranks. SIGTERM "
            "gives ~10s and this is not guaranteed to land in time.",
            get_world_size(),
        )
        wrote = self.checkpoint(final=True, emergency=True)
        # `checkpoint()` answers "did *this* rank write", which under `gather`
        # is False on every rank but 0 even when the save worked. The step
        # recorded after the verdict every rank shares is the answer to "did
        # the save happen", which is the question this line is asked.
        saved = getattr(self, "_last_saved_step", None) == self.registry.step_count
        logger.warning(
            "Emergency checkpoint %s at step %d.",
            "written" if wrote else ("written by another rank" if saved else "did not complete"),
            self.registry.step_count,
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
        if self._emergency_requested:
            self._exit_preempted()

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
        if self._emergency_declined is not None:
            return self._emergency_declined

        cost = self._last_checkpoint_cost
        notice = self.config.preemption_notice
        declined = notice is not None and cost is not None and cost > notice

        if cost is None:
            logger.warning(
                "SIGTERM on this rank before any checkpoint was timed: no "
                "estimate of what the coordinated save costs, attempting it."
            )
        elif declined and notice is not None:
            logger.warning(
                "SIGTERM on this rank. The last checkpoint took %ss and "
                "preemption_notice is %ss, so a coordinated save would be "
                "killed before it landed: not attempting it. Flushing the "
                "checkpoint of step %s and exiting; the others time out of the "
                "emergency round in emergency_timeout=%ds and keep that one.",
                _seconds(cost),
                _seconds(notice),
                getattr(self, "_last_saved_step", None),
                self.config.emergency_timeout,
            )
        else:
            logger.warning(
                "SIGTERM on this rank. The last checkpoint took %ss%s; "
                "attempting the coordinated save.",
                _seconds(cost),
                " against a notice of %ss" % _seconds(notice) if notice is not None else
                " (preemption_notice unset, so this is not checked)",
            )

        self._emergency_declined = declined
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
        self._flush_before_dying()
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        os.kill(os.getpid(), signal.SIGTERM)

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
        backend = getattr(self, "_backend", None)
        if backend is None:  # pragma: no cover - no backend, nothing pending
            return

        started = time.time()
        try:
            backend.flush()
        except Exception as exc:
            logger.warning(
                "The emergency checkpoint could not be flushed to disk (%s). "
                "This rank is being preempted and its shard for this step may "
                "be incomplete; with per-rank checkpoints that means the whole "
                "step is unusable and the resume falls back to the previous "
                "one.",
                exc,
            )
            return

        logger.warning(
            "Pending checkpoint writes flushed to disk in %.2fs before exiting.",
            time.time() - started,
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
        if not self.registry.has_sharded_models():
            return True
        logger.info(
            "Skipping the final checkpoint: the model is sharded and a gather "
            "at shutdown can hang. Last periodic checkpoint stands at step %s.",
            self._last_saved_step,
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
        if self._backend is None or not is_main_process():
            return False
        self._backend.flush()
        return self._last_saved_step in self._backend.delta_steps()

    def shutdown(self) -> None:
        """Final checkpoint plus flush. Safe to call more than once."""
        with self._lock:
            if self._shutdown_done or not self._enabled:
                return
            self._shutdown_done = True

        try:
            if self._round_due and self.exit_state == "finished":
                # The last step made a round due, and no iteration followed
                # for its forward to close it (GPU-276): the function returning
                # is that iteration's top - the scheduler has stepped, nothing
                # is in flight. Every node that finished got here with the same
                # round due, so they close it together; left open, the run's
                # nodes would end on different models. Not on a failure, which
                # is no moment to spend minutes of network for peers.
                self._round_due = False
                self._close_outer_round()
            if self._flight is not None:
                # Before the final checkpoint, so the weights it holds have
                # the last round in them; and before the exchange lingers, so
                # what it waits on is the peers taking this node's last report.
                self._land_round(wait=True, leaving=True)
            if (
                self.config.checkpoint_on_exit
                and self._outer_refused is None
                and self.registry.step_count > 0
                and self._final_checkpoint_is_safe()
                and (
                    self.registry.step_count != self._last_saved_step
                    or self._last_save_is_a_delta()
                )
            ):
                if self.registry.is_empty():
                    # Written anyway, this would be the newest checkpoint and
                    # hold no weights: the next run resumes onto initial
                    # weights at a step that says the training was done.
                    logger.warning(
                        "No final checkpoint at step %d: nothing it would save "
                        "is alive any more. The last periodic checkpoint "
                        "(step %s) stays the one a resume uses",
                        self.registry.step_count,
                        self._last_saved_step,
                    )
                else:
                    self.checkpoint(final=True)
            self.registry.release_pins()
            self._record_status(self.exit_state)
            if self._metrics is not None:
                # After the final checkpoint, whose duration is a metric, and
                # before the backend closes: closing is what writes the last
                # chunk and queues it, and the backend's own close is the last
                # sync that can carry it.
                if self._model_writer is not None:
                    self._model_writer.close()
                    self._model_writer = None
                self._metrics.close(self.registry.step_count)
                self._metrics = None
            # Before the backend closes: the listing thread reads it.
            self._stop_listing()
            if self._backend is not None:
                self._backend.close()
            if self._outer_store is not None:
                # Its last write, and with a bucket its last sync.
                try:
                    self._outer_store.close()
                except Exception as exc:
                    logger.warning("Could not close the outer loop's state store: %s", exc)
                self._outer_store = None
            if self._shipper is not None:
                # After the backend closed, so the final checkpoint is in the
                # list; then whatever is still queued gets a last chance.
                self._ship_checkpoints()
                self._shipper.close()
                self._shipper = None
            if self._audit is not None:
                # After the backend closed: every write it had queued is on
                # disk now, so the last pending entries can be written.
                self._audit.close()
                self._audit = None
            if self._ring_link:
                self._ring_link.close()
                self._ring_link = None
            if self._exchange is not None:
                # Lingering, because leaving is not free: a node that shuts its
                # listener the moment it is done takes its last report with it,
                # and the peer still fetching it closes that round one
                # contributor short - see `DeltaExchange.close`.
                self._exchange.close(
                    linger=min(60.0, float(self.config.outer_deadline)),
                    # Over regions no round goes through this one - it
                    # serves joins - so there is no last report to wait on.
                    expect=None if self._region_exchanges else self._outer_peers,
                )
                self._exchange = None
            self._close_region_exchanges(min(60.0, float(self.config.outer_deadline)))
            if self.store_for_joins is not None and self._outer is not None:
                # Done for good: said on the rendezvous, so a node still trying
                # to join learns there is nobody left to take it in rather than
                # waiting out its deadline on a run that has ended (GPU-186).
                try:
                    from ravex._dist.membership import leave

                    leave(self.store_for_joins, int(self._outer.node), self._outer.round_number)
                except Exception as exc:
                    logger.debug("Could not say this node has left: %s", exc)
            if self.store_for_joins is not None:
                try:
                    from ravex._dist import rendezvous

                    rendezvous.close_forwarders()
                except Exception as exc:
                    logger.debug("Could not close rendezvous forwarders: %s", exc)
            logger.info("Ravex shutdown complete at step %d", self.registry.step_count)
        except Exception as exc:
            logger.warning("Shutdown error: %s", exc)
        finally:
            # Last, not first: a second SIGTERM during the final checkpoint
            # above should still find the flag, not kill a write half done.
            self._remove_signal_handler()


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
        self.launched = time.monotonic()
        self.finished = self.launched
        #: How long the training waited for it; zero if it was back in time.
        self.stalled = 0.0


# ─── process-wide instance ──────────────────────────────────────────

_runtime: Optional[RavexRuntime] = None
_runtime_lock = threading.Lock()


def get_runtime(create: bool = True) -> Optional[RavexRuntime]:
    """Return the process runtime, building it on first use."""
    global _runtime
    if _runtime is None and create:
        with _runtime_lock:
            if _runtime is None:
                _runtime = RavexRuntime()
    return _runtime


def reset_runtime() -> None:
    """Tear the runtime down. For tests; not part of the public API."""
    global _runtime
    with _runtime_lock:
        if _runtime is not None:
            # A model that outlives the run, evaluated after it, must not call
            # into a runtime that is gone.
            _runtime.unwatch_iterations()
            if _runtime._patches is not None:
                _runtime._patches.uninstall()
            try:
                if _runtime._backend is not None:
                    _runtime._backend.close()
            except Exception:
                pass
            try:
                if _runtime._model_writer is not None:
                    _runtime._model_writer.close()
                    _runtime._model_writer = None
                if _runtime._metrics is not None:
                    _runtime._metrics.close(_runtime.registry.step_count)
                    _runtime._metrics = None
            except Exception:
                pass
            if "ravex._dist.rendezvous" in sys.modules:
                try:
                    sys.modules["ravex._dist.rendezvous"].close_forwarders()
                except Exception:
                    pass
            import torch

            if hasattr(torch.nn.Module, "_ravex_patched"):
                delattr(torch.nn.Module, "_ravex_patched")
        _runtime = None


def _autocast_dtype(torch: Any, device: str) -> Any:
    """The dtype autocast computes in on ``device`` now, or None when it is off."""
    try:
        if not torch.is_autocast_enabled(device):
            return None
        return torch.get_autocast_dtype(device)
    except TypeError:
        # torch before 2.4 takes no device and has a getter per device type.
        if device == "cuda" and torch.is_autocast_enabled():
            return torch.get_autocast_gpu_dtype()
        return None
    except Exception:
        return None


def _compiled(module: Any) -> bool:
    """Whether ``module`` runs as a compiled graph: wrapped by ``torch.compile``, or compiled in place."""
    return getattr(module, "_orig_mod", None) is not None or getattr(module, "_compiled_call_impl", None) is not None
