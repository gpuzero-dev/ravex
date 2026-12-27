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
import signal  # noqa: F401 - re-exported for controllers
import sys
import shutil
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from ravex._backends import get_backend
from ravex._config import RavexConfig
from ravex._dist.collectives import (
    all_ranks_agree,  # noqa: F401 - re-exported for controllers and test patches
    get_rank,
    get_world_size,
    is_main_process,  # noqa: F401 - re-exported for controllers and test patches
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
    _oom_state: Any = None
    _force_resume: bool = False
    _suppress_exit_checkpoint: bool = False


    @property
    def preemption(self):
        ctrl = self.__dict__.get("_preemption_ctrl")
        if ctrl is None:
            from ravex._preemption import PreemptionController
            ctrl = PreemptionController(self)
            self.__dict__["_preemption_ctrl"] = ctrl
        return ctrl

    @property
    def telemetry(self):
        ctrl = self.__dict__.get("_telemetry_ctrl")
        if ctrl is None:
            from ravex._telemetry import TelemetryController
            ctrl = TelemetryController(self)
            self.__dict__["_telemetry_ctrl"] = ctrl
        return ctrl

    @property
    def checkpoints(self):
        ctrl = self.__dict__.get("_checkpoint_ctrl")
        if ctrl is None:
            from ravex._checkpoint_coordinator import CheckpointCoordinator
            ctrl = CheckpointCoordinator(self)
            self.__dict__["_checkpoint_ctrl"] = ctrl
        return ctrl

    @property
    def outer_ctrl(self):
        ctrl = self.__dict__.get("_outer_ctrl")
        if ctrl is None:
            from ravex._outer_controller import OuterLoopController
            ctrl = OuterLoopController(self)
            self.__dict__["_outer_ctrl"] = ctrl
        return ctrl

    @property
    def oom(self):
        ctrl = self.__dict__.get("_oom_ctrl")
        if ctrl is None:
            from ravex._oom import OOMRecoveryController
            ctrl = OOMRecoveryController(self)
            self.__dict__["_oom_ctrl"] = ctrl
        return ctrl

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
        self._elastic: bool = False
        self._in_memory_state: Optional[Dict[str, Any]] = None
        self._oom_state: Any = None
        self._force_resume: bool = False
        self._suppress_exit_checkpoint: bool = False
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
        #: Where `ravex.log` goes (GPU-147). None with `metrics: false`.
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
        self._pending_contamination: Optional[Dict[str, Any]] = None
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
            if self.config.oom_recovery:
                from ravex._oom import configure_cuda_allocator

                configure_cuda_allocator()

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
            in_memory = self._in_memory_state
            self._in_memory_state = None
            self._resume_manager = ResumeManager(
                self._backend, self.registry, self.config, in_memory_state=in_memory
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

        if self.config.oom_recovery:
            self.oom.note_step_mutated()
            self.oom.check_startup_headroom()
            self.oom.check_peer_oom()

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
        return self.preemption._stop_if_preempted()

    def _saves_every_step(self) -> bool:
        return self.checkpoints._saves_every_step()

    def _save_due(self, step: int) -> bool:
        return self.checkpoints._save_due(step)

    def _saves_together(self) -> bool:
        return self.checkpoints._saves_together()

    def _follow_rank_zero(self, step: int) -> bool:
        return self.checkpoints._follow_rank_zero(step)

    def _share_cadence(self) -> None:
        return self.checkpoints._share_cadence()

    def _is_checkpoint_step(self, step: int) -> bool:
        return self.checkpoints._is_checkpoint_step(step)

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
        if self.config.oom_recovery:
            self.oom.check_peer_oom()
        if self._iteration_armed:
            self.on_batch_boundary()
        if self.config.oom_recovery and getattr(module, "training", False):
            self.oom.enter_phase("forward")
        if self._metrics is not None and getattr(module, "training", False):
            self._count_tokens(args, kwargs)

    def _count_tokens(self, args: Any, kwargs: Any) -> None:
        return self.telemetry._count_tokens(args, kwargs)

    def _watch_activations(self, model: Any) -> None:
        return self.telemetry._watch_activations(model)

    def _activation_hook(self, key: str) -> Any:
        return self.telemetry._activation_hook(key)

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
        if self.checkpoints._ranks_record_own_rng() or (
            self.config.track_rng and self.registry.dataloaders
        ):
            self.registry.keep_rng_at_top()
        if self._checkpoint_due:
            self._checkpoint_due = False
            self.checkpoint()
        # Last, so a checkpoint that was due anyway is the one the teardown
        # finds already written: the stop costs no second save of this step.
        self._stop_if_preempted()

    # ─── metrics, GPU-147 ───────────────────────────────────────────────

    def log_metrics(self, values: Dict[str, Any], step: Optional[int] = None) -> None:
        return self.telemetry.log_metrics(values, step)

    def _open_run_record(self, uploader: Any) -> None:
        return self.telemetry._open_run_record(uploader)

    def _status_extra(self) -> Optional[Dict[str, Any]]:
        return self.telemetry._status_extra()

    def _record_status(self, state: str) -> None:
        return self.telemetry._record_status(state)

    def _open_shipper(self) -> Any:
        return self.telemetry._open_shipper()

    #: How often the backend's checkpoint list is brought up to date between
    #: checkpoints (GPU-504). A class attribute so a test can shorten it.
    LIST_EVERY_SECONDS = 30.0

    def _keep_listing(self, stop: threading.Event) -> None:
        return self.telemetry._keep_listing(stop)

    def _stop_listing(self) -> None:
        return self.telemetry._stop_listing()

    def _ship_checkpoints(self) -> None:
        return self.telemetry._ship_checkpoints()

    def _upload_store_file(self, name: str) -> None:
        return self.telemetry._upload_store_file(name)

    def _store_uploader(self) -> Any:
        return self.telemetry._store_uploader()

    def _check_contamination(self, ids: Any) -> None:
        return self.telemetry._check_contamination(ids)

    def waited_for_data(self, seconds: float) -> None:
        return self.telemetry.waited_for_data(seconds)

    def _log_step_metrics(self, optimizer: Any) -> None:
        return self.telemetry._log_step_metrics(optimizer)

    def _model_flops(self) -> Any:
        return self.telemetry._model_flops()

    def note_grad_norm(self, norm: Any) -> None:
        return self.telemetry.note_grad_norm(norm)

    def _log_training_metrics(self, optimizer: Any) -> None:
        return self.telemetry._log_training_metrics(optimizer)

    def _training_metrics_applies(self) -> bool:
        return self.telemetry._training_metrics_applies()

    def _charted(self, optimizer: Any) -> List[Tuple[str, Any]]:
        return self.telemetry._charted(optimizer)

    def before_step(self, optimizer: Any) -> None:
        if self.config.oom_recovery:
            self.oom.check_peer_oom()
            self.oom.enter_phase("optimizer_step")
        return self.telemetry.before_step(optimizer)

    # ─── the outer loop, GPU-113 ────────────────────────────────────────

    def _outer_loop(self):
        return self.outer_ctrl._outer_loop()

    def _knows_its_run(self) -> bool:
        from ravex._outer_controller import OuterLoopController

        ctrl = self.outer_ctrl if isinstance(self, RavexRuntime) else OuterLoopController(self)
        return ctrl._knows_its_run()

    def _node_shard(self) -> Optional[Tuple[int, int]]:
        return self.outer_ctrl._node_shard()

    def _shard_suffix(self) -> str:
        return self.outer_ctrl._shard_suffix()

    def _outer_job(self) -> str:
        return self.outer_ctrl._outer_job()

    def _outer_root(self) -> Optional[str]:
        return self.outer_ctrl._outer_root()

    def _check_node_shards(self) -> None:
        return self.outer_ctrl._check_node_shards()

    def _build_outer_loop(self):
        return self.outer_ctrl._build_outer_loop()

    def _outer_store_backend(self):
        return self.outer_ctrl._outer_store_backend()

    def _save_outer_state(self, loop) -> None:
        return self.outer_ctrl._save_outer_state(loop)

    @staticmethod
    def _outer_state_at(store, step: int):
        from ravex._outer_controller import OuterLoopController

        return OuterLoopController._outer_state_at(store, step)

    def _load_resumed_outer(self, loop) -> None:
        return self.outer_ctrl._load_resumed_outer(loop)

    def _say_who_is_unreachable(self, exchange, peers) -> None:
        from ravex._outer_controller import OuterLoopController

        ctrl = self.outer_ctrl if isinstance(self, RavexRuntime) else OuterLoopController(self)
        return ctrl._say_who_is_unreachable(exchange, peers)

    def _open_exchange(self, rank, store, root):
        return self.outer_ctrl._open_exchange(rank, store, root)

    def _open_region_exchanges(self, rank, store, root, main) -> Optional[Dict[str, Any]]:
        return self.outer_ctrl._open_region_exchanges(rank, store, root, main)

    def _close_region_exchanges(self, linger: float) -> None:
        return self.outer_ctrl._close_region_exchanges(linger)

    def _leave_and_rejoin(self, cause: Exception, linger: bool = True) -> None:
        return self.outer_ctrl._leave_and_rejoin(cause, linger)

    def _rounds_base(self) -> str:
        return self.outer_ctrl._rounds_base()

    def _round_root(self, node: int) -> str:
        return self.outer_ctrl._round_root(node)

    def _rendezvous_lost(self) -> bool:
        return self.outer_ctrl._rendezvous_lost()

    def _fail_over(self, cause: Exception) -> None:
        return self.outer_ctrl._fail_over(cause)

    def _enter_epoch(self, addresses, job, epoch, quorum, deadline, cause):
        return self.outer_ctrl._enter_epoch(addresses, job, epoch, quorum, deadline, cause)

    def _join_rendezvous(self, address):
        return self.outer_ctrl._join_rendezvous(address)

    def _warn_if_no_round_boundary(self, outer) -> None:
        return self.outer_ctrl._warn_if_no_round_boundary(outer)

    def _close_outer_round(self) -> None:
        return self.outer_ctrl._close_outer_round()

    def _before_round(self) -> None:
        return self.outer_ctrl._before_round()

    def _round_work(self, loop, exchange, regions, peers, means) -> Dict[str, Any]:
        return self.outer_ctrl._round_work(loop, exchange, regions, peers, means)

    def _round_failed(self, exc: BaseException) -> None:
        return self.outer_ctrl._round_failed(exc)

    def _launch_round(self, means) -> None:
        return self.outer_ctrl._launch_round(means)

    def _land_round(self, wait: bool = False, leaving: bool = False) -> bool:
        return self.outer_ctrl._land_round(wait, leaving)

    def _round_closed(self, report: Dict[str, Any], seconds: float) -> None:
        return self.outer_ctrl._round_closed(report, seconds)

    def _decide_inner_steps(self, report: Dict[str, Any], seconds: float) -> None:
        return self.outer_ctrl._decide_inner_steps(report, seconds)

    def _inner_steps_road(self, exchange):
        return self.outer_ctrl._inner_steps_road(exchange)

    def _write_model_series(self, report: Dict[str, Any], seconds: float) -> None:
        return self.outer_ctrl._write_model_series(report, seconds)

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
            if self.config.oom_recovery:
                self.oom.apply_active_rungs()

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
        has_in_memory = self._in_memory_state is not None
        if not self.config.resume and not has_in_memory and not self._force_resume:
            return
        if not self._ensure_backend():
            return
        # Before anything asks what is on disk: a machine that was replaced has
        # nothing of its own. With a bucket the way back is a download; without
        # one it is a peer that has been holding a copy.
        if not has_in_memory:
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
            if not has_in_memory and self._fork(defer_rng):
                return
            # Before the ordinary resume, not instead of it: a foreign
            # checkpoint is converted here and the normal path is skipped only
            # when that succeeded. If it did not, the run falls through and
            # `try_resume` says what it finds, which for a directory that is
            # not a Ravex store is "nothing to resume" — the right answer.
            if not has_in_memory and self._convert_foreign(defer_rng):
                return
            # Taken before the restore overwrites it: what the script says now,
            # for a restart whose parameters somebody changed.
            chosen = self._hyperparameters() if (not has_in_memory and self.config.keep_hyperparameters) else None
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
                if not has_in_memory:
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
            if resume_manager.restored_contamination:
                if self._contamination not in (None, False):
                    self._contamination.load_state_dict(resume_manager.restored_contamination)
                else:
                    self._pending_contamination = resume_manager.restored_contamination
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
        return self.checkpoints.checkpoint(final, emergency)

    def _record_audit(self, backend: Any, step: int, metadata: dict) -> None:
        return self.checkpoints._record_audit(backend, step, metadata)

    def _restore_from_remote_if_empty(self) -> None:
        return self.checkpoints._restore_from_remote_if_empty()

    def _reread_store(self) -> None:
        return self.checkpoints._reread_store()

    def _recover_missing_stores(self) -> None:
        return self.checkpoints._recover_missing_stores()

    def _replication_link(self, send_to: int, receive_from: int):
        return self.checkpoints._replication_link(send_to, receive_from)

    def _replicate_if_due(self, step: int) -> None:
        return self.checkpoints._replicate_if_due(step)

    def _replication_due(self, step: int) -> bool:
        return self.checkpoints._replication_due(step)

    def _announce(self, message: str) -> None:
        return self.checkpoints._announce(message)

    def _announce_resume(self, what: str) -> None:
        return self.checkpoints._announce_resume(what)

    def announce_stopped(self) -> None:
        return self.checkpoints.announce_stopped()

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

    def _warn_if_cadence_is_expensive(self, step: int, started: float, finished: float, phases: dict) -> None:
        return self.checkpoints._warn_if_cadence_is_expensive(step, started, finished, phases)

    @staticmethod
    def _collected_per_rank(state: dict) -> bool:
        from ravex._checkpoint_coordinator import CheckpointCoordinator

        return CheckpointCoordinator._collected_per_rank(state)

    def flush(self) -> None:
        return self.checkpoints.flush()

    # ─── shutdown ───────────────────────────────────────────────────

    def _install_signal_handler(self) -> None:
        return self.preemption._install_signal_handler()

    def _remove_signal_handler(self) -> None:
        return self.preemption._remove_signal_handler()

    def _emergency_coordination_active(self) -> bool:
        return self.preemption._emergency_coordination_active()

    def _emergency_store_road(self):
        return self.preemption._emergency_store_road()

    def _emergency_round_has_come(self) -> bool:
        return self.preemption._emergency_round_has_come()

    def _check_emergency_signal(self) -> None:
        return self.preemption._check_emergency_signal()

    def _emergency_is_declined(self) -> bool:
        return self.preemption._emergency_is_declined()

    def _exit_preempted(self) -> None:
        return self.preemption._exit_preempted()

    def _flush_before_dying(self) -> None:
        return self.preemption._flush_before_dying()

    def _final_checkpoint_is_safe(self) -> bool:
        return self.preemption._final_checkpoint_is_safe()

    def _last_save_is_a_delta(self) -> bool:
        return self.preemption._last_save_is_a_delta()

    def capture_for_elastic(self) -> Dict[str, Any]:
        """Snapshot the live run state into memory for an elastic regroup."""
        state = self.registry.collect_state(
            track_rng=self.config.track_rng,
            sharded_layout=self.config.sharded_checkpoints,
            sharded_cpu_offload=True,
        )
        extra = self._collect_extra_state()
        if extra is not None:
            state["extra"] = extra
        if self._contamination not in (None, False):
            cstate = self._contamination.state_dict()
            if cstate:
                state["contamination"] = cstate
        elif self._pending_contamination is not None:
            state["contamination"] = self._pending_contamination
        return state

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
                and self.exit_state not in ("regrouping", "recovering")
                and not self._suppress_exit_checkpoint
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
                    self.registry.give_back_untrained()
                    self.checkpoint(final=True)
            self.registry.release_pins()
            if self.exit_state not in ("regrouping", "recovering"):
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
            oom_ctrl = self.__dict__.get("_oom_ctrl")
            if oom_ctrl is not None:
                try:
                    oom_ctrl.uninstall()
                except Exception as exc:  # pragma: no cover - defensive
                    logger.debug("Could not uninstall OOM recovery hooks: %s", exc)
            # Last, not first: a second SIGTERM during the final checkpoint
            # above should still find the flag, not kill a write half done.
            self._remove_signal_handler()


from ravex._outer_controller import _RoundThread  # noqa: F401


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
            oom_ctrl = _runtime.__dict__.get("_oom_ctrl")
            if oom_ctrl is not None:
                try:
                    oom_ctrl.uninstall()
                except Exception:
                    pass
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
