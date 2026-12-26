"""Checkpoint backends.

A backend takes the state dict the registry collected and gets it durably
stored, without blocking the training loop for longer than the copy takes.

Two implementations ship with Ravex:

``moonclip``
    The default. Per-tensor delta tracking, zstd, S3/R2 sync, background
    writer. State is flattened into individual tensors so unchanged weights
    cost zero I/O on the next checkpoint.

``torch_save``
    The fallback for environments without Moonclip. Plain ``torch.save`` on a
    single background thread. Correct, just slower and much larger on disk.

Both copy the state to CPU memory *before* returning from ``save``. That copy
is the whole point: it lets the training loop mutate the live tensors while the
writer is still working, without the writer reading half-updated weights.

``save`` reports how long each phase of that handoff took, and the runtime puts
those numbers in its per-checkpoint log line. Each phase is meant to have one
cause and one lever: where a single number covered two of them it has been
split, which is why the wait for the previous writer is reported apart from the
copy that precedes it rather than added to it.

On 8× RTX 5060 Ti the handoff came out at 10.6 s against 1.5 s of state
collection, and three A/B runs against the suspects — thread count, compression
level, checkpoint cadence — each moved it by under a second. Guessing has a poor
record here; the breakdown is cheap enough to always be on.
"""

from __future__ import annotations

import glob
import inspect
import logging
import os
import re
import time
from abc import ABC, abstractmethod
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

from ravex import _safe_load

logger = logging.getLogger("ravex")


class CheckpointBackend(ABC):
    """Storage interface used by the runtime."""

    #: Whether the runtime hands this backend a save at every step rather than
    #: every ``checkpoint_every``. True only where a save between two
    #: checkpoints is a delta against the last full: anywhere else it would be
    #: a full state dict written at every step.
    saves_every_step = False
    #: Whether this backend prefers tensors left on device (e.g. CUDA) so it
    #: can perform its own pinned device-to-host staging.
    prefers_device_tensors = False

    @abstractmethod
    def save(
        self, step: int, state: Dict[str, Any], metadata: Dict[str, str]
    ) -> Dict[str, float]:
        """Persist ``state``. Returns once the state has been copied, not
        once it has been written.

        The return value is how long each phase of that copy took, in seconds,
        in the order the phases ran. It exists so the runtime's log line can say
        *where* a slow handoff went instead of only how long it took — the
        difference between a number that ends an investigation and one that
        starts another.

        A phase is worth reporting separately when it has a cause of its own.
        Two costs with different causes summed into one name is the shape of a
        wrong investigation: the number moves, and the reason it moved is not
        in the log.
        """

    @abstractmethod
    def load_latest(self) -> Optional[Dict[str, Any]]:
        """Return the most recent checkpoint, or None if there is none."""

    def latest_step(self) -> Optional[int]:
        """Step of the newest stored checkpoint, without loading its tensors."""
        return None

    def load_step(self, step: int) -> Optional[Dict[str, Any]]:
        """Return the checkpoint written at ``step``, or None.

        Per-rank checkpointing needs this - the ranks have to agree on a step
        every one of them holds, and "the latest" is not that step when a kill
        landed between two ranks' writes - and so does `resume_step`, which is
        somebody naming the point to come back to.
        """
        return None

    def known_steps(self) -> List[int]:
        """Every step this store holds, oldest first.

        For telling somebody what they can actually ask for: `resume_step: 900`
        on a store whose retention kept 1000 and 1050 is a mistake worth
        answering with the list rather than with "not found". The dashboard
        draws the same list as the points a run can be forked from.
        """
        return []

    def known_checkpoints(self) -> List[Dict[str, Any]]:
        """:meth:`known_steps`, with what a list of them shows: one entry a
        step, oldest first, as ``{"step", "is_delta", "size_bytes"}``.

        For the platform's checkpoint list (GPU-382). Sending only the steps
        made the backend store every one as a full of no known size, so a run
        saving a delta a step and a full every ``checkpoint_every`` read as
        nothing but fulls. A backend that knows neither answers what is true of
        it: every checkpoint whole, size not measured here.
        """
        return [{"step": step, "is_delta": False, "size_bytes": None} for step in self.known_steps()]

    def delta_steps(self) -> List[int]:
        """The steps stored as a delta against an earlier full snapshot.

        For the resume's fallback (GPU-241): since GPU-209 every delta in a
        window shares one base, so two deltas that both fail to read point at
        the base, and trying the rest of the window would read that same broken
        base once per step. Knowing which steps are deltas is what lets the
        fallback jump to the full snapshot before them. Empty where every
        checkpoint is whole, which is the ``torch_save`` case.
        """
        return []

    def pin(self, step: int) -> bool:
        """Keep ``step`` whatever retention decides. False when this cannot.

        For the checkpoint a fork starts from (GPU-149): the child reads it
        from this store once, and until the child has written a checkpoint of
        its own, losing it to retention would lose the child's only way back.
        ``torch_save`` has nothing to hold it with and answers False; the
        caller says so rather than pretending.
        """
        return False

    def describe_step(self, step: int) -> Optional[Dict[str, Any]]:
        """The shape of the checkpoint at ``step``, with no tensors in it.

        The same tree :meth:`load_step` returns, except that every tensor is
        replaced by something carrying only its ``shape`` and ``dtype``.
        Everything that was never a tensor — placements, layout tags, scalars —
        is there unchanged, which is what makes the result measurable.

        Resharding is why this exists. Planning how N old shards map onto M new
        ones needs every old length before the first slice can be cut, so the
        measuring pass read each old checkpoint in full and threw it away.
        Whether that is affordable is not a matter of degree: it is the entire
        old checkpoint per rank, and between machines it would be that over the
        network, which would also undo the ``ceil(N/M)+1`` memory bound the
        reshard is built to hold.

        ``None`` means this backend cannot answer without loading, and the
        caller falls back to :meth:`load_step`. Not abstract for that reason —
        a backend built on ``torch.save`` has one pickle and no way to read a
        shape out of it short of unpickling the lot.
        """
        return None

    def metadata_of(self, step: int) -> Dict[str, str]:
        """The string metadata saved with the checkpoint at ``step``.

        What rides there rather than in the state is what must not change
        the checkpoint's fingerprint: the goodput sums are timings, and the
        same training must fingerprint the same (GPU-522). Empty when there
        is none.
        """
        return {}

    @abstractmethod
    def has_checkpoint(self) -> bool:
        """Whether a resumable checkpoint exists. Cheap; no tensor loading."""

    @abstractmethod
    def flush(self) -> None:
        """Block until every pending write has completed."""

    def restore_from_remote(self) -> bool:
        """Pull this store back from remote storage. Did anything come?

        For a machine that came up without the store it had. Backends with no
        remote of their own have nothing to pull, which is why this is not
        abstract — ``torch_save`` writes to a path and that is all.
        """
        return False

    def consolidate(self) -> None:
        """Leave the store readable on its own, with nothing outside it.

        Called before a store is copied to another machine: a copy that still
        depends on something left behind is not a copy of anything. Backends
        that never write a delta have nothing to do, which is why this is not
        abstract.
        """
        self.flush()

    def close(self) -> None:
        self.flush()

    def discard(self) -> None:
        """Let go of the store without pushing anything anywhere.

        For a copy that was only read - a fork's parent brought down from a
        bucket (GPU-159). ``close`` would sync it back, which for a store this
        process never wrote is traffic at best. Backends with no remote have
        nothing to hold back, which is why this is not abstract.
        """
        self.flush()

    #: The directory this store lives in on local disk. With a remote store it
    #: is the staging directory the bucket is synced from. The audit trail is
    #: written here (GPU-93), inside the store it describes.
    store_root: Optional[str] = None

    def fingerprint(self, step: int) -> Tuple[Optional[str], str]:
        """A content fingerprint of the durable checkpoint at ``step``, and its kind.

        Asked only once the checkpoint is durable — see
        :class:`ravex._audit.AuditTrail` for how that is known. The kind travels
        with the value because the two backends answer with hashes of different
        strength, and an audit entry that did not say which would invite
        reading one as the other. ``(None, "unavailable")`` from a backend that
        cannot say, which still gets its entry.
        """
        return None, "unavailable"


# ─── moonclip ───────────────────────────────────────────────────────

#: Single prefix for the whole state tree. Tensor names come out as
#: ``ravex/models/<key>/<param>``, stable across steps, which is exactly
#: what Moonclip's per-tensor delta tracking keys on.
_PREFIX = "ravex"


#: The oldest Moonclip this Ravex runs on: the floor ``ravex[moonclip]``
#: declares in ``pyproject.toml``, and a test keeps the two equal (GPU-400).
#: 0.3.1 is the first that reads a bucket's keys from its environment, which
#: Ravex relies on since GPU-267, and 0.3.2 the first that needs none on a
#: machine with a profile or a role (GPU-309). 0.3.3 is the first that keeps
#: a store it opens again by the retention it is opened with: a run that
#: finds its deltas weigh a full goes on with fulls (GPU-418), and with an
#: older one the store kept the window and every full written into it.
#: 0.3.4 is the first whose periodic sync always leaves the bucket a point to
#: resume from: with a delta at every step and a bucket slower than the
#: saves, an older one left none (GPU-422). 0.3.5 is the first that says
#: which step the bucket last had whole (`remote_step`), which tells a run
#: whether its link keeps up with a delta at every step (GPU-418). 0.3.6 is
#: the first whose periodic sync sends each snapshot's ranks file with its
#: packs: an older one wrote them one at a time afterwards, ~45 s of a ~70 s
#: sync from a rented node to R2, while the metrics and the next sync waited
#: (GPU-422). 0.3.8 is the first whose save and load hold one copy of the
#: state: with an older one rank 0 of an outer loop ran out of memory at
#: the start (GPU-443). 0.4.0 is the first that chooses the saves between
#: two checkpoints itself, from what they cost (`window_steps`, `wants`):
#: Ravex no longer weighs deltas or watches the link (GPU-517). 0.4.2 is the
#: first that drops the history a resume left when an older step is saved,
#: so the latest step is the last one saved (GPU-530). 0.4.3 is the first
#: whose restore builds plain data only: with an older one, whoever can
#: write to the store can run code in the process that resumes (GPU-538).
#: 0.4.5 writes stores in format 4 - a journal beside the manifest, a
#: checksum on every file of it - which an older one fails to open: a node
#: whose cached environment still had 0.4.4 could not resume a run that a
#: node with 0.4.5 had saved (GPU-566). 0.4.7 caps its pool at four threads
#: unless ``MOONCLIP_THREADS`` says otherwise: an older one took a thread per
#: core, and on a big node the cores the training needed while a checkpoint
#: was written in the background (GPU-571). 0.4.8 says once when the link to
#: the bucket cannot carry a checkpoint before the next one is due, and what
#: the last sync still has to send: with an older one the bucket fell behind
#: in silence and a node idle while uploading looked stuck (GPU-578).
#: 0.4.9 shuffles the bytes of a full too and writes stores in format 5, which
#: an older one refuses (GPU-596). 0.4.10 takes ``full=True`` on a save, which
#: the last checkpoint of a run asks for (GPU-597). 0.5.0 (GPU-617): from 0.4.11
#: a store's pins are sealed, and an older one fails on them; its sync copies a
#: pack a piece at a time, where an older one held it whole in memory beside
#: the run.
MOONCLIP_FLOOR = (0, 5, 0)

#: Explicit contract version between Ravex and Moonclip. Bumped only on
#: incompatible changes; additive features are negotiated via
#: :class:`MoonclipCapabilities` instead of forcing floor bumps.
MOONCLIP_PROTOCOL_VERSION = 1

_MOONCLIP_REQUIRED_MODULE_ATTRS = (
    "MoonclipManager",
    "flatten_state_dict",
    "unflatten_state_dict",
)
_MOONCLIP_REQUIRED_MANAGER_ATTRS = (
    "save_tensors",
    "list_snapshots",
    "load_latest",
    "load",
    "flush",
)


def _accepts_kwarg(fn: Any, name: str, *, default_if_opaque: bool = True) -> bool:
    """Whether ``fn`` accepts keyword argument ``name``.

    Compiled PyO3/Rust callables may not expose ``__text_signature__``, in
    which case ``inspect.signature`` raises ``ValueError`` or ``TypeError``;
    we return ``default_if_opaque`` so floor-compliant native extensions keep
    all capabilities enabled instead of silently degrading.
    """
    if fn is None:
        return False
    try:
        sig = inspect.signature(fn)
    except (ValueError, TypeError):
        return default_if_opaque
    if name in sig.parameters:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


@dataclass(frozen=True)
class MoonclipCapabilities:
    """Capabilities negotiated once against an installed Moonclip module."""

    version: Optional[Tuple[int, int, int]]
    protocol_version: int
    meets_floor: bool
    window_cadence: bool
    save_full_flag: bool
    describe_metadata: bool
    pin: bool
    remote_steps: bool
    remote_restore: bool
    sync_prefix: bool
    describe_snapshot: bool
    merge_now: bool
    device_staging: bool
    #: Fulls kept for good every so many steps (GPU-646).
    keep_every: bool = False
    missing_core: Tuple[str, ...] = ()

    def missing_required(self) -> List[str]:
        """Required contract violations (floor or missing core symbols)."""
        missing = list(self.missing_core)
        if not self.meets_floor:
            floor = ".".join(str(part) for part in MOONCLIP_FLOOR)
            found = ".".join(str(part) for part in self.version) if self.version else "unknown"
            missing.insert(0, f"version>={floor} (found {found})")
        return missing

    def feature_names(self) -> List[str]:
        """Sorted list of enabled optional capabilities."""
        names = (
            "window_cadence",
            "save_full_flag",
            "describe_metadata",
            "pin",
            "remote_steps",
            "remote_restore",
            "sync_prefix",
            "describe_snapshot",
            "merge_now",
            "device_staging",
            "keep_every",
        )
        return sorted(name for name in names if getattr(self, name))

    def summary(self) -> str:
        """Single-line human-readable capability summary for CLI status."""
        floor = ".".join(str(part) for part in MOONCLIP_FLOOR)
        status = "ok" if not self.missing_required() else f"missing: {', '.join(self.missing_required())}"
        features = ", ".join(self.feature_names())
        return f"protocol={self.protocol_version} floor>={floor} ({status}) [{features}]"


def probe_moonclip_capabilities(moonclip: Any = None) -> Optional[MoonclipCapabilities]:
    """Inspect ``moonclip`` (or import it) and return negotiated capabilities.

    Returns ``None`` when Moonclip is not installed. Never raises on missing
    optional attributes or opaque C/PyO3 signatures.
    """
    if moonclip is None:
        try:
            import moonclip
        except ImportError:
            return None

    version = _version_of(moonclip)
    meets_floor = version is not None and version >= MOONCLIP_FLOOR
    raw_proto = getattr(moonclip, "PROTOCOL_VERSION", None)
    protocol_version = raw_proto if isinstance(raw_proto, int) and not isinstance(raw_proto, bool) else (
        MOONCLIP_PROTOCOL_VERSION if meets_floor else 0
    )

    manager_cls = getattr(moonclip, "MoonclipManager", None)
    missing: List[str] = [
        name for name in _MOONCLIP_REQUIRED_MODULE_ATTRS if getattr(moonclip, name, None) is None
    ]
    if manager_cls is not None:
        missing.extend(
            f"MoonclipManager.{name}"
            for name in _MOONCLIP_REQUIRED_MANAGER_ATTRS
            if getattr(manager_cls, name, None) is None
        )

    def _has_mgr(attr: str) -> bool:
        return manager_cls is not None and getattr(manager_cls, attr, None) is not None

    save_tensors_fn = getattr(manager_cls, "save_tensors", None) if manager_cls is not None else None
    flatten_fn = getattr(moonclip, "flatten_state_dict", None)

    return MoonclipCapabilities(
        version=version,
        protocol_version=protocol_version,
        meets_floor=meets_floor,
        window_cadence=_has_mgr("wants") and _has_mgr("cadence"),
        save_full_flag=_accepts_kwarg(save_tensors_fn, "full", default_if_opaque=meets_floor),
        describe_metadata=(
            getattr(moonclip, "describe_state_dict", None) is not None and _has_mgr("load_tensors")
        ),
        pin=_has_mgr("pin"),
        remote_steps=_has_mgr("remote_steps"),
        remote_restore=_has_mgr("restore_from_remote"),
        sync_prefix=_has_mgr("sync_prefix"),
        describe_snapshot=_has_mgr("describe"),
        merge_now=_has_mgr("merge_now"),
        device_staging=_accepts_kwarg(flatten_fn, "as_tensors", default_if_opaque=meets_floor),
        # The same release brought both, and a constructor's arguments cannot
        # be asked of an extension type.
        keep_every=_has_mgr("compact"),
        missing_core=tuple(missing),
    )


class RemoteNeedsMoonclip(RuntimeError):
    """The run's store is a bucket and Moonclip, which is what writes to one,
    is missing or could not open it (GPU-469).

    Not a reason to fall back to ``torch_save``, which writes this machine's
    disk alone: on a node a provider takes back, the checkpoints went with
    the node and the run that replaced it started from step 0, having said
    nothing but a warning at the start. Raised, the checkpoint fails where
    it is seen, and a run that must resume stops."""


class MoonclipTooOld(RuntimeError):
    """An installed Moonclip older than :data:`MOONCLIP_FLOOR`.

    Not a reason to fall back to ``torch_save``, unlike a Moonclip that is
    not installed at all (GPU-400). The floor is there because something
    below it misbehaves - an old one refuses a bucket that has no keys in its
    arguments - and falling back turns that into a run checkpointing somewhere
    other than asked, with a warning nobody reads. pip enforces the floor only
    when it installs Ravex, so an environment that kept an older Moonclip, or
    a source checkout, reaches here without it; this is where it is said.
    """


def _version_of(moonclip) -> Optional[Tuple[int, int, int]]:
    """The leading ``major.minor.patch`` of Moonclip's ``__version__``.

    Only the leading three numbers, so a development build such as
    ``0.3.3.dev0`` reads as 0.3.3. None when there are not three to read.
    """
    raw = getattr(moonclip, "__version__", None)
    match = re.match(r"(\d+)\.(\d+)\.(\d+)", raw) if isinstance(raw, str) else None
    if match is None:
        return None
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def check_moonclip_version(moonclip=None) -> None:
    """Raise :class:`MoonclipTooOld` when the installed Moonclip is below the floor.

    Nothing when Moonclip is not installed: that is the case the fallback to
    ``torch_save`` is for. A version that cannot be read is refused as well,
    since nothing then says the floor is met. ``moonclip`` is the module when
    the caller has it already.
    """
    if moonclip is None:
        try:
            import moonclip
        except ImportError:
            return
    found = _version_of(moonclip)
    if found is not None and found >= MOONCLIP_FLOOR:
        return
    floor = ".".join(str(part) for part in MOONCLIP_FLOOR)
    raise MoonclipTooOld(
        "Ravex needs Moonclip >= %s and %s is installed. Upgrade it with "
        "`pip install -U 'moonclip>=%s'`, or uninstall it to checkpoint with "
        "torch.save instead."
        % (floor, "version %s" % getattr(moonclip, "__version__", "an unknown version"), floor)
    )


class MoonclipBackend(CheckpointBackend):
    """Default backend, built on the Moonclip checkpoint engine."""

    prefers_device_tensors = True
    capabilities: Optional[MoonclipCapabilities] = None

    def __init__(self, config):
        import moonclip

        check_moonclip_version(moonclip)
        self._moonclip = moonclip
        self.capabilities = probe_moonclip_capabilities(moonclip)
        self.prefers_device_tensors = bool(
            self.capabilities is not None and self.capabilities.device_staging
        )
        storage = config.storage

        kwargs: Dict[str, Any] = {
            "storage_root": storage.path,
            "compression_level": config.compression_level,
            # How many snapshots the store keeps, oldest out first. With a
            # delta per step it is replaced below by the window.
            "max_total_snapshots": config.keep_last,
            "async_save": config.async_save,
            # Ravex owns the topology; Moonclip is handed a value and never
            # asked to work one out.
            #
            # Every store here is single-rank by construction. Where ranks
            # write separately they get a *directory* each — see
            # `_per_rank_config` — rather than sharing one store with a rank
            # id, so from Moonclip's side there is exactly one writer and one
            # manifest whatever the job looks like. That is the whole reason
            # this pair is stated rather than left to a default.
            "world_size": 1,
            "rank": 0,
        }

        # Passed only when it differs from Moonclip's own default.
        if not config.keep_base_in_memory:
            kwargs["keep_base_in_memory"] = False

        # Component names became globs on the way out of the config: Moonclip
        # matches names and deliberately does not know what an optimizer is.
        save_dtype = config.resolve_save_dtype()
        if save_dtype is not None:
            kwargs["save_dtype"] = save_dtype
            logger.info("save_dtype=%s", save_dtype)
        else:
            # Said once per run, and not as a warning, because nothing is
            # wrong — the default is deliberately "store what arrived". It is
            # here because the setting is worth a great deal and is invisible
            # otherwise: on a 1.5B model under FSDP2 the optimizer moments are
            # ~85% of the bytes written and barely delta at all, and they are
            # the part that tolerates the least precision. Someone paying for
            # that every checkpoint should at least know the knob exists.
            logger.info(
                "save_dtype is unset: every tensor is stored at the precision "
                "it arrives in. Optimizer state is typically ~85% of a "
                "checkpoint and compresses worst; save_dtype={optimizer: "
                "bf16} halves that part and leaves the model untouched."
            )

        if not config.async_save:
            logger.warning(
                "async_save=false: the training loop will block until each "
                "checkpoint is durable, not just copied"
            )

        self._config = config
        self._common = kwargs
        self.saves_every_step = False
        #: The last step Moonclip was asked about; see `wants`.
        self._asked: Optional[int] = None
        # `MoonclipManager`, not `CheckpointManager`. The latter is Moonclip's
        # convenience layer: it reads RANK/WORLD_SIZE from the environment when
        # it is not told, and under torchrun that made it refuse the
        # single-rank save API outright — a refusal this backend caught and
        # answered by falling back to `torch.save` with one log line, so a
        # distributed run lost Moonclip checkpointing and said almost nothing.
        # `MoonclipManager` is the explicit layer underneath and infers
        # nothing; every keyword above is one it already takes.
        self._manager = moonclip.MoonclipManager(**self._mode_kwargs(full=not config.delta))
        self.store_root = storage.path

        #: Fingerprints taken while their snapshot still existed, by step. The
        #: audit entry for a step is written after the *next* save returns,
        #: and that next save is the one whose retention can remove it - with
        #: `keep_last: 1` it always does. So each step is fingerprinted at the
        #: start of the save after it, before Moonclip is handed anything
        #: (GPU-136). Armed from the config, before the first save, for the
        #: reason `TorchSaveBackend.fingerprints` is.
        self.fingerprints: Optional[Dict[int, str]] = (
            {} if getattr(config, "audit_log", False) else None
        )
        self._last_saved_step: Optional[int] = None

    def _mode_kwargs(self, full: bool) -> Dict[str, Any]:
        """The manager's settings for one way of saving: a full every
        checkpoint, or the window Moonclip chooses the saves of (GPU-517)."""
        config = self._config
        storage = config.storage
        kwargs = dict(self._common)
        self.saves_every_step = False
        if config.keep_every:
            if self.capabilities is None or self.capabilities.keep_every:
                kwargs["keep_every"] = config.keep_every
            else:
                logger.warning(
                    "keep_every=%d needs a newer Moonclip than %s: no checkpoint is kept for good",
                    config.keep_every, getattr(self._moonclip, "__version__", "this one"),
                )
        if full:
            # No dedicated switch in Moonclip: a full snapshot on every step is
            # exactly "delta disabled".
            kwargs["full_every_steps"] = 1
            # Every snapshot is a full one, so Moonclip's cap on fulls - 5 by
            # default - is a cap on all of them, and `keep_last: 10` kept five
            # without a word. Lifted to say the same as `max_total_snapshots`.
            kwargs["max_full_snapshots"] = config.keep_last
        else:
            # A window of `checkpoint_every` steps, whose saves Moonclip
            # chooses (GPU-517): every step is offered (`wants`), a checkpoint
            # is always taken, and between two Moonclip saves as often as what
            # a save costs it - the writer and the upload - leaves room for,
            # deltas while they pay and fulls once they weigh as much. It
            # keeps the window by age, whatever the count, with the full its
            # deltas need, and mirrors what it drops to the bucket.
            #
            # Not the merger: it deletes the deltas just written, which the
            # sync may not have sent yet, and a pack gone between the sync's
            # listing and its read aborts the whole sync (seen 2026-10-08,
            # 20 of 50). What the window drops is the oldest, already sent.
            self.saves_every_step = bool(
                self.capabilities is None or self.capabilities.window_cadence
            )
            if self.saves_every_step:
                kwargs.update(
                    window_steps=config.checkpoint_every,
                    full_every_steps=config.effective_full_every,
                    # Moonclip's own cap of ten deltas between fulls is lifted, or
                    # it would force a full every ten saves.
                    max_deltas_per_full=config.effective_full_every,
                    # The most a window may hold, in fulls' worth of bytes: a
                    # state saved in fulls otherwise came down to a full at every
                    # step on a fast disk and link, a window of them on the node
                    # and in the bucket.
                    max_full_snapshots=config.keep_last,
                )
            else:
                kwargs["full_every_steps"] = config.effective_full_every
                kwargs["max_full_snapshots"] = config.keep_last

        if storage.is_remote:
            # No keys: Moonclip reads them from the environment, and says
            # which variables it looked for when there are none (GPU-267).
            kwargs.update(
                s3_bucket=storage.bucket,
                s3_region=storage.region,
                s3_prefix=storage.prefix,
                s3_endpoint=storage.endpoint,
                s3_path_style=storage.path_style,
                # To the bucket at every checkpoint. With a window Moonclip
                # syncs at each one itself; without, a save is a checkpoint.
                # Moonclip's default is a hundred saves, which at one save
                # every few hundred steps means at close and never before: on
                # 2026-10-08 a node the provider took back had written
                # checkpoints to step 1500 and the bucket held none of them,
                # so the resume found nothing and started over. A sync sends
                # only what the bucket lacks - the files are immutable, the
                # manifest goes last - so each one costs the new snapshots.
                sync_every_n_saves=1,
            )
        return kwargs

    def save(
        self, step: int, state: Dict[str, Any], metadata: Dict[str, str]
    ) -> Dict[str, float]:
        # `as_tensors` hands Moonclip the tensors and lets it take the shadow
        # copy itself, on all cores with the GIL released. Flattening to bytes
        # here instead cost two serial copies of the whole state — one in
        # `.tobytes()`, one on the way into Rust — and the training loop was
        # blocked for both: 1393 ms against 271 ms on 3.8 GiB of weights.
        #
        # The copy is still taken before this method returns, which is the
        # contract this class documents. It just happens one line later, inside
        # `save_raw`. That matters because for a model already on CPU the dict
        # below aliases live parameter memory rather than owning a copy of it.
        if self.saves_every_step and self._asked != step:
            # A save the runtime did not ask Moonclip about - the first
            # checkpoint, before this backend existed, or the last one - still
            # tells the cadence where its window is.
            self.wants(step)
        started = time.perf_counter()
        if self.capabilities is None or self.capabilities.device_staging:
            tensors, _ = self._moonclip.flatten_state_dict(state, _PREFIX, as_tensors=True)
        else:
            tensors, _ = self._moonclip.flatten_state_dict(state, _PREFIX)
        flattened = time.perf_counter()
        waited_here, fingerprinted = self._fingerprint_previous()
        handed = time.perf_counter()
        # The last save of a run is a full, so resuming or forking from where
        # the run ended reads one snapshot (GPU-597).
        if self.capabilities is None or self.capabilities.save_full_flag:
            self._manager.save_tensors(
                step=step, tensors=tensors, metadata=metadata,
                full=metadata.get("final") == "true",
            )
        else:
            self._manager.save_tensors(step=step, tensors=tensors, metadata=metadata)
        inside_save = time.perf_counter() - handed
        self._last_saved_step = step

        # Neither of these is the write — that runs in the background. They are
        # the two things the calling thread pays for before it gets back:
        #
        # `store`, the shadow copy, without which the writer would be reading
        # memory the next step is about to overwrite. Memory bandwidth; it
        # scales with the model and comes down by making the state smaller.
        #
        # `backpressure`, the wait for the previous checkpoint's writer.
        # Moonclip allows one save in flight, so a writer that has not drained
        # stops this line before any work starts. It scales with the cadence
        # and with the storage, and comes down by checkpointing less often or
        # writing somewhere faster.
        #
        # They were one number until GPU-61, and the sum reads like the writer:
        # watching `store` grow is what opened GPU-55 against a writer in
        # deficit, when the phase was a 2 GiB memcpy the whole time. Measured
        # on 2026-08-18 the wait was 4-12% of it.
        #
        # `max` because the two are read off different clocks — Moonclip's
        # `Instant` against `perf_counter` here — and a phase reported as
        # slightly negative would be a worse lie than a rounding error.
        #
        # With the audit log on, most of that wait moves out of `save_tensors`
        # and into `_fingerprint_previous`, which has to see the previous
        # snapshot durable before it can describe it. It is the same wait, so
        # it is added back here rather than left to vanish from the phases.
        waited = self._manager.last_queue_wait()
        phases = {
            "flatten": flattened - started,
            "store": max(inside_save - waited, 0.0),
            "backpressure": waited + waited_here,
        }
        if self.fingerprints is not None:
            phases["fingerprint"] = fingerprinted
        return phases

    def wants(self, step: int) -> bool:
        """Whether to save ``step``: Moonclip's choice in a window (GPU-517),
        a checkpoint otherwise. Asked for every step, checkpoints included,
        which is what lets Moonclip time its window."""
        if not self.saves_every_step:
            return step % self._config.checkpoint_every == 0
        self._asked = step
        return bool(self._manager.wants(step))

    def cadence(self) -> Optional[int]:
        """Steps between two saves inside a window as Moonclip last chose;
        None without a window."""
        return self._manager.cadence() if self.saves_every_step else None

    def _fingerprint_previous(self) -> Tuple[float, float]:
        """Fingerprint the last step saved while it is still in the store.

        Returns the time spent waiting for its writer and the time spent
        describing it, separately: the first is backpressure the next save
        would have paid anyway, the second is what the audit log costs -
        measured at 0.7 ms for 300 tensors and 4 ms for 2000, on 1.1 GiB,
        against 65-115 ms for the save itself.
        """
        step = self._last_saved_step
        if self.fingerprints is None or step is None or step in self.fingerprints:
            return 0.0, 0.0
        started = time.perf_counter()
        # list_snapshots() stopped waiting for a save in flight in GPU-517: a
        # previous step still being written was not listed, went unfingerprinted
        # and could be retained away before its entry asked again (GPU-539).
        self._manager.flush()
        snapshots = self._manager.list_snapshots()
        listed = time.perf_counter()
        try:
            found, _ = self._describe_fingerprint(step, snapshots)
        except Exception as exc:
            # The audit trail must never cost a checkpoint; the entry falls
            # back to asking again later, and says `unavailable` if it can't.
            logger.warning("Audit: could not fingerprint step %d: %s", step, exc)
            found = None
        if found is not None:
            self.fingerprints[step] = found
        return listed - started, time.perf_counter() - listed

    def _rebuild(self, raw) -> Optional[Dict[str, Any]]:
        """Ravex's own payload out of a snapshot's flat tensor map.

        `MoonclipManager` hands back `{name: bytes}` and applies nothing,
        which is what this backend wants: there is no live model here to load
        into, only a state tree to give the registry. `unflatten_state_dict`
        is the supported way back, and reimplementing it here would be a copy
        of Moonclip's own format living in the wrong repository.
        """
        return self._moonclip.unflatten_state_dict(raw).get(_PREFIX)

    def load_latest(self) -> Optional[Dict[str, Any]]:
        snapshots = self._manager.list_snapshots()
        if not snapshots:
            return None
        _, loaded = self._manager.load_latest()
        state = self._rebuild(loaded)
        if state is None:
            logger.warning(
                "Latest snapshot has no %r payload - it was probably written by "
                "something other than Ravex. Ignoring it.",
                _PREFIX,
            )
            return None
        return state

    def latest_step(self) -> Optional[int]:
        try:
            snapshots = self._manager.list_snapshots()
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Could not list snapshots: %s", exc)
            return None
        steps = [int(s["step"]) for s in snapshots if s.get("step") is not None]
        # The step load_latest() restores: the last one saved, in the store's
        # own order, not the largest. After a resume to an older step a pinned
        # step of the history it left can stay, and the largest would send a
        # resume, and the ranks' agreement on a step, back to it (GPU-530).
        return steps[-1] if steps else None

    def known_steps(self) -> List[int]:
        try:
            snapshots = self._manager.list_snapshots()
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Could not list snapshots: %s", exc)
            return []
        steps = {int(s["step"]) for s in snapshots if s.get("step") is not None}
        return sorted(steps)

    def metadata_of(self, step: int) -> Dict[str, str]:
        try:
            snapshots = self._manager.list_snapshots()
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Could not list snapshots: %s", exc)
            return {}
        # Newest first, as `load_step` chooses a step written twice.
        for snapshot in reversed(snapshots):
            if snapshot.get("step") is not None and int(snapshot["step"]) == step:
                return dict(snapshot.get("metadata") or {})
        return {}

    def known_checkpoints(self) -> List[Dict[str, Any]]:
        try:
            snapshots = self._manager.list_snapshots()
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Could not list snapshots: %s", exc)
            return []
        # In the order Moonclip lists them, so a step a restarted run wrote
        # twice ends up described by its last write - the one `load_step`
        # reads. `total_compressed` is what the snapshot takes in the store,
        # which is what a size next to a checkpoint is asked about.
        by_step: Dict[int, Dict[str, Any]] = {}
        for snapshot in snapshots:
            if snapshot.get("step") is None:
                continue
            step = int(snapshot["step"])
            size = snapshot.get("total_compressed")
            by_step[step] = {
                "step": step,
                "is_delta": bool(snapshot.get("is_delta")),
                "size_bytes": int(size) if size is not None else None,
            }
        if self._config.storage.is_remote and (
            self.capabilities is None or self.capabilities.remote_steps
        ):
            # What a resume or a fork can start from is what the bucket holds,
            # not this disk (GPU-422): a window of deltas the link has not
            # carried was listed as resume points, and the platform offered
            # steps up to 16800 of a run whose bucket held none. Before the
            # first sync the bucket holds nothing this process put there, and
            # the list says so by being empty, which leaves the platform's
            # rows as they were.
            there = self._manager.remote_steps()
            by_step = {step: entry for step, entry in by_step.items() if there and step in set(there)}
        return [by_step[step] for step in sorted(by_step)]

    def delta_steps(self) -> List[int]:
        try:
            snapshots = self._manager.list_snapshots()
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Could not list snapshots: %s", exc)
            return []
        steps = {
            int(s["step"])
            for s in snapshots
            if s.get("step") is not None and s.get("is_delta")
        }
        return sorted(steps)

    def pin(self, step: int) -> bool:
        if self.capabilities is not None and not self.capabilities.pin:
            return False
        return bool(self._manager.pin(int(step)))

    def load_step(self, step: int) -> Optional[Dict[str, Any]]:
        try:
            snapshots = self._manager.list_snapshots()
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Could not list snapshots: %s", exc)
            return None
        # Newest first: a step can appear more than once if a run was restarted
        # and rewrote it, and the last write is the one that counts.
        for snapshot in reversed(snapshots):
            if int(snapshot.get("step", -1)) != step:
                continue
            loaded = self._manager.load(snapshot["id"])
            return self._rebuild(loaded)
        return None

    def describe_step(self, step: int) -> Optional[Dict[str, Any]]:
        """The tree at ``step`` with stubs where its tensors are.

        Two small reads and no tensors: the ``<prefix>._metadata`` entry is a
        few kilobytes holding the whole template — the structure, every shape
        and dtype, and everything that was never a tensor — and Moonclip reads
        only the byte range it occupies rather than the rank's pack.
        """
        if self.capabilities is not None and not self.capabilities.describe_metadata:
            return None
        try:
            snapshots = self._manager.list_snapshots()
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Could not list snapshots: %s", exc)
            return None
        # Newest first, exactly as `load_step` chooses: a step can appear more
        # than once if a run was restarted and rewrote it.
        for snapshot in reversed(snapshots):
            if int(snapshot.get("step", -1)) != step:
                continue
            try:
                raw = self._manager.load_tensors(
                    snapshot["id"], ["%s._metadata" % _PREFIX]
                )
            except Exception as exc:
                # A snapshot written by something other than Ravex has no
                # payload under this prefix. Falling back to a full load will
                # not conjure one either, but it is the caller's existing path
                # and it reports the absence in its own words.
                logger.debug("No %s template at step %s: %s", _PREFIX, step, exc)
                return None
            return self._moonclip.describe_state_dict(raw).get(_PREFIX)
        return None

    def has_checkpoint(self) -> bool:
        try:
            return bool(self._manager.list_snapshots())
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Could not list snapshots: %s", exc)
            return False

    def flush(self) -> None:
        self._manager.flush()

    def restore_from_remote(self) -> bool:
        if self.capabilities is not None and not self.capabilities.remote_restore:
            return False
        return bool(self._manager.restore_from_remote())

    def consolidate(self) -> None:
        """Fold the delta chain into one full snapshot.

        A delta names a base, and a base that stayed on the machine the copy
        left is a base the copy cannot reach. ``merge_now`` collapses the chain
        so what gets sent stands on its own.

        It waits for the writer to drain and then forces a merge, which is the
        path bounded to 300 s in moonclip's ``FORCED_MERGE_WAIT``. Before that
        bound existed this could park here for twenty minutes on a stuck
        reader.
        """
        self._manager.flush()
        if self.capabilities is None or self.capabilities.merge_now:
            self._manager.merge_now()

    def close(self) -> None:
        self.flush()
        if getattr(self, "_manager", None) is not None:
            try:
                self._manager.sync_now()
            except Exception as exc:
                logger.warning("Final remote sync failed: %s", exc)

    def discard(self) -> None:
        # Dropping the manager stops its sync thread without a last pass, and
        # releases the files so the copy can be deleted - on Windows too.
        self.flush()
        del self._manager

    def fingerprint(self, step: int) -> Tuple[Optional[str], str]:
        """SHA-256 over the per-tensor xxHash3 values Moonclip reports for ``step``.

        Nothing is rehashed: Moonclip already hashed every tensor's raw bytes
        to decide what to skip. So this is as strong as xxHash3-128 — certain
        against corruption, not against a collision crafted on purpose — and
        the kind says so.

        **Asked through** ``describe()``, **never by reading** ``manifest.json``.
        ``describe()`` waits for Moonclip's own writer. Reading the file does
        not: on Windows a reader holding it open made Moonclip's rename of the
        next manifest over it fail, and the save being written was lost —
        measured on 2026-09-14, five runs in five.

        Usually answered from ``fingerprints``, filled at the start of the next
        save while the snapshot still existed; asked of Moonclip directly only
        for the last step of a run, which nothing comes after.

        ``None`` when the snapshot is gone and was never fingerprinted. A
        snapshot without tensor hashes raises: every Moonclip from the floor up
        reports them, so one missing is a fault, not an old version (GPU-618).
        """
        known = (getattr(self, "fingerprints", None) or {}).get(step)
        if known is not None:
            return known, "sha256:tensor-xxh3"
        return self._describe_fingerprint(step, self._manager.list_snapshots())

    def _describe_fingerprint(
        self, step: int, snapshots: List[Dict[str, Any]]
    ) -> Tuple[Optional[str], str]:
        from ravex._audit import tensor_fingerprint

        snapshot = None
        for candidate in snapshots:
            if candidate.get("step") == step:
                snapshot = candidate
        if snapshot is None:
            return None, "unavailable"

        if self.capabilities is not None and not self.capabilities.describe_snapshot:
            return None, "unavailable"
        tensors = self._manager.describe(snapshot["id"]).get("tensors", [])
        found = tensor_fingerprint(tensors)
        if found is None:
            raise RuntimeError(
                "Moonclip described step %d without tensor hashes" % step
            )
        return found, "sha256:tensor-xxh3"


# ─── torch.save fallback ────────────────────────────────────────────

_STEP_FILE = re.compile(r"step_(\d+)\.pt$")


def _step_of(path: str) -> int:
    """The step a checkpoint filename encodes."""
    match = _STEP_FILE.search(path)
    if match is None:  # pragma: no cover - _files() only yields names that match
        raise ValueError("not a checkpoint filename: %s" % path)
    return int(match.group(1))


def _cpu_copy(value: Any) -> Any:
    """Deep-copy a state tree onto CPU memory.

    ``to("cpu", copy=True)`` rather than ``.cpu()``: for a model already on CPU
    the latter is a no-op and the writer would race the next training step.
    """
    import torch

    if torch.is_tensor(value):
        return value.detach().to("cpu", copy=True)
    if isinstance(value, dict):
        return {k: _cpu_copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_cpu_copy(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_cpu_copy(v) for v in value)
    return value


class TorchSaveBackend(CheckpointBackend):
    """Fallback backend: one ``.pt`` file per checkpoint."""

    def __init__(self, config):
        self.directory = config.storage.path
        self.keep_last = config.keep_last
        os.makedirs(self.directory, exist_ok=True)
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="ravex-writer"
        )
        self._pending: Optional[Future] = None
        self.store_root = self.directory
        #: Step -> the metadata a load found in its file and took out of the
        #: state, for `metadata_of`: one pickle, read once.
        self._loaded_metadata: Dict[int, Dict[str, str]] = {}
        #: Step -> SHA-256 of its file, filled by the writer while the file
        #: is certainly still there (``None`` means nobody will ask). See
        #: `_write`.
        #:
        #: Armed here, from the config, and not at the first audit entry -
        #: which is what it used to be, and it left a hole. `_record_audit`
        #: builds the audit trail lazily and turns this dict on there, but it
        #: runs *after* `save()` has returned, so the **first** checkpoint of
        #: every audited run was written with this still `None` and never had
        #: its hash taken. Its entry then fell back to hashing the file off
        #: disk, and with `keep_last: 1` that file is deleted by the very next
        #: write: a race the audit thread wins on an idle machine and loses on
        #: a loaded one, leaving `fingerprint: null` in a record whose whole
        #: purpose is to say what was written (GPU-93). The config knows from
        #: the start whether anyone will ask, so it is asked from the start.
        self.fingerprints: Optional[Dict[int, str]] = (
            {} if getattr(config, "audit_log", False) else None
        )

    def save(
        self, step: int, state: Dict[str, Any], metadata: Dict[str, str]
    ) -> Dict[str, float]:
        import torch

        started = time.perf_counter()
        snapshot = _cpu_copy(state)
        snapshot["_ravex_metadata"] = dict(metadata)
        path = os.path.join(self.directory, f"step_{step:012d}.pt")
        copied = time.perf_counter()

        # Serialize writes: two concurrent torch.save calls on one disk are
        # slower than one, and ordering matters for pruning.
        self.flush()
        try:
            self._pending = self._executor.submit(self._write, torch, snapshot, path)
        except RuntimeError:
            # "cannot schedule new futures after shutdown": concurrent.futures
            # registers its own atexit hook, and by the time ours runs the pool
            # is closed. This is the checkpoint_on_exit path - the last one a
            # normally-finishing run takes - so write it here instead of losing
            # it. Nothing is racing us: the training loop is over.
            self._write(torch, snapshot, path)

        # `queue` is the previous checkpoint's `torch.save` finishing: one
        # writer thread, and `flush()` above waits for it.
        return {
            "copy": copied - started,
            "queue": time.perf_counter() - copied,
        }

    def _write(self, torch, snapshot: Dict[str, Any], path: str) -> None:
        temporary = path + ".tmp"
        try:
            torch.save(snapshot, temporary)
            os.replace(temporary, path)  # atomic: never leave a half file
            if self.fingerprints is not None:
                # Here, between the rename and the prune, because the prune
                # may delete the *previous* file — and with `keep_last: 1` the
                # audit trail would otherwise go looking for a checkpoint that
                # no longer exists. Hashing on this thread keeps the cost off
                # the training loop.
                from ravex._audit import file_fingerprint

                self.fingerprints[_step_of(path)] = file_fingerprint(path)
            self._prune()
        except Exception as exc:
            logger.error("Checkpoint write failed for %s: %s", path, exc)
            if os.path.exists(temporary):
                try:
                    os.remove(temporary)
                except OSError:
                    pass

    def _files(self):
        files = glob.glob(os.path.join(self.directory, "step_*.pt"))
        return sorted(files, key=_step_of)

    def _prune(self) -> None:
        files = self._files()
        for stale in files[: max(0, len(files) - self.keep_last)]:
            try:
                os.remove(stale)
            except OSError as exc:  # pragma: no cover - defensive
                logger.warning("Could not delete old checkpoint %s: %s", stale, exc)

    def load_latest(self) -> Optional[Dict[str, Any]]:
        files = self._files()
        if not files:
            return None
        state = _safe_load.load(files[-1])
        self._loaded_metadata[_step_of(files[-1])] = state.pop("_ravex_metadata", None) or {}
        return state

    def latest_step(self) -> Optional[int]:
        files = self._files()
        if not files:
            return None
        return _step_of(files[-1])

    def known_steps(self) -> List[int]:
        return [_step_of(path) for path in self._files()]

    def load_step(self, step: int) -> Optional[Dict[str, Any]]:
        path = os.path.join(self.directory, f"step_{step:012d}.pt")
        if not os.path.exists(path):
            return None
        state = _safe_load.load(path)
        self._loaded_metadata[step] = state.pop("_ravex_metadata", None) or {}
        return state

    def metadata_of(self, step: int) -> Dict[str, str]:
        return dict(self._loaded_metadata.get(step, {}))

    def has_checkpoint(self) -> bool:
        return bool(self._files())

    def flush(self) -> None:
        pending, self._pending = self._pending, None
        if pending is not None:
            pending.result()

    def close(self) -> None:
        self.flush()
        self._executor.shutdown(wait=True)

    def fingerprint(self, step: int) -> Tuple[Optional[str], str]:
        """SHA-256 of the checkpoint's ``.pt`` file: a commitment to every byte."""
        known = (self.fingerprints or {}).get(step)
        if known is not None:
            return known, "sha256:file"
        path = os.path.join(self.directory, f"step_{step:012d}.pt")
        if os.path.exists(path):
            from ravex._audit import file_fingerprint

            return file_fingerprint(path), "sha256:file"
        return None, "unavailable"


# ─── selection ──────────────────────────────────────────────────────


def _per_rank_config(config, per_rank: bool):
    """Give this rank a store of its own, under ``rank_<n>``.

    Per-rank checkpointing has every rank writing at once. Pointed at one
    store they would be N writers against one manifest, each reading it,
    adding itself and writing it back with no lock between them — a lost
    update every time two land together. Separate stores need no coordination
    at all, and each rank keeps the background writer, the delta chain and the
    retention it would have had on its own.

    The cost is N manifests, and a resume that has to agree on a step (see
    ``agree_on_step``).
    """
    from ravex._dist.collectives import get_rank

    if not per_rank:
        return config

    return store_config_at(config, rank_suffix(get_rank()))


def store_config_at(config, *parts: str):
    """The same config, re-rooted at ``<path>/<parts...>``.

    Both the local path and the remote prefix move together, because a store
    is one place addressed two ways and letting them drift would put a rank's
    bytes on disk under one name and in the bucket under another.

    Public because :func:`open_rank_store` needs to point a backend at a
    directory this process did not write, which is the whole of what reading a
    foreign store amounts to: the store is single-rank like every other, and
    only the path is different.
    """
    from dataclasses import replace

    suffix = "/".join(parts)
    storage = replace(
        config.storage,
        path=os.path.join(config.storage.path, *parts),
        prefix=(
            "%s/%s" % (config.storage.prefix.rstrip("/"), suffix)
            if config.storage.prefix
            else suffix
        ),
    )
    return replace(config, storage=storage)


#: The directory the outer loop's state is kept in, inside the store of the
#: checkpoints it goes with (GPU-212).
OUTER_STORE = "outer_loop"


def outer_store_config(config):
    """The config of the store an outer loop keeps its own state in.

    GPU-212. The outer parameters and the momentum change only when a round
    closes, so they are saved then, once a round, and not with the
    checkpoint: with Moonclip's deltas a checkpoint is taken at every step,
    and carrying two fp32 copies of the model in each made every step pay for
    a state that had not moved. Measured on the rendezvous tests, rounds went
    from 7 s to 9-13 s and then 40 s, and a node rejoining missed its window.

    Inside the checkpoints' store, so it goes wherever they go: a store
    restored from the bucket brings it back, a fork finds it beside the
    parent's. Its own Moonclip store and not files beside the manifest,
    because it needs what Moonclip gives a store: retention, and deletes
    mirrored to the bucket - a file per round would be a model's size twice
    over per round, kept forever.

    Every snapshot a full one, written exactly. A delta against the last
    round is a chain to keep whole for a save that happens once a round, and
    a cast from ``save_dtype`` would put the node a quantization away from
    every peer it is meant to agree with bit for bit. Enough snapshots to
    cover the steps the checkpoints' own retention keeps - one for each
    round inside it and the one before - so a fork from any step that is
    still there finds the round it belongs to. With ``outer_round_seconds``
    a round may be shorter than ``outer_inner_steps``, and then the oldest
    of those steps can be past what is kept; a fork from there starts the
    outer loop from the weights, as one from a checkpoint without the state
    does, and says so.
    """
    from dataclasses import replace

    if config.delta:
        window = config.checkpoint_every + 1
    else:
        window = config.checkpoint_every * max(int(config.keep_last), 1)
    per_round = max(int(config.outer_inner_steps), 1)
    if config.outer_auto_steps:
        # H may come down to its floor (GPU-231), and the rounds inside the
        # window are counted at the shortest a round can be.
        per_round = min(per_round, max(int(config.outer_min_inner_steps), 1))
    rounds = -(-window // per_round) + 1
    return replace(
        store_config_at(config, OUTER_STORE),
        delta=False,
        save_dtype=None,
        keep_base_in_memory=False,
        keep_last=max(rounds, 2),
        audit_log=False,
        fork_from=None,
    )


def rank_suffix(rank: int) -> str:
    """The directory one rank's store lives in, under the configured path."""
    return "rank_%d" % rank


def per_rank_store_path(config, rank: int) -> str:
    """Where one rank's store is on this machine.

    Only meaningful for local storage; the caller is expected to have checked.
    Here rather than rebuilt by callers so the layout has one definition — the
    resume diagnosis and the owner record both need it, and a second copy of
    ``rank_%d`` is a second thing to keep in step with ``_per_rank_config``.
    """
    return os.path.join(config.storage.path, rank_suffix(rank))


def visible_rank_stores(config) -> "set[int]":
    """Which ranks' per-rank stores this machine can actually reach.

    Reads the directory names only — ``rank_<n>`` as written by
    ``_per_rank_config`` — and never opens a store. What is in them is each
    rank's own business, and asking would mean constructing a backend per
    foreign store just to answer a question about topology.

    Empty for remote storage, and deliberately so: every node sees the same
    bucket there, so "what I can reach" carries no information. It is only the
    local case where two machines hold different halves of one checkpoint.
    """
    if config.storage.is_remote:
        return set()

    base = config.storage.path
    try:
        entries = os.listdir(base)
    except OSError:
        # No directory yet is the ordinary first-run case, not a failure.
        return set()

    found = set()
    for name in entries:
        if not name.startswith("rank_"):
            continue
        try:
            rank = int(name[len("rank_") :])
        except ValueError:
            continue
        path = os.path.join(base, name)
        try:
            if os.path.isdir(path) and os.listdir(path):
                found.add(rank)
        except OSError:
            continue
    return found


def replica_store_path(config, rank: int) -> str:
    """Where a copy of another rank's store lands on this machine.

    Under ``replica/`` rather than beside the real stores: everything that
    scans for ``rank_<n>`` is asking "what does this machine own", and a copy
    answering that question would be read as an original.
    """
    from ravex._dist.replication import REPLICA_DIR

    return os.path.join(config.storage.path, REPLICA_DIR, rank_suffix(rank))


def visible_replica_stores(config) -> "set[int]":
    """Which ranks this machine holds a *copy* of.

    Separate from :func:`visible_rank_stores` because the two answer different
    questions. "Rank 2's store is not here" and "rank 2's store is not here but
    its copy is" lead to opposite conclusions — the first is a checkpoint that
    cannot be reached, the second is one that can.
    """
    from ravex._dist.replication import REPLICA_DIR

    if config.storage.is_remote:
        return set()

    base = os.path.join(config.storage.path, REPLICA_DIR)
    try:
        entries = os.listdir(base)
    except OSError:
        return set()

    found = set()
    for name in entries:
        if not name.startswith("rank_"):
            continue
        try:
            rank = int(name[len("rank_") :])
        except ValueError:
            continue
        path = os.path.join(base, name)
        try:
            if os.path.isdir(path) and os.listdir(path):
                found.add(rank)
        except OSError:
            continue
    return found


def visible_store_owners(config) -> "dict[int, dict]":
    """:func:`visible_rank_stores`, plus who wrote each one.

    The record is what turns "rank 2's store is not here" into "rank 2's store
    was written on node0, which is not running rank 2 now" — the difference
    between knowing something is wrong and knowing where to look. Missing or
    unreadable records map to an empty dict: the store is still present, and
    saying so with less detail beats not mentioning it.
    """
    from ravex._dist.identity import read_owner

    return {
        rank: (read_owner(per_rank_store_path(config, rank)) or {})
        for rank in visible_rank_stores(config)
    }


def open_rank_store(config, rank: int) -> Optional[CheckpointBackend]:
    """A handle on some *other* rank's per-rank store, or None if unreachable.

    The seam :func:`visible_rank_stores` declined to open. It answers "does
    ``rank_<q>`` exist on this machine" by reading directory names, on the
    grounds that opening a store to answer a question about topology is a lot
    of machinery for a small fact. Resharding needs the bytes, so this is where
    the store gets opened — and it needs nothing new underneath: every per-rank
    store is an ordinary single-rank store (``world_size=1, rank=0``, see
    :class:`MoonclipBackend`) and the only thing that differs is the path.

    Falls back to a *complete* copy under ``replica/`` when the original is not
    here, which is what makes a shrink survivable at all: after losing a
    machine, the shard it wrote exists only as the copy a neighbour holds. A
    copy caught mid-transfer is not offered — it is bytes, and it is not a
    checkpoint.

    Read-only by intent, not by enforcement: the backend it returns can write,
    and nothing here should. The caller closes it.
    """
    if config.storage.is_remote:
        # Every node already sees every store, so there is no foreign store to
        # open — `get_backend` on the ordinary per-rank path reaches it.
        return None

    from ravex._dist.replication import REPLICA_DIR, replica_is_complete

    direct = per_rank_store_path(config, rank)
    if os.path.isdir(direct) and os.listdir(direct):
        return get_backend(store_config_at(config, rank_suffix(rank)))

    copy = replica_store_path(config, rank)
    if os.path.isdir(copy) and os.listdir(copy) and replica_is_complete(copy):
        return get_backend(store_config_at(config, REPLICA_DIR, rank_suffix(rank)))

    return None


def reachable_rank_stores(config, ranks: Iterable[int]) -> "set[int]":
    """Which of ``ranks`` this machine could open, original or complete copy.

    Cheaper than opening them and the same verdict, so the reshard can decide
    whether it is possible before it starts reading tensors. Deciding late is
    the expensive kind of failure here: half the shards are in memory by then.
    """
    from ravex._dist.replication import replica_is_complete

    if config.storage.is_remote:
        return set(ranks)

    found = set()
    for rank in ranks:
        direct = per_rank_store_path(config, rank)
        try:
            if os.path.isdir(direct) and os.listdir(direct):
                found.add(rank)
                continue
        except OSError:  # pragma: no cover - a directory that vanished
            pass
        copy = replica_store_path(config, rank)
        try:
            if os.path.isdir(copy) and os.listdir(copy) and replica_is_complete(copy):
                found.add(rank)
        except OSError:  # pragma: no cover - a directory that vanished
            continue
    return found


def get_backend(config, per_rank: bool = False) -> CheckpointBackend:
    """Build the configured backend, falling back to ``torch_save``.

    The fallback is for a Moonclip that is missing, or that will not start
    on a store holding nothing yet. One that is installed but older than
    :data:`MOONCLIP_FLOOR` raises :class:`MoonclipTooOld` instead (GPU-400),
    and one that will not open a store with checkpoints in it raises too
    (GPU-618): that store is the run's history.

    A missing or broken Moonclip must never stop a training run: the whole
    proposition is that Ravex is invisible when it works and harmless when
    it does not.

    ``per_rank`` gives this rank a store of its own. The caller decides, not
    the config: whether per-rank checkpointing is actually in force depends on
    the model as well as the setting, and the store has to match what gets
    written into it.
    """
    config = _per_rank_config(config, per_rank)
    name = config.backend

    if name == "moonclip":
        try:
            return MoonclipBackend(config)
        except MoonclipTooOld:
            # Installed and too old is not missing (GPU-400): said, not
            # papered over with torch.save.
            raise
        except ImportError:
            if config.storage.is_remote:
                raise RemoteNeedsMoonclip(
                    "This run's checkpoints go to a bucket, which Moonclip writes, and "
                    "Moonclip is not installed (pip install 'ravex[moonclip]')"
                ) from None
            logger.warning("Moonclip is not installed - falling back to torch.save")
        except Exception as exc:
            if config.storage.is_remote:
                raise RemoteNeedsMoonclip(
                    "This run's checkpoints go to a bucket, and Moonclip could not open it (%s)" % exc
                ) from exc
            if _holds_anything(config.storage.path):
                # A store with checkpoints in it that will not open is this
                # run's history, and torch.save finds none of it: the run
                # would train again from step 0 beside it (GPU-618).
                raise RuntimeError(
                    "Moonclip could not open this run's store at %s (%s). Stopping "
                    "instead of starting from scratch with torch.save beside it"
                    % (config.storage.path, exc)
                ) from exc
            logger.warning("Moonclip backend unavailable (%s) - falling back", exc)
        return TorchSaveBackend(config)

    if name in ("torch_save", "torch"):
        return TorchSaveBackend(config)

    # `RavexConfig` replaces a name it does not know; one reaching here was set
    # on a config by hand, and guessing a store for it is how a run resumes
    # nothing (GPU-618).
    raise ValueError("Unknown checkpoint backend %r: 'moonclip' or 'torch_save'" % name)


def _holds_anything(path: str) -> bool:
    try:
        return bool(os.listdir(path))
    except OSError:
        return False
