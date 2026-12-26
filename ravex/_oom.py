"""In-run automatic OOM recovery (GPU-591).

When an out-of-memory error hits mid-run, Ravex coordinates across ranks (when
distributed) and steps down a deterministic ladder of memory-saving measures on
the same machine instead of crashing:

1. ``activation_checkpointing`` — bit-identical, applied to the largest
   ``nn.ModuleList`` with at least two blocks via non-reentrant checkpointing
   (``use_reentrant=False``).
2. ``split_2`` / ``split_4`` / ``split_8`` — micro-batch splitting with loss
   scaled by ``1 / N`` and deferred ``zero_grad`` / ``clip_grad_norm_`` /
   ``optimizer.step`` / scheduler / scaler calls. Opt-in only
   (``split_on_oom=True``) because dividing loss by ``N`` is exact only for
   packed fixed-length token batches with a mean reduction.
3. ``optimizer_cpu_offload`` — keeps optimizer state tensors on CPU between
   steps, moving them to the parameter device only during ``optimizer.step()``.
4. Clean stop — records structured diagnostics in ``status.json`` under
   ``failure`` and leaves the last valid checkpoint intact.

Phase safety:
- OOM during ``forward`` or ``backward`` leaves weights and optimizer state
  untouched: Ravex rewinds consumed samplers to the first batch whose gradients
  no step has applied yet, restores the RNG from before it, clears gradients and allocator cache, captures live
  state in memory, and re-enters the ``train_loop`` on the next rung.
- OOM during ``optimizer_step`` may have partially updated weights or moments:
  Ravex NEVER saves an exit checkpoint and NEVER resumes from in-memory state.
  It rolls back to the last checkpoint on disk (``force_resume=True``), or
  stops cleanly without writing if no disk checkpoint exists.

This module MUST NOT import ``torch`` at top level so ``import ravex`` keeps
its lightweight import footprint.
"""

from __future__ import annotations

import gc
import logging
import os
import re
import types
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger("ravex")

#: Ordered escalation ladder. Order matters: lossless measures first,
#: opt-in micro-batch splits next, CPU offload last.
RUNG_ORDER: Tuple[str, ...] = (
    "activation_checkpointing",
    "split_2",
    "split_4",
    "split_8",
    "optimizer_cpu_offload",
)

SPLIT_RUNGS: Dict[str, int] = {
    "split_2": 2,
    "split_4": 4,
    "split_8": 8,
}

#: Phase severity ordering. When ranks disagree on where OOM occurred, the
#: highest-severity phase wins (``optimizer_step`` forces disk rollback).
PHASE_ORDER: Dict[str, int] = {
    "idle": 0,
    "forward": 1,
    "backward": 2,
    "optimizer_step": 3,
}
PHASE_FROM_CODE: Dict[int, str] = {v: k for k, v in PHASE_ORDER.items()}

#: Prefix on the rendezvous store for OOM coordination.
OOM_ALARM_KEY = "ravex/gpu591/oom/alarm"

_SHORTFALL_RE = re.compile(r"Tried to allocate\s+([0-9.]+)\s*(GiB|MiB|KiB|B)", re.IGNORECASE)
_UNITS = {"b": 1, "kib": 1024, "mib": 1024**2, "gib": 1024**3}

_OOM_FRAGMENTS = (
    "out of memory",
    "cuda error: out of memory",
    "cublas_status_alloc_failed",
    "oom",
)


class _PeerOOM(BaseException):
    """Raised on a rank that did not OOM itself when a peer announced one."""

    def __init__(self, message: str = "peer reported OOM", phase: str = "idle", step: int = 0) -> None:
        super().__init__(message)
        self.phase = phase
        self.step = step


@dataclass
class OOMLadderState:
    """State carried across in-process recovery re-entries of ``train_loop``."""

    rungs: List[str] = field(default_factory=list)
    generation: int = 0
    last_phase: Optional[str] = None
    last_step: Optional[int] = None
    last_shortfall_bytes: int = 0
    last_message: str = ""

    def copy_with_rung(
        self,
        rung: str,
        *,
        phase: str,
        step: int,
        shortfall_bytes: int,
        message: str,
    ) -> "OOMLadderState":
        rungs = list(self.rungs)
        if rung not in rungs:
            rungs.append(rung)
        return OOMLadderState(
            rungs=rungs,
            generation=self.generation + 1,
            last_phase=phase,
            last_step=step,
            last_shortfall_bytes=shortfall_bytes,
            last_message=message,
        )

    @property
    def split_pieces(self) -> int:
        pieces = 1
        for rung in self.rungs:
            if rung in SPLIT_RUNGS:
                pieces = max(pieces, SPLIT_RUNGS[rung])
        return pieces

    @property
    def activation_checkpointing(self) -> bool:
        return "activation_checkpointing" in self.rungs

    @property
    def optimizer_cpu_offload(self) -> bool:
        return "optimizer_cpu_offload" in self.rungs


def is_oom_error(exc: BaseException) -> bool:
    """Return True if ``exc`` is a PyTorch/CUDA out-of-memory error.

    Checks ``torch.OutOfMemoryError`` lazily without forcing a ``torch`` import
    if ``torch`` has not been imported yet.
    """
    if isinstance(exc, _PeerOOM):
        return True
    import sys

    torch = sys.modules.get("torch")
    if torch is not None:
        oom_cls = getattr(torch, "OutOfMemoryError", None)
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
        cuda_oom = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
        if cuda_oom is not None and isinstance(exc, cuda_oom):
            return True
    if isinstance(exc, MemoryError):
        return True
    if isinstance(exc, RuntimeError):
        text = str(exc).lower()
        return any(fragment in text for fragment in ("out of memory", "cublas_status_alloc_failed"))
    return False


def parse_oom_shortfall_bytes(message: str) -> int:
    """Extract requested allocation size in bytes from a PyTorch OOM message."""
    match = _SHORTFALL_RE.search(message or "")
    if not match:
        return 0
    try:
        amount = float(match.group(1))
        unit = match.group(2).lower()
        return int(amount * _UNITS.get(unit, 1))
    except (ValueError, KeyError):
        return 0


def configure_cuda_allocator() -> Optional[str]:
    """Enable ``expandable_segments:True`` when no allocator config is set.

    Checks both ``PYTORCH_CUDA_ALLOC_CONF`` and the newer ``PYTORCH_ALLOC_CONF``
    so user/platform choices always win. Returns the value written, or ``None``.
    """
    if os.environ.get("PYTORCH_CUDA_ALLOC_CONF") or os.environ.get("PYTORCH_ALLOC_CONF"):
        return None
    try:
        import sys

        torch = sys.modules.get("torch")
        if torch is None:
            import torch  # noqa: F401
        if not torch.cuda.is_available():
            return None
    except Exception:
        return None
    value = "expandable_segments:True"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = value
    logger.info("Set PYTORCH_CUDA_ALLOC_CONF=%s to reduce CUDA fragmentation", value)
    return value


def find_checkpointable_blocks(model: Any) -> Optional[Any]:
    """Find the largest ``nn.ModuleList`` with at least two blocks in ``model``."""
    try:
        import torch
    except Exception:
        return None
    best = None
    best_score = (-1, -1)
    root = model
    if hasattr(root, "module") and isinstance(root.module, torch.nn.Module):
        root = root.module
    if not isinstance(root, torch.nn.Module):
        return None
    for module in root.modules():
        if isinstance(module, torch.nn.ModuleList) and len(module) >= 2:
            params = sum(p.numel() for p in module.parameters())
            score = (params, len(module))
            if score > best_score:
                best_score = score
                best = module
    return best


def apply_activation_checkpointing(model: Any) -> List[Tuple[Any, bool, Any]]:
    """Wrap each child block of the largest ``nn.ModuleList`` with non-reentrant AC.

    Returns an undo list of ``(block, had_own_forward, original_forward)`` tuples
    so teardown can restore every module cleanly.
    """
    blocks = find_checkpointable_blocks(model)
    if blocks is None:
        return []
    import torch
    from torch.utils.checkpoint import checkpoint as torch_checkpoint

    undo: List[Tuple[Any, bool, Any]] = []
    for block in blocks:
        if getattr(block, "_ravex_ac_wrapped", False):
            continue
        had_own = "forward" in block.__dict__
        orig_forward = block.__dict__["forward"] if had_own else block.forward

        def make_wrapped(fn: Callable[..., Any], mod: Any) -> Callable[..., Any]:
            def wrapped(*args: Any, **kwargs: Any) -> Any:
                if not getattr(mod, "training", False) or not torch.is_grad_enabled():
                    return fn(*args, **kwargs)
                return torch_checkpoint(fn, *args, use_reentrant=False, **kwargs)

            return wrapped

        block.forward = make_wrapped(orig_forward, block)
        setattr(block, "_ravex_ac_wrapped", True)
        undo.append((block, had_own, orig_forward))
    if undo:
        logger.info(
            "OOM recovery: enabled activation checkpointing (use_reentrant=False) on %d blocks",
            len(undo),
        )
    return undo


def _undo_activation_checkpointing(undo: List[Tuple[Any, bool, Any]]) -> None:
    for block, had_own, orig_forward in reversed(undo):
        try:
            if had_own:
                block.forward = orig_forward
            else:
                block.__dict__.pop("forward", None)
            if hasattr(block, "_ravex_ac_wrapped"):
                delattr(block, "_ravex_ac_wrapped")
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("Could not restore forward on %s: %s", type(block).__name__, exc)


def _is_tensor(obj: Any) -> bool:
    import sys

    torch = sys.modules.get("torch")
    return torch is not None and isinstance(obj, torch.Tensor)


def batch_size_of(batch: Any) -> Optional[int]:
    """Infer the leading batch dimension of a tensor, sequence, or mapping batch."""
    if _is_tensor(batch):
        return int(batch.shape[0]) if batch.ndim >= 1 else None
    if isinstance(batch, dict):
        sizes = [batch_size_of(v) for v in batch.values() if _is_tensor(v) and v.ndim >= 1]
        if not sizes:
            return None
        return sizes[0] if all(s == sizes[0] for s in sizes) else None
    if isinstance(batch, (tuple, list)) and batch:
        for item in batch:
            size = batch_size_of(item)
            if size is not None:
                return size
    return None


def split_batch(batch: Any, n: int) -> Optional[List[Any]]:
    """Split ``batch`` into ``n`` equal micro-batches along dimension 0.

    Returns ``None`` if the batch is not cleanly divisible by ``n`` or contains
    unsupported structures.
    """
    if n <= 1:
        return [batch]
    if _is_tensor(batch):
        if batch.ndim < 1 or batch.shape[0] < n or batch.shape[0] % n != 0:
            return None
        return list(batch.chunk(n, dim=0))
    if isinstance(batch, tuple):
        parts = [split_batch(item, n) for item in batch]
        if any(p is None for p in parts):
            return None
        return [tuple(p[i] for p in parts if p is not None) for i in range(n)]
    if isinstance(batch, list):
        parts = [split_batch(item, n) for item in batch]
        if any(p is None for p in parts):
            return None
        return [[p[i] for p in parts if p is not None] for i in range(n)]
    if isinstance(batch, dict):
        if not batch:
            return None
        split_values: Dict[Any, List[Any]] = {}
        for key, value in batch.items():
            if _is_tensor(value):
                chunked = split_batch(value, n)
                if chunked is None:
                    return None
                split_values[key] = chunked
            else:
                split_values[key] = [value] * n
        return [{key: split_values[key][i] for key in batch} for i in range(n)]
    return None


def _offload_optimizer_state_to_cpu(optimizer: Any, torch: Any) -> Dict[Tuple[int, Any], Any]:
    """Move non-CPU tensors in ``optimizer.state`` to CPU, returning original devices."""
    devices: Dict[Tuple[int, Any], Any] = {}
    state = getattr(optimizer, "state", None)
    if not isinstance(state, dict):
        return devices
    for param, entry in state.items():
        if not isinstance(entry, dict):
            continue
        for key, value in list(entry.items()):
            if isinstance(value, torch.Tensor) and value.device.type != "cpu":
                devices[(id(param), key)] = value.device
                entry[key] = value.to("cpu", non_blocking=False)
    return devices


def _restore_optimizer_state_devices(
    optimizer: Any,
    devices: Dict[Tuple[int, Any], Any],
    torch: Any,
) -> None:
    state = getattr(optimizer, "state", None)
    if not isinstance(state, dict):
        return
    for param, entry in state.items():
        if not isinstance(entry, dict):
            continue
        param_device = getattr(param, "device", None)
        for key, value in list(entry.items()):
            if not isinstance(value, torch.Tensor):
                continue
            target = devices.get((id(param), key))
            if target is not None and value.device != target:
                entry[key] = value.to(target, non_blocking=False)
            elif (
                target is None
                and param_device is not None
                and param_device.type != "cpu"
                and value.ndim > 0
                and value.device != param_device
            ):
                entry[key] = value.to(param_device, non_blocking=False)


def _clear_cuda_cache() -> None:
    try:
        import sys

        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _zero_optimizer_grads(optimizers: List[Any]) -> None:
    for opt in optimizers:
        try:
            opt.zero_grad(set_to_none=True)
        except TypeError:
            try:
                opt.zero_grad()
            except Exception:
                pass
        except Exception:
            pass


def _distributed_context() -> Tuple[bool, int, int]:
    try:
        from ravex._dist.collectives import get_rank, get_world_size

        world = get_world_size()
        return world > 1, get_rank(), world
    except Exception:
        return False, 0, 1


class OOMRecoveryController:
    """Tracks execution phase, applies active memory rungs, and coordinates OOM recovery."""

    def __init__(self, runtime: Any) -> None:
        self._rt = runtime
        self.state: OOMLadderState = runtime._oom_state or OOMLadderState()
        self.phase: str = "idle"
        self._piece: int = 0
        self._pieces_total: int = 1
        self._pre_batch_rng: Optional[Dict[str, Any]] = None
        #: One entry per batch drawn since the gradients were last empty: with
        #: gradient accumulation a recovery drops all of them, so it has to
        #: draw all of them again.
        self._batch_consumed_loaders: List[Any] = []
        self._grads_held: bool = False
        self._last_batch_size: Optional[int] = None
        self._headroom_warned: bool = False
        self._ac_applied: bool = False
        self._offload_applied: bool = False
        self._ac_undo: List[Tuple[Any, bool, Any]] = []
        self._opt_guard_undo: List[Tuple[Any, bool, Any]] = []
        self._saved_opt_devices: Dict[int, Dict[Tuple[int, Any], Any]] = {}
        self.failure_report: Optional[Dict[str, Any]] = None
        self._split_warned: bool = False

    # ─── active ladder helpers ──────────────────────────────────────

    @property
    def active_rungs(self) -> List[str]:
        return list(self.state.rungs)

    @property
    def split_pieces(self) -> int:
        return self.state.split_pieces

    @property
    def is_first_piece(self) -> bool:
        return self._piece == 0

    @property
    def is_last_piece(self) -> bool:
        return self._piece >= max(1, self._pieces_total) - 1

    def should_defer_step(self) -> bool:
        """True during non-final micro-batches when batch splitting is active."""
        return self._pieces_total > 1 and not self.is_last_piece

    def should_suppress_zero_grad(self) -> bool:
        """True after the first micro-batch so gradients accumulate."""
        return self._pieces_total > 1 and self._piece > 0

    def backward_scale(self) -> float:
        """Loss/gradient scaling factor for the current micro-batch."""
        if self._pieces_total > 1:
            return 1.0 / float(self._pieces_total)
        return 1.0

    def set_piece(self, index: int, total: int) -> None:
        self._piece = int(index)
        self._pieces_total = max(1, int(total))

    def reset_piece(self) -> None:
        self._piece = 0
        self._pieces_total = 1

    def warn_unsplit_once(self, batch: Any, wanted: int) -> None:
        if not self._split_warned:
            self._split_warned = True
            logger.warning(
                "OOM recovery: cannot split batch of size %s into %d micro-batches; running unsplit",
                batch_size_of(batch),
                wanted,
            )

    # ─── phase & batch bookkeeping ──────────────────────────────────

    def enter_phase(self, phase: str) -> None:
        self.phase = phase

    def leave_phase(self) -> None:
        self.phase = "idle"

    def note_step_mutated(self) -> None:
        """Record that ``optimizer.step()`` completed for this iteration."""
        self.phase = "idle"
        self.reset_piece()
        self._grads_held = False
        # These batches are in the weights: an OOM from here on repeats none.
        self._batch_consumed_loaders = []
        self._pre_batch_rng = None

    def note_backward(self) -> None:
        """Record that gradients wait for a step the next batches may still add to."""
        self._grads_held = True

    def note_zero_grad(self) -> None:
        """Record that the gradients were dropped, by a step or without one."""
        self._grads_held = False

    def note_batch_start(self, batch: Any, tracked_sampler: Any = None) -> None:
        """Snapshot batch size, sampler reference, and RNG before a batch runs."""
        size = batch_size_of(batch)
        if size is not None:
            self._last_batch_size = size
        self.phase = "forward"
        drawn = [tracked_sampler] if tracked_sampler is not None else []
        if self._grads_held:
            # Mid-accumulation: the RNG to go back to is the first batch's.
            self._batch_consumed_loaders += drawn
            return
        self._batch_consumed_loaders = drawn
        if self._rt.config.oom_recovery and self._rt.config.track_rng:
            try:
                import torch

                self._pre_batch_rng = self._rt.registry._collect_rng(torch)
            except Exception:
                self._pre_batch_rng = None
        else:
            self._pre_batch_rng = None

    def check_startup_headroom(self) -> None:
        """Warn once during steps 1-3 if CUDA peak memory leaves thin headroom."""
        if self._headroom_warned:
            return
        margin = float(self._rt.config.oom_memory_margin)
        if margin <= 0.0:
            return
        step = self._rt.registry.step_count
        if step < 1 or step > 3:
            return
        try:
            import torch

            if not torch.cuda.is_available():
                return
            device = torch.cuda.current_device()
            total = int(torch.cuda.get_device_properties(device).total_memory)
            if total <= 0:
                return
            peak = int(torch.cuda.max_memory_allocated(device))
            headroom = (total - peak) / float(total)
            if headroom < margin:
                self._headroom_warned = True
                logger.warning(
                    "Low CUDA memory headroom at step %d: %.1f%% free (peak %.2f GiB / %.2f GiB, margin %.1f%%)",
                    step,
                    headroom * 100.0,
                    peak / float(1024**3),
                    total / float(1024**3),
                    margin * 100.0,
                )
        except Exception:
            pass

    # ─── applying & uninstalling active rungs ───────────────────────

    def apply_active_rungs(self) -> None:
        """Ensure active recovery rungs and optimizer guards are applied to live objects."""
        if not self._rt.config.oom_recovery:
            return
        for optimizer in list(self._rt.registry.optimizers):
            self.install_optimizer_guard(optimizer)
        if self.state.activation_checkpointing and not self._ac_applied:
            for model in self._rt.registry._root_models():
                undo = apply_activation_checkpointing(model)
                if undo:
                    self._ac_undo.extend(undo)
            if self._ac_undo:
                self._ac_applied = True
        if self.state.optimizer_cpu_offload and not self._offload_applied:
            try:
                import torch

                for optimizer in self._rt.registry.optimizers:
                    devices = _offload_optimizer_state_to_cpu(optimizer, torch)
                    self._saved_opt_devices[id(optimizer)] = devices
                    setattr(optimizer, "_ravex_oom_offload", True)
                _clear_cuda_cache()
                self._offload_applied = True
                logger.info(
                    "OOM recovery: enabled optimizer state CPU offload on %d optimizer(s)",
                    len(self._rt.registry.optimizers),
                )
            except Exception as exc:
                logger.warning("OOM recovery: could not offload optimizer state to CPU: %s", exc)

    def install_optimizer_guard(self, optimizer: Any) -> None:
        """Wrap ``optimizer.step`` for phase tracking, micro-batch deferral, and CPU offload."""
        if getattr(optimizer, "_ravex_oom_guarded", None) is self:
            return
        had_own = "step" in optimizer.__dict__
        orig_step = optimizer.__dict__["step"] if had_own else optimizer.step
        ctrl = self

        def guarded_step(_self: Any, *args: Any, **kwargs: Any) -> Any:
            if ctrl.should_defer_step():
                return None
            offload = bool(getattr(optimizer, "_ravex_oom_offload", False))
            ctrl.enter_phase("optimizer_step")
            devices: Optional[Dict[Tuple[int, Any], Any]] = None
            torch_mod = None
            if offload:
                import torch

                torch_mod = torch
                devices = ctrl._saved_opt_devices.get(id(optimizer), {})
                _restore_optimizer_state_devices(optimizer, devices, torch)
            try:
                result = orig_step(*args, **kwargs)
            except BaseException as exc:
                # Keep phase == "optimizer_step" on OOM so prepare_recovery rolls back to disk.
                if not is_oom_error(exc):
                    ctrl.leave_phase()
                raise
            else:
                if offload and torch_mod is not None:
                    new_devices = _offload_optimizer_state_to_cpu(optimizer, torch_mod)
                    ctrl._saved_opt_devices.setdefault(id(optimizer), {}).update(new_devices)
                    _clear_cuda_cache()
                ctrl.leave_phase()
                return result

        # Bind as a MethodType so torch.optim.lr_scheduler.patch_track_step_called
        # can read optimizer.step.__func__.
        optimizer.step = types.MethodType(guarded_step, optimizer)
        setattr(optimizer, "_ravex_oom_guarded", self)
        self._opt_guard_undo.append((optimizer, had_own, orig_step))

    def uninstall(self) -> None:
        """Undo every activation-checkpointing and optimizer wrapper installed by this controller."""
        _undo_activation_checkpointing(self._ac_undo)
        self._ac_undo.clear()
        self._ac_applied = False
        for optimizer, had_own, orig_step in reversed(self._opt_guard_undo):
            try:
                if had_own:
                    optimizer.step = orig_step
                else:
                    optimizer.__dict__.pop("step", None)
                if hasattr(optimizer, "_ravex_oom_guarded"):
                    delattr(optimizer, "_ravex_oom_guarded")
                if hasattr(optimizer, "_ravex_oom_offload"):
                    delattr(optimizer, "_ravex_oom_offload")
            except Exception as exc:  # pragma: no cover - defensive
                logger.debug("Could not restore optimizer.step: %s", exc)
        self._opt_guard_undo.clear()
        self._saved_opt_devices.clear()
        self._offload_applied = False

    # ─── multi-rank alarm & agreement ───────────────────────────────

    def _alarm_key(self) -> str:
        return f"{OOM_ALARM_KEY}/{self.state.generation}"

    def _store(self) -> Any:
        try:
            from ravex._dist.agreement import rendezvous_store

            return rendezvous_store()
        except Exception:
            return None

    def announce_local_oom(self, phase: str, shortfall_bytes: int = 0) -> None:
        is_dist, rank, _world = _distributed_context()
        if not is_dist:
            return
        store = self._store()
        if store is None:
            return
        try:
            import json

            payload = {
                "rank": rank,
                "step": int(self._rt.registry.step_count),
                "phase": phase,
                "shortfall": int(shortfall_bytes),
            }
            store.set(self._alarm_key(), json.dumps(payload).encode("utf-8"))
        except Exception as exc:
            logger.debug("Could not announce OOM on rendezvous store: %s", exc)

    def check_peer_oom(self) -> None:
        """Fast store check (~80 us when clear). Raises ``_PeerOOM`` if a peer OOMed."""
        if not self._rt.config.oom_recovery:
            return
        is_dist, _rank, _world = _distributed_context()
        if not is_dist:
            return
        store = self._store()
        if store is None:
            return
        key = self._alarm_key()
        try:
            if not store.check([key]):
                return
            import json

            raw = store.get(key)
            data = json.loads(raw.decode("utf-8")) if raw else {}
        except Exception:
            return
        raise _PeerOOM(
            f"rank {data.get('rank', '?')} hit OOM during {data.get('phase', 'unknown')} "
            f"at step {data.get('step', '?')}",
            phase=str(data.get("phase", "idle")),
            step=int(data.get("step", 0)),
        )

    def _eligible_mask(self) -> int:
        """Bitmask of rungs in ``RUNG_ORDER`` that are unused and runnable locally."""
        mask = 0
        active = set(self.state.rungs)
        split_allowed = bool(self._rt.config.split_on_oom)
        has_blocks = any(
            find_checkpointable_blocks(m) is not None for m in self._rt.registry._root_models()
        )
        batch_size = self._last_batch_size
        for index, rung in enumerate(RUNG_ORDER):
            if rung in active:
                continue
            if rung == "activation_checkpointing":
                if not has_blocks:
                    continue
            elif rung in SPLIT_RUNGS:
                if not split_allowed:
                    continue
                pieces = SPLIT_RUNGS[rung]
                if batch_size is not None and (batch_size < pieces or batch_size % pieces != 0):
                    continue
            elif rung == "optimizer_cpu_offload":
                if not self._rt.registry.optimizers:
                    continue
            mask |= 1 << index
        return mask

    def _pick_from_mask(self, mask: int) -> Optional[str]:
        for index, rung in enumerate(RUNG_ORDER):
            if mask & (1 << index):
                return rung
        return None

    def coordinate_recovery(
        self,
        local_phase: str,
        local_shortfall: int,
    ) -> Tuple[str, Optional[str], int]:
        """Agree across ranks on severity phase, next rung, and max shortfall."""
        local_code = PHASE_ORDER.get(local_phase, 0)
        local_mask = self._eligible_mask()
        local_step = int(self._rt.registry.step_count)
        is_dist, rank, world = _distributed_context()
        if not is_dist:
            return local_phase, self._pick_from_mask(local_mask), local_shortfall

        store = self._store()
        if store is not None:
            try:
                from ravex._dist.agreement import all_gather_scalar

                gen = self.state.generation
                codes = all_gather_scalar(f"oom_phase_{gen}", local_code, rank, world, store)
                masks = all_gather_scalar(f"oom_mask_{gen}", local_mask, rank, world, store)
                shortfalls = all_gather_scalar(
                    f"oom_shortfall_{gen}", int(local_shortfall), rank, world, store
                )
                steps = all_gather_scalar(f"oom_step_{gen}", local_step, rank, world, store)
                if (
                    codes is not None
                    and masks is not None
                    and shortfalls is not None
                    and steps is not None
                ):
                    agreed_code = max(int(c) for c in codes)
                    if len({int(s) for s in steps}) > 1:
                        agreed_code = max(agreed_code, PHASE_ORDER["optimizer_step"])
                    common_mask = int(masks[0])
                    for m in masks[1:]:
                        common_mask &= int(m)
                    max_shortfall = max(int(s) for s in shortfalls)
                    return (
                        PHASE_FROM_CODE.get(agreed_code, "idle"),
                        self._pick_from_mask(common_mask),
                        max_shortfall,
                    )
            except Exception as exc:
                logger.warning("Store OOM agreement failed (%s); falling back to collectives", exc)

        try:
            from ravex._dist.collectives import gather_objects

            entries = gather_objects(
                {
                    "phase": local_code,
                    "mask": local_mask,
                    "shortfall": int(local_shortfall),
                    "step": local_step,
                }
            )
            if entries:
                agreed_code = max(int(e["phase"]) for e in entries)
                if len({int(e.get("step", local_step)) for e in entries}) > 1:
                    agreed_code = max(agreed_code, PHASE_ORDER["optimizer_step"])
                common_mask = int(entries[0]["mask"])
                for e in entries[1:]:
                    common_mask &= int(e["mask"])
                max_shortfall = max(int(e["shortfall"]) for e in entries)
                return (
                    PHASE_FROM_CODE.get(agreed_code, "idle"),
                    self._pick_from_mask(common_mask),
                    max_shortfall,
                )
        except Exception as exc:
            logger.warning("Collective OOM agreement failed (%s); using local decision", exc)

        return local_phase, self._pick_from_mask(local_mask), local_shortfall

    # ─── recovery entrypoint ────────────────────────────────────────

    def _has_disk_checkpoint(self) -> bool:
        try:
            if not self._rt._ensure_backend():
                return False
            backend = self._rt._backend
            if backend is None:
                return False
            try:
                # The step that ran out of memory can come right after a save:
                # a first checkpoint still being written is one to go back to.
                backend.flush()
            except Exception as exc:
                logger.warning("OOM recovery: the save in progress failed: %s", exc)
            return bool(backend.has_checkpoint())
        except Exception:
            return False

    def prepare_recovery(
        self,
        exc: BaseException,
    ) -> Tuple[str, Optional[OOMLadderState], Optional[Dict[str, Any]], bool]:
        """Decide how to handle an OOM exception.

        Returns ``(action, next_oom_state, next_in_memory_state, force_resume)``:
        - ``action == "recover"``: tear down and re-enter ``train_loop`` with
          the returned state/rung (and ``force_resume=True`` on disk rollback).
        - ``action == "stop"``: rungs exhausted or unsafe rollback; re-raise
          after writing ``status.json["failure"]``.
        """
        is_peer = isinstance(exc, _PeerOOM)
        local_phase = "idle" if is_peer else self.phase
        message = str(exc)
        local_shortfall = 0 if is_peer else parse_oom_shortfall_bytes(message)

        if not is_peer:
            self.announce_local_oom(local_phase, local_shortfall)

        agreed_phase, next_rung, shortfall = self.coordinate_recovery(local_phase, local_shortfall)
        step = int(self._rt.registry.step_count)

        _zero_optimizer_grads(list(self._rt.registry.optimizers))
        gc.collect()
        _clear_cuda_cache()

        report: Dict[str, Any] = {
            "kind": "oom",
            "phase": agreed_phase,
            "step": step,
            "rungs_tried": list(self.state.rungs),
            "next_rung": next_rung,
            "shortfall_bytes": shortfall,
            "message": message,
        }
        self.failure_report = report

        if agreed_phase == "optimizer_step":
            # Weights/moments may be partially updated: NEVER write a final
            # checkpoint and NEVER resume from live in-memory state.
            self._rt._suppress_exit_checkpoint = True
            if next_rung is None:
                report["reason"] = "rungs_exhausted"
                logger.error(
                    "OOM during optimizer_step at step %d and no recovery rungs remain; stopping cleanly without saving",
                    step,
                )
                return ("stop", None, None, False)
            if not self._has_disk_checkpoint():
                report["reason"] = "oom_in_optimizer_step_without_checkpoint"
                logger.error(
                    "OOM during optimizer_step at step %d with no checkpoint on disk to roll back to; stopping cleanly",
                    step,
                )
                return ("stop", None, None, False)
            new_state = self.state.copy_with_rung(
                next_rung,
                phase=agreed_phase,
                step=step,
                shortfall_bytes=shortfall,
                message=message,
            )
            logger.warning(
                "OOM during optimizer_step at step %d: rolling back to last disk checkpoint and enabling %s",
                step,
                next_rung,
            )
            return ("recover", new_state, None, True)

        if next_rung is None:
            report["reason"] = "rungs_exhausted"
            logger.error(
                "OOM during %s at step %d and no recovery rungs remain; stopping cleanly",
                agreed_phase,
                step,
            )
            return ("stop", None, None, False)

        # Forward/backward OOM: weights and optimizer state are intact.
        for tracked in self._batch_consumed_loaders:
            try:
                if getattr(tracked, "_consumed", 0) > 0:
                    tracked._consumed -= 1
            except Exception:
                pass
        if self._pre_batch_rng is not None:
            try:
                import torch

                self._rt.registry._restore_rng(torch, self._pre_batch_rng)
            except Exception:
                pass

        captured = self._rt.capture_for_elastic()
        new_state = self.state.copy_with_rung(
            next_rung,
            phase=agreed_phase,
            step=step,
            shortfall_bytes=shortfall,
            message=message,
        )
        logger.warning(
            "OOM during %s at step %d: capturing in-memory state and enabling %s",
            agreed_phase,
            step,
            next_rung,
        )
        return ("recover", new_state, captured, False)
