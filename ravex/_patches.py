"""Monkey patches on PyTorch's base classes.

Every patch follows the same contract: call the original first, then do
Ravex's bookkeeping inside a ``try``. If the bookkeeping raises, the user's
call still returns the original result. A training run must never fail because
the checkpointer got confused.

What gets patched, and why that specific hook:

``nn.Module.__init__``
    Records every module ever built. Which of them are *models* is decided
    later — see ``ObjectRegistry._root_models`` — because at ``__init__`` time a
    module has neither parameters nor children yet.

``nn.Module.train``
    A module the user explicitly puts in training mode is a model, even if no
    optimizer owns its parameters (EMA copies, frozen teachers).

``optim.Optimizer.__init__``
    The single choke point every optimizer subclass goes through. The step hook
    is attached here, per instance: patching ``Optimizer.step`` on the class
    would miss ``Adam``, ``SGD`` and friends entirely, since each one overrides
    ``step`` and never calls ``super().step()``. The forward pre-hook that
    takes the top of each iteration goes on the models it trains, here too:
    see ``RavexRuntime.watch_iterations`` (GPU-276).

``nn.utils.clip_grad_norm_``
    Returns the norm of the gradients before it clips them, which is the
    gradient norm a chart should show and which torch has just computed. Ravex
    keeps it for ``train/grad_norm`` instead of measuring the clipped gradients
    again after the step, where every value would read ``max_norm`` (GPU-274).
    A script that imported the function by name before the run started holds
    the original, and gets the norm measured after the step instead.

``DataLoader.__init__`` / ``DataLoader.__iter__``
    ``__init__`` swaps in the position-tracking sampler; ``__iter__`` is where
    resume is triggered, because it is the last moment before the first batch
    is drawn at which the model, the optimizer and the dataloader all exist.

Accelerate's ``DataLoaderShard.__iter__`` / ``DataLoaderDispatcher.__iter__``
    Patched at the first ``DataLoader`` built once Accelerate is imported.
    They read one batch ahead of the loop, so the batch boundaries are taken
    on their iterator rather than on the ``DataLoader`` inside (GPU-519).
"""

from __future__ import annotations

import functools
import logging
import sys
import time
from typing import Any, Callable, List, Tuple

from ravex._resume import stops_the_run

logger = logging.getLogger("ravex")

_PATCH_FLAG = "_ravex_patched"


class PatchSet:
    """Records installed patches so they can be undone (used by the tests)."""

    def __init__(self) -> None:
        self._undo: List[Tuple[Any, str, Any]] = []

    def apply(self, owner: Any, name: str, replacement: Callable) -> None:
        original = getattr(owner, name)
        setattr(replacement, "_ravex_original", original)
        setattr(owner, name, replacement)
        self._undo.append((owner, name, original))

    def uninstall(self) -> None:
        for owner, name, original in reversed(self._undo):
            try:
                setattr(owner, name, original)
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("Could not restore %s.%s: %s", owner, name, exc)
        self._undo.clear()

    def __len__(self) -> int:
        return len(self._undo)


def _wrap(original: Callable, after: Callable) -> Callable:
    """Call ``original``, then ``after(self, result)`` defensively."""

    @functools.wraps(original)
    def wrapper(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        try:
            after(self, result)
        except Exception as exc:
            logger.warning(
                "Ravex hook failed in %s: %s", getattr(original, "__qualname__", original), exc
            )
        return result

    return wrapper


def install_all_patches(registry, runtime) -> PatchSet:
    """Install every patch. Idempotent: a second call is a no-op."""
    import torch

    patches = PatchSet()

    if getattr(torch.nn.Module, _PATCH_FLAG, False):
        logger.debug("PyTorch is already patched; skipping")
        return patches

    _patch_module(patches, registry, torch)
    _patch_optimizer(patches, registry, runtime, torch)
    _patch_scheduler(patches, registry, runtime, torch)
    _patch_scaler(patches, registry, runtime, torch)
    _patch_clip_grad_norm(patches, runtime, torch)
    if getattr(runtime.config, "oom_recovery", False):
        _patch_oom_hooks(patches, runtime, torch)
    if runtime.config.track_dataloaders:
        _patch_dataloader(patches, registry, runtime, torch)

    setattr(torch.nn.Module, _PATCH_FLAG, True)
    logger.info("Installed %d PyTorch patches", len(patches))
    return patches


# ─── nn.Module ──────────────────────────────────────────────────────


def _patch_module(patches: PatchSet, registry, torch) -> None:
    def on_init(module, _result):
        registry.note_module(module)

    patches.apply(
        torch.nn.Module, "__init__", _wrap(torch.nn.Module.__init__, on_init)
    )

    original_train = torch.nn.Module.train

    @functools.wraps(original_train)
    def patched_train(self, mode: bool = True):
        result = original_train(self, mode)
        if mode:
            try:
                registry.register_model(self)
            except Exception as exc:
                logger.warning("Could not register model: %s", exc)
        return result

    patches.apply(torch.nn.Module, "train", patched_train)


# ─── optimizers ─────────────────────────────────────────────────────


def _patch_optimizer(patches: PatchSet, registry, runtime, torch) -> None:
    def on_init(optimizer, _result):
        registry.register_optimizer(optimizer)
        _attach_step_hook(optimizer, runtime)
        if getattr(runtime.config, "oom_recovery", False):
            runtime.oom.apply_active_rungs()
        # The models it trains exist by now - it was built from their
        # parameters - and their forwards are where the iterations start.
        runtime.watch_iterations(optimizer)

    patches.apply(
        torch.optim.Optimizer,
        "__init__",
        _wrap(torch.optim.Optimizer.__init__, on_init),
    )


def _attach_step_hook(optimizer, runtime) -> None:
    """Fire ``runtime.on_step`` after each ``optimizer.step()``.

    ``register_step_post_hook`` (torch >= 2.0) is the supported way in and is
    immune to how a subclass implements ``step``. Older versions get an
    instance-level wrapper, which shadows the class method for this object
    only — still safe with LR schedulers, which wrap whatever ``optimizer.step``
    is at the time they are built.
    """
    if getattr(optimizer, "_ravex_hooked", None) is runtime:
        return
    # Another runtime's, from a run that is over - a notebook's second
    # `train_loop`, an optimizer kept across two: its hooks go first. Left,
    # the flag kept this runtime from ever counting a step, and the dead one
    # went on counting, and checkpointing into a backend it had closed
    # (GPU-476).
    detach_step_hook(optimizer)

    register = getattr(optimizer, "register_step_post_hook", None)
    if callable(register):
        handles = [register(lambda opt, args, kwargs: runtime.on_step(opt))]
        # Before the step too, for what has to be seen on both sides of it:
        # the update-to-weight ratios (GPU-436). Same version of torch.
        register_pre = getattr(optimizer, "register_step_pre_hook", None)
        if callable(register_pre):
            handles.append(register_pre(lambda opt, args, kwargs: runtime.before_step(opt)))
        optimizer._ravex_step_handles = handles
        optimizer._ravex_hooked = runtime
        return

    original_step = optimizer.step
    optimizer._ravex_original_step = original_step

    @functools.wraps(original_step)
    def step(*args, **kwargs):
        result = original_step(*args, **kwargs)
        try:
            runtime.on_step(optimizer)
        except Exception as exc:
            logger.warning("Step hook failed: %s", exc)
        return result

    optimizer.step = step
    optimizer._ravex_hooked = runtime


def detach_step_hook(optimizer) -> None:
    """Take a runtime's step hooks off ``optimizer``, whichever way they
    were put on; nothing to do for one that has none."""
    for handle in getattr(optimizer, "_ravex_step_handles", ()) or ():
        try:
            handle.remove()
        except Exception:  # pragma: no cover - defensive
            pass
    optimizer._ravex_step_handles = []
    original = getattr(optimizer, "_ravex_original_step", None)
    if original is not None:
        optimizer.step = original
        optimizer._ravex_original_step = None
    optimizer._ravex_hooked = None


def _patch_clip_grad_norm(patches: PatchSet, runtime, torch) -> None:
    original = torch.nn.utils.clip_grad_norm_

    @functools.wraps(original)
    def clip_grad_norm_(parameters, max_norm, norm_type=2.0, *args, **kwargs):
        if getattr(runtime.config, "oom_recovery", False) and runtime.oom.should_defer_step():
            return torch.tensor(0.0)
        total = original(parameters, max_norm, norm_type, *args, **kwargs)
        try:
            # The L2 norm only: another `norm_type` is not what the chart is
            # called, and the step hook measures the L2 one itself.
            if float(norm_type) == 2.0:
                runtime.note_grad_norm(total)
        except Exception as exc:
            logger.debug("Could not keep the clipped gradient norm: %s", exc)
        return total

    patches.apply(torch.nn.utils, "clip_grad_norm_", clip_grad_norm_)


def _patch_scheduler(patches: PatchSet, registry, runtime, torch) -> None:
    scheduler_module = torch.optim.lr_scheduler
    base = getattr(scheduler_module, "LRScheduler", None) or getattr(
        scheduler_module, "_LRScheduler", None
    )

    def on_init(scheduler, _result):
        registry.register_scheduler(scheduler)

    oom_enabled = getattr(runtime.config, "oom_recovery", False)
    for cls in (base, getattr(scheduler_module, "ReduceLROnPlateau", None)):
        if cls is None:
            continue
        patches.apply(cls, "__init__", _wrap(cls.__init__, on_init))
        if oom_enabled and hasattr(cls, "step"):
            orig_step = cls.step

            @functools.wraps(orig_step)
            def guarded_sched_step(self, *args, _orig=orig_step, **kwargs):
                if runtime.oom.should_defer_step():
                    return None
                return _orig(self, *args, **kwargs)

            patches.apply(cls, "step", guarded_sched_step)


def _patch_scaler(patches: PatchSet, registry, runtime, torch) -> None:
    """Patch the AMP grad scaler, wherever this torch version keeps it."""

    def on_init(scaler, _result):
        registry.register_scaler(scaler)

    scaler_cls = None
    amp = getattr(torch, "amp", None)
    if amp is not None and hasattr(amp, "GradScaler"):
        scaler_cls = amp.GradScaler
    else:  # torch < 2.3
        cuda_amp = getattr(getattr(torch, "cuda", None), "amp", None)
        scaler_cls = getattr(cuda_amp, "GradScaler", None)

    if scaler_cls is None:
        logger.debug("No GradScaler in this torch build; skipping AMP patch")
        return

    patches.apply(scaler_cls, "__init__", _wrap(scaler_cls.__init__, on_init))
    if getattr(runtime.config, "oom_recovery", False):
        for method_name in ("step", "update"):
            if hasattr(scaler_cls, method_name):
                orig_method = getattr(scaler_cls, method_name)

                @functools.wraps(orig_method)
                def guarded_scaler_method(self, *args, _orig=orig_method, **kwargs):
                    if runtime.oom.should_defer_step():
                        return None
                    return _orig(self, *args, **kwargs)

                patches.apply(scaler_cls, method_name, guarded_scaler_method)


def _patch_oom_hooks(patches: PatchSet, runtime, torch) -> None:
    """Patch ``Tensor.backward`` and ``Optimizer.zero_grad`` for OOM recovery (GPU-591)."""
    from ravex._oom import is_oom_error

    orig_backward = torch.Tensor.backward

    @functools.wraps(orig_backward)
    def patched_backward(self, gradient=None, retain_graph=None, create_graph=False, inputs=None):
        oom = runtime.oom
        scale = oom.backward_scale()
        if scale != 1.0:
            if gradient is None:
                gradient = torch.full_like(self, scale)
            else:
                gradient = gradient * scale
        oom.enter_phase("backward")
        try:
            result = orig_backward(
                self,
                gradient=gradient,
                retain_graph=retain_graph,
                create_graph=create_graph,
                inputs=inputs,
            )
        except BaseException as exc:
            if not is_oom_error(exc):
                oom.leave_phase()
            raise
        oom.leave_phase()
        oom.note_backward()
        return result

    patches.apply(torch.Tensor, "backward", patched_backward)

    orig_zero_grad = torch.optim.Optimizer.zero_grad

    @functools.wraps(orig_zero_grad)
    def patched_zero_grad(self, set_to_none: bool = True):
        if runtime.oom.should_suppress_zero_grad():
            return None
        runtime.oom.note_zero_grad()
        return orig_zero_grad(self, set_to_none=set_to_none)

    patches.apply(torch.optim.Optimizer, "zero_grad", patched_zero_grad)


# ─── dataloaders ────────────────────────────────────────────────────


def _is_stateful(obj: Any) -> bool:
    """Whether ``obj`` exposes ``state_dict()`` and ``load_state_dict()``."""
    return (
        obj is not None
        and callable(getattr(obj, "state_dict", None))
        and callable(getattr(obj, "load_state_dict", None))
    )


def _patch_stateful_loader_iter(patches: PatchSet, loader: Any, dataloader_iter, boundary) -> None:
    """Wrap ``__iter__`` on a stateful ``DataLoader`` subclass (e.g. ``StatefulDataLoader``)
    that overrides ``DataLoader.__iter__``, so batch boundaries, resume-before-first-batch,
    and ``max_steps`` still fire and unpatch cleanly on exit."""
    cls = type(loader)
    if cls.__iter__ is dataloader_iter or getattr(cls.__iter__, "_ravex_stateful_iter", False):
        return
    original = cls.__iter__

    @functools.wraps(original)
    def outer_iter(self, original=original):
        return boundary(self, lambda: original(self))

    setattr(outer_iter, "_ravex_stateful_iter", True)
    patches.apply(cls, "__iter__", outer_iter)


def _patch_dataloader(patches: PatchSet, registry, runtime, torch) -> None:
    dataloader_cls = torch.utils.data.DataLoader

    def on_init(loader, _result):
        attach_tracker(loader, getattr(runtime, "config", None))
        registry.register_dataloader(loader)
        if _is_stateful(loader):
            _patch_stateful_loader_iter(patches, loader, patched_iter, boundary)
        # Here rather than at install: a loader Accelerate builds means
        # Accelerate is imported by now, whenever the script imported it.
        _patch_accelerate_lookahead(patches, patched_iter, boundary)

    patches.apply(
        dataloader_cls, "__init__", _wrap(dataloader_cls.__init__, on_init)
    )

    original_iter = dataloader_cls.__iter__

    def after_iterator_exists():
        # Deliberately after the iterator exists: building it draws the worker
        # base seed from the global RNG, and the restored state has to land on
        # the far side of that draw to match the run being continued.
        try:
            runtime.after_dataloader_iter()
        except Exception as exc:
            logger.warning("Could not restore the RNG state: %s", exc)

    def boundary(loader, make_iterator, after_iterator=True):
        """``make_iterator()``, wrapped so the loop's batches are the boundaries."""
        try:
            runtime.on_dataloader_iter(loader)
            if runtime.should_stop():
                # Budget spent. An empty epoch lets the user's loop unwind by
                # itself, which is gentler than raising through their code.
                logger.info("Step budget reached - yielding an empty epoch")
                return iter(())
        except Exception as exc:
            if stops_the_run(exc, getattr(runtime, "config", None)):
                raise
            logger.warning("Resume hook failed: %s", exc)

        iterator = make_iterator()
        if after_iterator:
            after_iterator_exists()
        try:
            return _BatchBoundaryIterator(
                iterator,
                runtime,
                getattr(loader, "_ravex_sampler", None),
                restart=make_iterator,
            )
        except Exception as exc:
            logger.warning("Could not wrap the dataloader iterator: %s", exc)
            return iterator

    @functools.wraps(original_iter)
    def patched_iter(self):
        if self.__dict__.get("_ravex_behind_lookahead"):
            # The loader reading ahead of this one holds the boundaries; see
            # `_patch_accelerate_lookahead`.
            iterator = original_iter(self)
            after_iterator_exists()
            return iterator
        return boundary(self, lambda: original_iter(self))

    patches.apply(dataloader_cls, "__iter__", patched_iter)


#: Accelerate's loaders that read one batch ahead of the loop, to know which
#: batch is the last before yielding it.
_LOOKAHEAD_LOADERS = ("DataLoaderShard", "DataLoaderDispatcher")


def _patch_accelerate_lookahead(patches: PatchSet, dataloader_iter, boundary) -> None:
    """Take the batch boundaries where the loop takes batches, under Accelerate.

    ``DataLoaderShard``, what HuggingFace ``Trainer`` iterates, is not a
    ``DataLoader``: it wraps one, its ``base_dataloader``, and fetches batch
    ``n + 1`` before it yields batch ``n``. Counted on the inner loader, a
    checkpoint taken mid-epoch recorded one batch more than the loop had
    trained, so a resume skipped one batch too many and every batch after it
    was off by one; and the step budget, enforced on the inner fetch, let the
    batch already in hand through as one step too many. Measured on
    2026-11-25 with a run killed at step 14 and checkpointed at 12: it
    fast-forwarded 5 batches instead of 4 and trained 29 steps instead of 28.
    A checkpoint on an epoch boundary hid it, because there the fetch that
    fails holds nothing.

    So the boundary iterator wraps the Accelerate loader's own iterator, and
    the inner loader is iterated bare. Only when the inner loader goes through
    the patched ``DataLoader.__iter__``, which is where the RNG restore
    happens: a ``StatefulDataLoader`` overrides it, and is left as it was.
    """
    module = sys.modules.get("accelerate.data_loader")
    if module is None:
        return
    for name in _LOOKAHEAD_LOADERS:
        cls = getattr(module, name, None)
        if cls is None or getattr(cls.__iter__, "_ravex_lookahead", False):
            continue
        original = cls.__iter__

        @functools.wraps(original)
        def outer_iter(self, original=original):
            base = getattr(self, "base_dataloader", None)
            if base is None or type(base).__iter__ is not dataloader_iter:
                return original(self)
            base.__dict__["_ravex_behind_lookahead"] = True
            return boundary(base, lambda: original(self), after_iterator=False)

        setattr(outer_iter, "_ravex_lookahead", True)
        patches.apply(cls, "__iter__", outer_iter)


class _BatchBoundaryIterator:
    """Wraps a dataloader iterator to expose the top of the training loop.

    A checkpoint has to describe a state the loop can be re-entered from, and
    the only such point is *just before a batch is fetched*: the previous
    iteration is complete — optimizer stepped, LR scheduler stepped, RNG
    advanced — and the next one has not started.

    Taking the checkpoint inside the ``optimizer.step()`` hook instead lands
    mid-iteration, before ``scheduler.step()`` runs. The saved learning rate is
    then one step stale, and a resumed run trains with the wrong LR from its
    very first step. So the step hook only raises a flag, and the actual
    collection happens here.

    Attribute access falls through to the real iterator so that frameworks
    poking at ``_shutdown_workers``, ``_reset`` and friends see what they
    expect.
    """

    def __init__(self, inner, runtime, tracked, restart=None):
        self._inner = inner
        self._runtime = runtime
        self._tracked = tracked
        self._restart = restart
        self._yielded = 0
        self._restarted = False
        self._pending_pieces: List[Any] = []
        self._piece_index = 0
        self._piece_total = 1

    def __iter__(self):
        return self

    def _roll_into_next_epoch(self):
        """Start the next epoch when a resume skipped this one entirely.

        A checkpoint taken on an epoch boundary makes the first pass after the
        resume fast-forward past every batch, so it yields nothing. Frameworks
        read that as a broken dataset - HuggingFace `Trainer` stops training on
        the spot - so the wrapper transparently begins the next epoch instead.

        It restarts through the loader's real ``__iter__`` rather than
        re-iterating the sampler directly. That call draws a worker base seed
        from the global RNG, exactly as the original run's next epoch did;
        skipping it would leave the generator one draw behind and change every
        dropout mask from here on.
        """
        if self._restarted or self._restart is None or self._yielded:
            return False
        if not getattr(self._tracked, "skipped_whole_epoch", False):
            return False

        self._restarted = True
        # A sampler ordered by epoch number rather than by a generator has to
        # be moved on by hand: the user's loop counted one epoch, we are about
        # to run two.
        try:
            self._tracked.advance_epoch()
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Could not advance the sampler epoch: %s", exc)

        self._inner = self._restart()
        return True

    def __next__(self):
        if self._pending_pieces:
            piece = self._pending_pieces.pop(0)
            index = self._piece_index
            self._piece_index += 1
            if getattr(self._runtime.config, "oom_recovery", False):
                self._runtime.oom.set_piece(index, self._piece_total)
                self._runtime.oom.enter_phase("forward")
            return piece

        try:
            self._runtime.on_batch_boundary()

            # Enforced here rather than only at the top of an epoch, so the
            # budget is a step count and not "that many steps, rounded up to
            # the end of whatever epoch we were in". The boundary check above
            # runs first, so the last step's checkpoint is still collected.
            if self._runtime.should_stop():
                raise StopIteration
        except StopIteration:
            raise
        except Exception as exc:
            if stops_the_run(exc, getattr(self._runtime, "config", None)):
                raise
            logger.warning("Checkpoint at batch boundary failed: %s", exc)

        # The time the loop waits for its batch, apart from the boundary work
        # above, which has its own counts (GPU-522).
        waiting = time.perf_counter()
        try:
            batch = next(self._inner)  # StopIteration ends the epoch, as usual
        except StopIteration:
            if not self._roll_into_next_epoch():
                raise
            batch = next(self._inner)
        self._runtime.waited_for_data(time.perf_counter() - waiting)

        self._yielded += 1
        if self._tracked is not None:
            self._tracked.note_consumed()
        self._runtime.registry.note_batch_drawn(self._tracked)

        if getattr(self._runtime.config, "oom_recovery", False):
            oom = self._runtime.oom
            oom.note_batch_start(batch, self._tracked)
            wanted = oom.split_pieces
            if wanted > 1:
                from ravex._oom import split_batch

                pieces = split_batch(batch, wanted)
                if pieces is not None and len(pieces) > 1:
                    self._piece_total = len(pieces)
                    self._piece_index = 1
                    self._pending_pieces = pieces[1:]
                    oom.set_piece(0, self._piece_total)
                    return pieces[0]
                oom.warn_unsplit_once(batch, wanted)
            self._piece_total = 1
            self._piece_index = 0
            oom.set_piece(0, 1)
        return batch

    def __len__(self):
        return len(self._inner)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_inner"), name)


def attach_tracker(loader, config=None) -> None:
    """Swap the loader's index source for a :class:`TrackedSampler`.

    In a run on several nodes, the index sampler under it is first cut to
    this node's part (``share_between_nodes``, GPU-417), so the position
    tracked and replayed on resume is this node's.

    Assignment goes through ``__dict__`` on purpose: ``DataLoader.__setattr__``
    refuses to reassign ``sampler`` or ``batch_sampler`` once the loader has
    been initialised, and this runs immediately after ``__init__``.
    """
    import torch
    from ravex._sampler import TrackedSampler, share_between_nodes

    if getattr(loader, "_ravex_sampler", None) is not None:
        return

    if _is_stateful(loader):
        logger.info(
            "DataLoader %s exposes state_dict() - dataset position will be saved and restored natively",
            type(loader).__name__,
        )
        return

    dataset = getattr(loader, "dataset", None)
    if isinstance(dataset, torch.utils.data.IterableDataset):
        if _is_stateful(dataset):
            logger.info(
                "DataLoader over stateful IterableDataset %s - dataset position "
                "will be saved and restored via state_dict()",
                type(dataset).__name__,
            )
            return
        # An iterable dataset has no index sampler: its position lives inside
        # the user's generator and cannot be replayed by skipping indices.
        logger.info(
            "DataLoader over an IterableDataset - dataset position will not be "
            "restored on resume (model, optimizer and RNG still are)"
        )
        return

    sampler = getattr(loader, "sampler", None)
    if sampler is not None:
        shared = share_between_nodes(sampler, config)
        if shared is not sampler:
            loader.__dict__["sampler"] = shared
            batch_sampler = getattr(loader, "batch_sampler", None)
            if batch_sampler is not None and getattr(batch_sampler, "sampler", None) is sampler:
                batch_sampler.sampler = shared

    for attribute in ("batch_sampler", "sampler"):
        original = getattr(loader, attribute, None)
        if original is None:
            continue
        tracked = TrackedSampler(original)
        loader.__dict__[attribute] = tracked
        loader.__dict__["_ravex_sampler"] = tracked
        return
