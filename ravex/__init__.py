"""Ravex — checkpoint and resume for PyTorch training.

One way in, and it is a decorator::

    import ravex

    @ravex.train_loop(preemption_handler=True)
    def train():
        model = build_model()
        optimizer = torch.optim.Adam(model.parameters())
        for batch in loader:
            ...

    train()

Inside that function nothing changes — not one line, not one import. Ravex
notices the model, the optimizer, the scheduler, the AMP scaler and the
dataloader as they are constructed, counts every ``optimizer.step()``, writes a
checkpoint every ``checkpoint_every`` steps, and on a rerun puts the whole thing
back: weights, optimizer moments, LR schedule, RNG state and dataset position.

**What the decorator adds over the old autoloader** is not convenience, it is a
*boundary*. Ravex now knows where the loop begins and where it ends, and — the
part that mattered enough to break the API for — it holds the function
**before the model exists**. That is what an elastic regroup needs and could
never have: see ``ravex/_dist/elastic.py``, which stops at the rendezvous layer
for exactly this reason.

Through 0.0.5 there was a second way in: a ``.pth`` file in site-packages that
ran in every interpreter on the machine and attached Ravex to any process that
had a ``ravex.yaml`` above its working directory. It is gone, deliberately —
see the changelog. Ravex is a library you adopt, not a capability switched on
underneath code that does not know about it.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Mapping
from typing import Any, Callable, Optional, TypeVar

from ravex._dist.elastic import RegroupRequested
from ravex._dist.membership import RunOver as _RunOver

#: The version, and the only place it is written: the wheel's metadata reads it
#: from here (``[tool.hatch.version]`` in ``pyproject.toml``) since GPU-267.
__version__ = "0.24.0"

#: Safety cap on consecutive in-process elastic regroups in one decorator call.
MAX_ELASTIC_REGROUPS = 1000

__all__ = [
    "RegroupRequested",
    "batch_boundary",
    "checkpoint",
    "deactivate",
    "flush",
    "is_active",
    "log",
    "request_regroup",
    "save_dtype",
    "status",
    "step",
    "track",
    "train_loop",
    "__version__",
]


def __dir__() -> list[str]:
    """What ``dir(ravex)`` and an editor's completion offer: the API, not the
    names this module imports to implement it (``Any``, ``functools``,
    ``logging``...), which looked public to whoever explored it (GPU-308)."""
    return sorted(__all__)

_F = TypeVar("_F", bound=Callable[..., Any])

_collector_registered = False


def _collect_before_finalizing() -> None:
    """Collect reference cycles while the interpreter can still run threads (GPU-547).

    An FSDP model sits in reference cycles, so ``destroy_process_group()`` does
    not free it, nor the gloo group its device mesh holds: only a collection
    does, and without one that is the collection ``Py_FinalizeEx`` runs. The
    group's destructor then wakes its worker threads, a worker releasing a
    finished collective needs the GIL to drop that collective's tensors, and a
    thread asking for the GIL during finalization is ended with
    ``pthread_exit``, whose unwinding crosses a ``noexcept`` destructor:
    ``terminate called without an active exception``, SIGABRT, and a run that
    finished exits -6. Measured without Ravex in the process, plain torch
    2.15: 3 runs in 240 under CI load, none in 480 with a collection before
    finalization. ``atexit`` callbacks run before it starts, so this is that
    collection, for every script that uses the decorator.
    """
    import gc

    gc.collect()


def _collect_before_finalizing_once() -> None:
    global _collector_registered
    if not _collector_registered:
        import atexit

        atexit.register(_collect_before_finalizing)
        _collector_registered = True


def train_loop(
    _function: Optional[_F] = None,
    *,
    preemption_handler: Optional[bool] = None,
    elastic: bool = False,
    **overrides: object,
) -> Any:
    """Wrap a training function so Ravex checkpoints it.

    Usable bare or called::

        @ravex.train_loop
        def train(): ...

        @ravex.train_loop(checkpoint_every=100, backend="torch_save")
        def train(): ...

    Keyword arguments are configuration overrides and win over ``ravex.yaml``
    and the ``RAVEX_*`` environment variables — they are the most specific thing
    that could have said so. An unknown name raises ``TypeError`` rather than
    being ignored, because a silently-ignored ``checkpoint_evry=50`` is a run
    that checkpoints on the default cadence and never says why.

    Two of them are named rather than passed through, because they are the two
    the caller thinks in rather than the two the config file thinks in:

    ``preemption_handler``
        Catch SIGTERM and try to get a final checkpoint down before the process
        is killed — a spot instance gets roughly ten seconds' notice. Sets
        ``handle_sigterm``, which is on by default. The training stops at the
        next iteration, the final checkpoint is written, and the process exits
        with status 143 (GPU-294). Read what that promises in the changelog for
        GPU-92 before relying on it for a sharded model across several machines:
        there it is a best-effort attempt that will often not complete, not a
        guarantee.

    ``elastic``
        Enable in-process elastic re-entry. When the wrapped function calls
        :func:`ravex.request_regroup` (or raises :class:`RegroupRequested`),
        Ravex captures the run state in memory, tears down the current runtime
        and PyTorch patches cleanly without writing a final exit checkpoint,
        runs the optional regroup callback (where multi-node callers can
        re-initialize the process group via ``ravex._dist.elastic``), and
        re-invokes the decorated function with the captured state injected for
        immediate in-memory resume.

    The teardown is a ``finally``, so it runs whether the function returns or
    raises: final checkpoint, flush, patches removed, runtime dropped. A second
    call to the decorated function starts cleanly rather than finding the
    previous run's state — which is why the patches are uninstalled here instead
    of at interpreter exit.
    """
    if preemption_handler is not None:
        overrides["handle_sigterm"] = bool(preemption_handler)

    def decorate(function: _F) -> _F:
        @functools.wraps(function)
        def wrapper(*args: object, **kwargs: object):
            from ravex._runtime import Preempted

            _collect_before_finalizing_once()
            pending_state: Optional[dict] = None
            oom_state: Any = None
            force_resume = False
            regroups = 0
            while True:
                _activate(
                    _elastic=bool(elastic),
                    _in_memory_state=pending_state,
                    _oom_state=oom_state,
                    _force_resume=force_resume,
                    **overrides,
                )
                pending_state = None
                force_resume = False
                preempted = False
                stopped = None
                regrouping = False
                recovering = False
                next_state: Optional[dict] = None
                next_oom_state: Any = None
                next_force_resume = False
                regroup_callback: Optional[Callable[[], Any]] = None
                regroup_reason = ""
                try:
                    return function(*args, **kwargs)
                except RegroupRequested as req:
                    from ravex._runtime import get_runtime

                    regroups += 1
                    if not elastic:
                        raise RuntimeError(
                            "RegroupRequested requires @ravex.train_loop(elastic=True)"
                        ) from req
                    if regroups > MAX_ELASTIC_REGROUPS:
                        raise RuntimeError(
                            f"elastic regroup limit exceeded ({MAX_ELASTIC_REGROUPS})"
                        ) from req
                    runtime = get_runtime(create=False)
                    if runtime is not None:
                        runtime.exit_state = "regrouping"
                    next_state = (
                        req.state
                        if req.state is not None
                        else (runtime.capture_for_elastic() if runtime is not None else None)
                    )
                    regroup_callback = req.callback
                    regroup_reason = req.reason
                    regrouping = True
                except Preempted:
                    # SIGTERM, stopped at a safe point (GPU-294). Not re-raised:
                    # the teardown below writes the final checkpoint, and then the
                    # process dies of the signal it was sent, which is what the
                    # scheduler that sent it waits for - not a traceback.
                    from ravex._runtime import get_runtime

                    runtime = get_runtime(create=False)
                    if runtime is not None:
                        runtime.exit_state = "interrupted"
                    preempted = True
                except _RunOver as over:
                    # The run ended while this node was out of it (GPU-186): the
                    # training stops here, as the others' did, and it finished.
                    from ravex._runtime import get_runtime

                    logging.getLogger("ravex").warning("Stopping: %s.", over)
                    runtime = get_runtime(create=False)
                    if runtime is not None:
                        runtime.exit_state = "finished"
                    return None
                except BaseException as exc:
                    # So `status.json`, and the dashboard reading it, says how the
                    # run ended rather than that it finished.
                    from ravex._oom import is_oom_error
                    from ravex._runtime import get_runtime

                    runtime = get_runtime(create=False)
                    if (
                        runtime is not None
                        and runtime.enabled
                        and runtime.config.oom_recovery
                        and is_oom_error(exc)
                    ):
                        action, cand_oom_state, cand_mem_state, cand_force = (
                            runtime.oom.prepare_recovery(exc)
                        )
                        if action == "recover":
                            runtime.exit_state = "recovering"
                            next_oom_state = cand_oom_state
                            next_state = cand_mem_state
                            next_force_resume = cand_force
                            recovering = True
                        else:
                            runtime.exit_state = "failed"
                            raise
                    else:
                        if runtime is not None:
                            runtime.exit_state = _exit_state(exc)
                            if isinstance(exc, KeyboardInterrupt):
                                stopped = runtime
                        raise
                finally:
                    deactivate()
                    if stopped is not None:
                        # After the teardown, which wrote the final checkpoint;
                        # the interrupt still propagates (GPU-367).
                        stopped.announce_stopped()
                    if preempted:
                        _die_of_sigterm()
                if recovering:
                    pending_state = next_state
                    oom_state = next_oom_state
                    force_resume = next_force_resume
                    continue
                if regrouping:
                    logging.getLogger("ravex").info(
                        "Elastic regroup #%d (%s): re-entering training loop",
                        regroups,
                        regroup_reason or "requested",
                    )
                    if regroup_callback is not None:
                        regroup_callback()
                    pending_state = next_state
                    continue
                return None

        return wrapper  # type: ignore[return-value]

    if _function is not None:
        # Used bare, as `@ravex.train_loop`. Nothing was configured, which is
        # fine — `ravex.yaml` and the environment still apply.
        return decorate(_function)
    return decorate


def _die_of_sigterm() -> None:
    """End the process the way the SIGTERM it was sent would have (GPU-294).

    By the time this runs the teardown has written the final checkpoint and
    flushed, so the default action is safe to let through: exit status 143,
    which is what `scancel`, `docker stop`, `timeout` and a cloud's preemption
    read as "stopped as asked", where a clean 0 would say the run finished.
    """
    import os
    import signal

    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    os.kill(os.getpid(), signal.SIGTERM)


def _exit_state(exc: BaseException) -> str:
    if isinstance(exc, KeyboardInterrupt):
        # Ctrl-C, or a stop sent by whoever launched it: not a bug in the run.
        return "interrupted"
    if isinstance(exc, SystemExit) and exc.code in (None, 0):
        return "finished"
    return "failed"


def track(
    model: object = None,
    optimizer: object = None,
    dataloader: object = None,
    *,
    scheduler: object = None,
    scaler: object = None,
    state: object = None,
) -> None:
    """Name an object explicitly, when leaving it to be noticed is not enough.

    Inside a ``train_loop`` Ravex finds these on its own and this is not needed.
    It is here for the cases where "on its own" is a guess: two models where only
    one is being trained, an optimizer built before the decorated function was
    entered, a dataloader that is never iterated through the patched path.

    Registering something twice is harmless. Registering an optimizer through
    this attaches the same step hook the automatic path attaches, so the step
    count keeps working — an optimizer tracked here and stepped is counted.

    ``state`` is what Ravex cannot notice, because it is not a torch object:
    an EMA that keeps its shadow weights in a dict, the best metric so far, an
    early-stopping counter (GPU-540). Pass an object with ``state_dict()`` and
    ``load_state_dict()``, or a dict of tensors and plain values, which a
    resume updates in place - keep the values in it, not in local variables::

        stats = {"best": float("inf"), "patience": 0}
        ravex.track(state=stats)
        ravex.track(state=ema.shadow)

    Track it before the first ``optimizer.step()``, which is when a resume
    restores. Like everything in a checkpoint it is read back as tensors and
    plain data only (GPU-538): an object of your own class inside it fails
    the resume rather than running code from the store.

    Raises if there is no active ``train_loop``: the alternative is recording
    objects into a registry that is about to be replaced, which looks like it
    worked.
    """
    from ravex._runtime import get_runtime

    runtime = get_runtime(create=False)
    if runtime is None:
        raise RuntimeError(
            "ravex.track() outside a @ravex.train_loop function. There is no "
            "runtime to register with, so this call would be silently lost."
        )

    registry = runtime.registry
    if model is not None:
        registry.register_model(model)
    if optimizer is not None:
        from ravex._patches import _attach_step_hook

        registry.register_optimizer(optimizer)
        _attach_step_hook(optimizer, runtime)
        runtime.watch_iterations(optimizer)
    if dataloader is not None:
        registry.register_dataloader(dataloader)
    if scheduler is not None:
        registry.register_scheduler(scheduler)
    if scaler is not None:
        registry.register_scaler(scaler)
    if state is not None:
        registry.register_user_state(state)


def save_dtype(target: Any, dtype: Optional[str] = None) -> Any:
    """Declare the precision a module is checkpointed at, on the module.

    On a class, as a decorator — every instance in a checkpointed model::

        @ravex.save_dtype("fp8")
        class Expert(nn.Module): ...

    On an instance, for a model that is not yours to edit::

        ravex.save_dtype(model.experts, "fp8")

    The dtype is any ``save_dtype`` value, ``"none"`` included, which keeps a
    module inside an annotated one at the precision it arrives in. It covers
    the module's parameters and buffers, not its optimizer state.

    Who wins, when more than one thing speaks for a tensor: the deepest
    annotation over the ones around it; an instance over its class; a
    ``save_dtype`` glob in the configuration that names tensors over any
    annotation; and any annotation over a component name, ``*`` or a scalar
    ``save_dtype``, which are defaults for the run. So an operator who needs
    everything at full precision, annotations included, says
    ``RAVEX_SAVE_DTYPE='ravex/*:fp32'``: a glob that names every tensor. The
    bare ``*`` is the catch-all default, and stays one, because
    ``{model: none, "*": bf16}`` has to keep meaning "everything but the
    weights".

    Needs no active ``train_loop``: it is a declaration, and a decorator runs
    at import. A bad dtype or target raises there. An annotation that ends up
    covering no tensor is logged when the first checkpoint is prepared.
    """
    from ravex._precision import declare, normalize_dtype

    if isinstance(target, str) and dtype is None:
        name = normalize_dtype(target)

        def decorate(cls: Any) -> Any:
            declare(cls, name)
            return cls

        return decorate

    if dtype is None:
        raise TypeError(
            "ravex.save_dtype(module) needs a dtype: ravex.save_dtype(module, 'fp8'), "
            "or @ravex.save_dtype('fp8') on a class"
        )
    declare(target, dtype)
    return target


def log(values: Any = None, *, step: Optional[int] = None) -> Any:
    """Record metrics for the current run. Or, as a decorator, record what a function returns.

    ::

        ravex.log({"train/loss": loss, "train/acc": acc})
        ravex.log({"eval/loss": v}, step=1200)

        @ravex.log
        def evaluate():
            return {"eval/loss": ..., "eval/acc": ...}

    Names are namespaced with ``/``. A value is a number, a one-element tensor
    or a numpy scalar - logged as a **scalar** - or a tensor, array or sequence
    with more than one element, logged as a **histogram** of 64 bins between
    its finite minimum and maximum.

    ``step`` defaults to Ravex's step count, the number of ``optimizer.step()``
    calls so far. Pass it when logging on another rhythm, an evaluation every
    thousand steps say, that should land on a specific step.

    **It does not wait for the GPU.** A CUDA tensor is not read back here:
    that would synchronise the stream on every call. The reduction is queued
    on the device and a writer thread brings the result home. So logging the
    loss every step costs about what queueing a copy of it costs.

    Where it goes: ``metrics/`` in the store, read back by
    :func:`ravex.metrics.read`. Only rank 0 writes what is logged here; the
    other ranks' calls return having done nothing, so a script needs no
    ``if rank == 0`` around them.

    Outside a ``train_loop`` there is no run to log to. The values are dropped
    with a warning rather than raising: an evaluation after training that
    raised here would lose a finished run's last output over a chart.
    A value that cannot be charted - a string, a dict - raises ``TypeError``
    on the call that logged it, which is where the mistake is.
    """
    if values is None:
        return lambda function: log(function, step=step)
    if callable(values) and not isinstance(values, Mapping):
        function = values

        @functools.wraps(function)
        def wrapper(*args: object, **kwargs: object):
            result = function(*args, **kwargs)
            if result is not None:
                log(result, step=step)
            return result

        return wrapper

    from ravex._metrics import prepare_all
    from ravex._runtime import get_runtime

    prepared = prepare_all(values)
    runtime = get_runtime(create=False)
    if runtime is None:
        global _warned_outside
        if not _warned_outside:
            _warned_outside = True
            import logging

            logging.getLogger("ravex").warning(
                "ravex.log() outside a @ravex.train_loop function: "
                "there is no run to record into, so these metrics are dropped"
            )
        return None
    runtime.log_metrics(prepared, step)
    return None


#: The name of :func:`log` through 0.23.0, kept so that scripts written for it still run.
log_metrics = log


_warned_outside = False


#: Settings whoever launched this run chose for it, as JSON: the platform's
#: run page, where somebody changed `checkpoint_every` and pressed save.
OVERRIDE_ENV = "RAVEX_OVERRIDE"


def _apply_platform_override(config: object) -> None:
    """``RAVEX_OVERRIDE``, applied last - over the decorator's arguments too.

    The one exception to "the decorator wins". A decorator argument is the
    script's author choosing a setting for every run of that script; this is
    somebody choosing one for *this* run, on purpose, after the fact - which is
    why it cannot lose to the script, or a changed ``checkpoint_every`` would
    be read and silently ignored. The same strictness as the decorator's: an
    unknown name raises rather than being dropped.
    """
    import json
    import os

    raw = os.environ.get(OVERRIDE_ENV)
    if not raw:
        return
    try:
        chosen = json.loads(raw)
    except ValueError as exc:
        raise TypeError(f"{OVERRIDE_ENV} is not JSON: {exc}") from None
    if not isinstance(chosen, dict):
        raise TypeError(f"{OVERRIDE_ENV} must be a JSON object of settings")
    for key, value in chosen.items():
        if key == "storage" or not hasattr(config, key):
            raise TypeError(f"{OVERRIDE_ENV}: unknown or unsettable configuration option {key!r}")
        setattr(config, key, value)


def _activate(
    *,
    _elastic: bool = False,
    _in_memory_state: Optional[dict] = None,
    _oom_state: Any = None,
    _force_resume: bool = False,
    **overrides: object,
) -> None:
    """Build the runtime and install the patches. The decorator's entry half.

    Underscored because it is not the way in — :func:`train_loop` is, and it is
    the only form that also guarantees the exit. This exists as its own function
    because the test suite needs to open the runtime without wrapping every
    scenario in a decorated function, and because a seam that the decorator and
    the tests share is one seam rather than two.
    """
    from ravex._config import RavexConfig
    from ravex._runtime import RavexRuntime, get_runtime
    import ravex._runtime as runtime_module

    if get_runtime(create=False) is not None:
        raise RuntimeError(
            "a @ravex.train_loop function is already running in this process. "
            "Nesting them would mean two runtimes counting the same steps; "
            "if the inner one was meant to configure the outer, pass the "
            "options to the outer decorator instead."
        )

    config = RavexConfig.load()
    for key, value in overrides.items():
        if not hasattr(config, key):
            raise TypeError(f"unknown configuration option {key!r}")
        if key == "storage":
            # Not `setattr`. `storage` is the one option whose value is a
            # section rather than a scalar, and assigning a dict over the
            # dataclass used to surface several frames later as
            # `AttributeError: 'dict' object has no attribute 'path'` from
            # inside `_normalize` — naming neither this option nor this
            # decorator. `strict` because a keyword typed at the call site is
            # the most specific thing that could have said so, exactly like
            # the unknown-option check above.
            config.apply_storage(value, strict=True)
            continue
        setattr(config, key, value)
    _apply_platform_override(config)
    config._normalize()

    runtime = RavexRuntime(config)
    runtime._elastic = bool(_elastic)
    runtime._in_memory_state = _in_memory_state
    runtime._oom_state = _oom_state
    runtime._force_resume = bool(_force_resume)
    runtime_module._runtime = runtime
    runtime.activate()


def request_regroup(
    state: Optional[dict[str, Any]] = None,
    *,
    callback: Optional[Callable[[], Any]] = None,
    reason: str = "",
) -> None:
    """Request an in-process elastic regroup inside ``@ravex.train_loop(elastic=True)``.

    If ``state`` is omitted, Ravex captures the current model, optimizer,
    scheduler, scaler, dataloader, RNG, and extra state into memory before
    tearing down the current runtime. ``callback`` runs strictly after teardown
    (with PyTorch unpatched) and before re-entering the decorated function.
    """
    from ravex._runtime import get_runtime

    runtime = get_runtime(create=False)
    if runtime is None or not getattr(runtime, "_elastic", False):
        raise RuntimeError(
            "ravex.request_regroup() requires an active @ravex.train_loop(elastic=True) run"
        )
    captured = state if state is not None else runtime.capture_for_elastic()
    raise RegroupRequested(state=captured, callback=callback, reason=reason)


def deactivate() -> None:
    """Stop checkpointing, write the final checkpoint, and unpatch PyTorch.

    The decorator's exit half, exposed because two callers still want it by
    hand: the test suite, and a notebook that wants to stop early without
    leaving the patches installed on a live interpreter.
    """
    from ravex._runtime import get_runtime, reset_runtime

    runtime = get_runtime(create=False)
    if runtime is not None:
        runtime.shutdown()
    reset_runtime()


def is_active() -> bool:
    from ravex._runtime import get_runtime

    runtime = get_runtime(create=False)
    return runtime is not None and runtime.enabled


def checkpoint() -> bool:
    """Force a checkpoint now, outside the normal cadence."""
    from ravex._runtime import get_runtime

    runtime = get_runtime(create=False)
    if runtime is None:
        return False
    return runtime.checkpoint()


def batch_boundary() -> None:
    """Hand Ravex the top of a training iteration. Rarely needed since GPU-276.

    The boundary is where Ravex does the work that must not happen inside
    ``optimizer.step()``:

    * a **checkpoint** taken mid-step records a learning rate one step stale,
      so the resumed run trains with the wrong LR from its very first step;
    * an **outer round** (``outer_loop: true``) writes the averaged parameters
      into the model, underneath an optimizer that has not finished its step,
      after spending however many minutes of network to fetch them.

    Ravex takes it on its own: from the ``DataLoader`` iterator when there is
    one, and otherwise from the first forward, after each step, of a model the
    optimizer trains. What is left for this call is a loop whose iteration
    starts somewhere those two do not see - a step that is not followed by a
    forward of the trained model, say, or a model the optimizer was not built
    from. There, call it at the top of each iteration, before the batch::

        for begin in range(0, len(data), batch_size):
            ravex.batch_boundary()
            optimizer.zero_grad()
            loss_fn(model(x[begin : begin + batch_size]), y[...]).backward()
            optimizer.step()

    Cheap and idempotent: with nothing due it returns having done nothing, and
    outside an active run it does nothing at all. Calling it where Ravex
    already takes the boundary is harmless for the same reason.
    """
    from ravex._runtime import get_runtime

    runtime = get_runtime(create=False)
    if runtime is not None:
        runtime.on_batch_boundary()


def flush() -> None:
    """Block until every pending checkpoint write has landed."""
    from ravex._runtime import get_runtime

    runtime = get_runtime(create=False)
    if runtime is not None:
        runtime.flush()


def step() -> int:
    """Current optimizer-step count as Ravex sees it.

    In a resumed run, the step it resumed at from the moment the optimizer
    exists: asking is enough to have the resume happen, so a script that
    prints where it starts, or seeds its first batch from the step, sees the
    resumed number and not 0 (GPU-275). Only on the training's thread: from
    another - a probe, a progress bar - it reads the count and leaves the
    resume to the loop (GPU-577).
    """
    from ravex._runtime import get_runtime

    runtime = get_runtime(create=False)
    if runtime is None:
        return 0
    runtime.resume_if_ready()
    return runtime.step


def status() -> dict[str, object | None]:
    """Snapshot of what the runtime is doing, for debugging."""
    from ravex._runtime import get_runtime

    runtime = get_runtime(create=False)
    if runtime is None:
        return {"active": False}

    return {
        "active": runtime.enabled,
        "step": runtime.step,
        "models": len(runtime.registry.models),
        "optimizers": len(runtime.registry.optimizers),
        "dataloaders": len(runtime.registry.dataloaders),
        "resumed": runtime.registry.resumed,
        "backend": type(runtime.backend).__name__ if runtime.backend else None,
        "config": runtime.config.describe(),
    }
