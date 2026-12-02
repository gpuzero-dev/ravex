"""What Ravex costs a step that torch would not have spent (GPU-568).

Five measurements, each in its own section, each optional if its API is
missing:

1. the per-step hook, plain against decorated against decorated with metrics;
2. the cost of importing the package at all;
3. `ravex._metrics.prepare`, which runs on every logged value;
4. `ravex._dist.membership.state_digest`, which hashes a model per round;
5. `TrackedSampler`, which sits between a dataloader and the loop.

The point of the first one is the *delta*: the model, the optimizer and the
batches are built the same way in every arm, so whatever separates the plain
loop from the decorated one is Ravex. It is a CPU number - on a GPU the step
is orders of magnitude longer and these microseconds vanish into it - and it
is the one number that stays meaningful when the model is tiny.

    .venv\\Scripts\\python.exe bench\\hook_overhead.py --steps 500

Writes `--json` (default beside this file, under `bench/results/`) with the
raw figures, so a later run can be compared rather than remembered.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch


HERE = Path(__file__).resolve().parent
DEFAULT_JSON = HERE / "results" / "hook-overhead-latest.json"


def _median_us(fn, repeats, warmup=1):
    """Median microseconds of one call of `fn`, after `warmup` calls."""
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        gc.collect()
        started = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - started)
    return statistics.median(samples) * 1e6


# ─── 1. the per-step hook ───────────────────────────────────────────


def _build_step():
    """A model, an optimizer and a fixed list of batches.

    Fixed batches rather than a dataloader: this measures the hook, and a
    loader's own variance is larger than everything the hook does.
    """
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batches = [torch.randn(32, 64) for _ in range(64)]
    return model, optimizer, batches


def _loop(model, optimizer, batches, steps, collect=None):
    for index in range(steps):
        if collect is not None:
            started = time.perf_counter()
        loss = (model(batches[index % 64]) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if collect is not None:
            collect.append(time.perf_counter() - started)


def _run(steps, collect=None):
    model, optimizer, batches = _build_step()
    _loop(model, optimizer, batches, steps, collect)


def _plain(steps, collect=None):
    _run(steps, collect)


def _decorated(steps, metrics, collect=None):
    import ravex

    root = tempfile.mkdtemp(prefix="ravex-hook-overhead-")

    @ravex.train_loop(
        max_steps=10**9,
        checkpoint_every=10**9,
        metrics=metrics,
        backend="torch_save",
        storage={"type": "local", "path": root},
        resume=False,
        preemption_handler=False,
    )
    def train():
        # Built inside: Ravex registers what is constructed while it is
        # active, and an optimizer from before the decorator is not one of
        # the steps it counts.
        _run(steps, collect)

    train()


def _hook(steps, metrics, collect):
    """The hook alone: `on_step` called the way the optimizer patch calls it.

    The whole-arm figures above cannot resolve a few microseconds inside a
    step of half a millisecond - process noise is an order of magnitude
    larger - so the number this benchmark exists for is this one, and the
    per-step arms are shown beside it to keep it honest about the scale.
    """
    import ravex
    from ravex._runtime import get_runtime

    root = tempfile.mkdtemp(prefix="ravex-hook-only-")

    @ravex.train_loop(
        max_steps=10**9,
        checkpoint_every=10**9,
        metrics=metrics,
        backend="torch_save",
        storage={"type": "local", "path": root},
        resume=False,
        preemption_handler=False,
    )
    def train():
        model, optimizer, _ = _build_step()
        runtime = get_runtime()
        for _ in range(50):
            optimizer.step()
        for _ in range(steps):
            started = time.perf_counter()
            runtime.on_step(optimizer)
            collect.append(time.perf_counter() - started)

    train()


def per_step(args):
    steps = args.steps

    # Activation imports what a run needs on first use (torch.distributed and
    # friends, tens of milliseconds): one throwaway run keeps that out of the
    # per-step figures, where it would otherwise be amortised into them.
    _decorated(1, False)

    arms = [
        ("plain torch", lambda c: _plain(steps, c), "baseline"),
        ("ravex, metrics off", lambda c: _decorated(steps, False, c), "relative"),
        ("ravex, metrics on", lambda c: _decorated(steps, True, c), "relative"),
        ("on_step alone, off", lambda c: _hook(steps, False, c), "absolute"),
        ("on_step alone, on", lambda c: _hook(steps, True, c), "absolute"),
    ]
    # Interleaved, not one arm after the other: this CPU drifts by more than
    # the hook costs over the minutes a block of runs takes, and a plain arm
    # timed first would hand that drift to every arm after it.
    samples = {name: [] for name, _, _ in arms}
    for _ in range(args.repeats):
        for name, fn, _is_ravex in arms:
            collect = []
            fn(collect)
            samples[name].append(statistics.median(collect))

    plain_us = statistics.median(samples["plain torch"]) * 1e6
    rows = []
    for name, _, kind in arms:
        us = statistics.median(samples[name]) * 1e6
        if kind == "baseline":
            delta = 0.0
        elif kind == "relative":
            delta = us - plain_us
        else:
            delta = us
        rows.append((name, us, delta))
    return rows


# ─── 2. import cost ─────────────────────────────────────────────────


def _import_seconds(module, runs):
    samples = []
    for _ in range(runs):
        started = time.perf_counter()
        subprocess.run(
            [sys.executable, "-c", "import %s" % module],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        samples.append(time.perf_counter() - started)
    return statistics.median(samples)


def import_cost(args):
    return [
        ("import torch", _import_seconds("torch", args.import_runs)),
        ("import ravex", _import_seconds("ravex", args.import_runs)),
    ]


# ─── 3. metrics.prepare ─────────────────────────────────────────────


def prepare_cost(args):
    from ravex._metrics import prepare

    tensor = torch.tensor(1.0)
    calls = args.prepare_calls
    rows = []
    rows.append(
        (
            "torch.tensor(1.0)",
            _median_us(lambda: [prepare("loss", tensor) for _ in range(calls // 100)],
                       args.repeats)
            * 1e3
            / (calls // 100),
        )
    )
    rows.append(
        (
            "python float",
            _median_us(lambda: [prepare("loss", 1.0) for _ in range(calls // 100)],
                       args.repeats)
            * 1e3
            / (calls // 100),
        )
    )
    return rows


# ─── 4. membership.state_digest ─────────────────────────────────────


def _digest_loop(parameters):
    """The parts of an outer loop `state_digest` reads, nothing else."""
    from types import SimpleNamespace

    width = 1024
    rows = parameters // width
    outer = {}
    for index in range(rows):
        outer["layer%d" % index] = torch.randn(width, width // 8)
    total = sum(t.numel() for t in outer.values())
    optimizer = SimpleNamespace(buffers={})
    return (
        SimpleNamespace(
            outer=outer,
            optimizer=optimizer,
            model_steps=0,
            inner_steps=0,
            pending_inner_steps=0,
            round_number=0,
            steps_this_round=0,
        ),
        total * 4,
    )


def digest_cost(args):
    from ravex._dist.membership import state_digest

    loop, nbytes = _digest_loop(args.digest_parameters)
    state_digest(loop)
    started = time.perf_counter()
    for _ in range(args.digest_calls):
        state_digest(loop)
    seconds = (time.perf_counter() - started) / args.digest_calls
    return nbytes, seconds


# ─── 5. TrackedSampler ──────────────────────────────────────────────


def _epoch(loader, batches):
    seen = 0
    for _ in loader:
        seen += 1
        if seen >= batches:
            break
    return seen


def sampler_cost(args):
    from ravex._patches import attach_tracker

    dataset = range(10000)
    batches = args.sampler_batches

    def make():
        return torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=False)

    plain_loader = make()
    plain = _median_us(lambda: _epoch(plain_loader, batches), args.repeats)

    tracked_loader = make()
    attach_tracker(tracked_loader, None)
    tracked = _median_us(lambda: _epoch(tracked_loader, batches), args.repeats)
    return plain, tracked, batches


# ─── 6. the per-step RNG capture ────────────────────────────────────


def rng_cost(args):
    """What `keep_rng_at_step` costs, before and after GPU-568.

    The same function in its two modes: the full collection a checkpoint
    wants, and the hot one the step keeps. This is the number the change was
    made on, and it is measured the same way before and after.
    """
    from ravex._registry import ObjectRegistry

    full = _median_us(lambda: ObjectRegistry._collect_rng(torch), args.repeats)
    hot = _median_us(
        lambda: ObjectRegistry._collect_rng(torch, hot_path=True), args.repeats
    )
    return full, hot


# ─── reporting ──────────────────────────────────────────────────────


def _table(headers, rows):
    widths = [len(h) for h in headers]
    rendered = []
    for row in rows:
        cells = [str(cell) for cell in row]
        rendered.append(cells)
        widths = [max(w, len(c)) for w, c in zip(widths, cells)]
    line = "  ".join(h.ljust(w) for h, w in zip(headers, widths))
    print(line)
    print("  ".join("-" * w for w in widths))
    for cells in rendered:
        print("  ".join(c.ljust(w) for c, w in zip(cells, widths)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", type=int, default=500, help="timed steps per arm")
    parser.add_argument("--repeats", type=int, default=7, help="medians taken")
    parser.add_argument("--import-runs", type=int, default=5)
    parser.add_argument("--prepare-calls", type=int, default=100000)
    parser.add_argument("--digest-parameters", type=int, default=10_000_000)
    parser.add_argument("--digest-calls", type=int, default=5)
    parser.add_argument("--sampler-batches", type=int, default=300)
    parser.add_argument("--json", type=Path, default=DEFAULT_JSON)
    args = parser.parse_args(argv)

    results = {"machine": "%s %s" % (os.name, sys.platform), "steps": args.steps}

    print("device: %s" % ("cuda" if torch.cuda.is_available() else "CPU"))
    print()

    print("1. per step (median of %d runs of %d steps)" % (args.repeats, args.steps))
    rows = per_step(args)
    _table(
        ["arm", "us/step", "delta us/step"],
        [(name, "%.3f" % us, "%+.3f" % delta) for name, us, delta in rows],
    )
    results["per_step"] = [
        {"arm": name, "us_per_step": us, "delta_us": delta}
        for name, us, delta in rows
    ]

    print()
    print("2. import, fresh interpreter")
    rows = import_cost(args)
    _table(["module", "seconds"], [(n, "%.2f" % s) for n, s in rows])
    results["import"] = {n: s for n, s in rows}

    print()
    print("3. ravex._metrics.prepare")
    rows = prepare_cost(args)
    _table(["value", "ns/call"], [(n, "%.0f" % ns) for n, ns in rows])
    results["prepare_ns"] = {n: ns for n, ns in rows}

    print()
    print("4. membership.state_digest")
    nbytes, seconds = digest_cost(args)
    _table(
        ["parameters", "ms/call", "MB/s"],
        [(("%d" % args.digest_parameters), "%.1f" % (seconds * 1e3),
          "%.0f" % (nbytes / seconds / 1e6))],
    )
    results["digest"] = {
        "parameters": args.digest_parameters,
        "ms_per_call": seconds * 1e3,
        "mb_per_s": nbytes / seconds / 1e6,
    }

    print()
    print("5. TrackedSampler")
    plain, tracked, batches = sampler_cost(args)
    _table(
        ["loader", "us/epoch", "us/batch"],
        [
            ("plain", "%.0f" % plain, "%.1f" % (plain / batches)),
            ("tracked", "%.0f" % tracked, "%.1f" % (tracked / batches)),
        ],
    )
    results["sampler"] = {
        "plain_us": plain,
        "tracked_us": tracked,
        "us_per_batch_added": (tracked - plain) / batches,
    }

    print()
    print("6. the per-step RNG capture, full against hot path")
    full, hot = rng_cost(args)
    _table(
        ["capture", "us/call"],
        [("full (checkpoint)", "%.2f" % full), ("hot (per step)", "%.2f" % hot)],
    )
    results["rng_capture"] = {"full_us": full, "hot_us": hot}

    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print()
    print("json: %s" % args.json)


if __name__ == "__main__":
    main()
