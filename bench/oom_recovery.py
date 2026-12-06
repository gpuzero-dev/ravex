"""What a run can do when it runs out of GPU memory halfway, without new hardware (GPU-591).

Today a ``torch.OutOfMemoryError`` ends the run. This bench measures the ways
of getting through one from outside the training loop, the way Ravex reaches
everything else: by patching torch, with the loop written as in the README and
never changed. None of it is in Ravex yet. The patches here are a prototype of
the design, kept beside the numbers that chose it, so the decision can be run
again rather than remembered.

The arms:

* **activation checkpointing** on the model's repeated blocks, applied from
  outside by replacing each block's ``forward``;
* **splitting the micro-batch** into ``n`` pieces, with the accumulation the
  user's loop does not know about done by the patches: ``zero_grad`` only on
  the first piece; ``step()``, the scheduler, ``clip_grad_norm_`` and the step
  counter only on the last; the backward scaled by ``1/n`` through a patch on
  ``Tensor.backward``, since a pre-step hook would scale after the clip and
  cannot cancel a step;
* **resuming from the last checkpoint with half the batch**, as a restart with
  a smaller batch size does, with no accumulation.

Five sections, each optional (``--only``):

1. ``equivalence``: weights after 30 steps against the whole batch, in
   float64, where only the summation order separates two exact methods.
2. ``breaking``: the cases where splitting changes the weights. None of them
   raises; that is why splitting cannot be on by default.
3. ``memory``: the bytes of every tensor the backward keeps alive, counted
   once per storage, plus weights, gradients and AdamW's two moments.
4. ``timing``: seconds per optimizer step.
5. ``scenario``: a run whose sequences double in length at step 20, with
   memory for activations set to the first phase's peak plus 25%. Each policy
   either reaches the end, and its weights are compared with a run that had
   no limit, or stops where it stopped.

What it does not measure: it is a CPU and a 4.2 M parameter model, so the
times are ratios on a CPU (a smaller micro-batch uses a GPU worse, which no
CPU shows); memory leaves out the allocator's fragmentation and temporaries;
the scenario has one OOM, so the later rungs are not exercised; moving the
optimizer's state to the CPU, and a GPU more, are not simulated at all.

    .venv\\Scripts\\python.exe bench\\oom_recovery.py
    .venv\\Scripts\\python.exe bench\\oom_recovery.py --only memory timing

About five minutes on four cores. Writes ``--json`` (default under
``bench/results/``) with every figure.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import sys
import time
import weakref
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

HERE = Path(__file__).resolve().parent
DEFAULT_JSON = HERE / "results" / "oom-recovery-latest.json"
MB = 2**20

V, D, L, H = 2048, 256, 4, 4  # vocabulary, width, blocks, heads
B, T = 16, 128  # sequences per batch, tokens per sequence


# ─── the model ──────────────────────────────────────────────────────


class _BatchNorm(nn.Module):
    """BatchNorm over the features: the case where a piece's statistics are not the batch's."""

    def __init__(self, d):
        super().__init__()
        self.bn = nn.BatchNorm1d(d)

    def forward(self, x):
        return self.bn(x.transpose(1, 2)).transpose(1, 2)


class Block(nn.Module):
    def __init__(self, norm):
        super().__init__()
        self.n1 = nn.LayerNorm(D) if norm == "ln" else _BatchNorm(D)
        self.qkv = nn.Linear(D, 3 * D)
        self.o = nn.Linear(D, D)
        self.n2 = nn.LayerNorm(D) if norm == "ln" else _BatchNorm(D)
        self.f1 = nn.Linear(D, 4 * D)
        self.f2 = nn.Linear(4 * D, D)

    def forward(self, x):
        b, t, _ = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, t, 3, H, D // H).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(b, t, D))
        return x + self.f2(F.gelu(self.f1(self.n2(x))))


class GPT(nn.Module):
    def __init__(self, norm="ln"):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        self.blocks = nn.ModuleList(Block(norm) for _ in range(L))
        self.nf = nn.LayerNorm(D)
        self.head = nn.Linear(D, V, bias=False)

    def forward(self, x):
        x = self.emb(x)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.nf(x))


def build(dtype, norm="ln"):
    torch.manual_seed(0)
    model = GPT(norm).to(dtype)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10))
    return model, opt, sched


def flat(model):
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def state_bytes(model):
    """Weights, gradients and AdamW's two moments, all float32."""
    n = sum(p.numel() for p in model.parameters())
    return n, n * 4 * 4


# ─── data: packed tokens, as in pretraining ─────────────────────────


def markov_tokens(n, t, seed):
    """Sequences from a fixed Markov chain, so the loss has something to learn."""
    g = torch.Generator().manual_seed(1234)
    table = torch.softmax(torch.randn(V, V, generator=g) * 3, dim=-1)
    g = torch.Generator().manual_seed(seed)
    out = torch.empty(n, t + 1, dtype=torch.long)
    out[:, 0] = torch.randint(V, (n,), generator=g)
    for i in range(t):
        out[:, i + 1] = torch.multinomial(table[out[:, i]], 1, generator=g).squeeze(1)
    return out


class Sequences(torch.utils.data.Dataset):
    """A list of sequences whose length may change partway, as in a sequence-length warmup."""

    def __init__(self, parts):
        self.items = [row for part in parts for row in part]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def loader(parts, batch):
    return torch.utils.data.DataLoader(Sequences(parts), batch_size=batch, shuffle=False)


# ─── the user's loop, as in the README ──────────────────────────────


class Counter:
    """Stands for ``ravex.step()``: counts the optimizer steps that really ran."""

    step = 0


def mean_loss(logits, tgt):
    return F.cross_entropy(logits.reshape(-1, V), tgt.reshape(-1))


def user_train(model, opt, sched, data, steps, loss_fn=mean_loss, user_accum=1, hard_batch=None):
    i = 0
    for batch in data:
        inp, tgt = batch[:, :-1], batch[:, 1:]
        if hard_batch is not None:
            inp = inp.reshape(hard_batch, -1)  # a batch size written into the loop
        loss = loss_fn(model(inp), tgt) / user_accum
        if i % user_accum == 0:
            opt.zero_grad()
        loss.backward()
        i += 1
        if i % user_accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        if Counter.step >= steps:
            return


# ─── the patches: the step counter and the split ────────────────────


class Split:
    """What the patches share: how many pieces, and which one is in flight."""

    n = 1
    piece = 0
    current = None  # the whole batch the pieces came from
    replay = None  # a batch to run again after an OOM
    source = None  # the real iterator, which outlives a re-entry into the loop
    real_zero = None


@contextmanager
def patches(opt):
    """Each patch lets the user's call through only on the right piece."""
    DataLoader = torch.utils.data.DataLoader
    orig_iter = DataLoader.__iter__
    orig_zero = torch.optim.Optimizer.zero_grad
    orig_sched = torch.optim.lr_scheduler.LRScheduler.step
    orig_clip = torch.nn.utils.clip_grad_norm_
    orig_back = torch.Tensor.backward
    orig_step = opt.step  # per instance: AdamW overrides `step` and never calls super()

    def first():
        return Split.piece == 0

    def last():
        return Split.piece == Split.n - 1

    def iterate(self):
        if Split.source is None:
            Split.source = orig_iter(self)
        source = Split.source

        def pieces():
            while True:
                if Split.replay is not None:
                    batch, Split.replay = Split.replay, None
                else:
                    try:
                        batch = next(source)
                    except StopIteration:
                        return
                if batch.shape[0] % Split.n:
                    raise ValueError("a batch of %d does not split in %d" % (batch.shape[0], Split.n))
                Split.current = batch
                for p, piece in enumerate(batch.chunk(Split.n)):
                    Split.piece = p
                    yield piece
                Split.piece = 0

        return pieces()

    def zero_grad(self, set_to_none=True):
        if first():
            orig_zero(self, set_to_none)

    def sched_step(self, *a, **k):
        if last():
            orig_sched(self, *a, **k)

    def clip(params, *a, **k):
        if last():
            return orig_clip(params, *a, **k)
        return torch.tensor(float("nan"))

    def backward(self, gradient=None, *a, **k):
        # The user's loss is a mean over their piece: 1/n makes the pieces' sum the batch's mean.
        if gradient is None and self.numel() == 1 and Split.n > 1:
            gradient = torch.full_like(self, 1.0 / Split.n)
        return orig_back(self, gradient, *a, **k)

    def step(*a, **k):
        if last():
            result = orig_step(*a, **k)
            Counter.step += 1
            return result

    Split.real_zero = lambda: orig_zero(opt, True)
    DataLoader.__iter__ = iterate
    torch.optim.Optimizer.zero_grad = zero_grad
    torch.optim.lr_scheduler.LRScheduler.step = sched_step
    torch.nn.utils.clip_grad_norm_ = clip
    torch.Tensor.backward = backward
    opt.step = step
    try:
        yield
    finally:
        DataLoader.__iter__ = orig_iter
        torch.optim.Optimizer.zero_grad = orig_zero
        torch.optim.lr_scheduler.LRScheduler.step = orig_sched
        torch.nn.utils.clip_grad_norm_ = orig_clip
        torch.Tensor.backward = orig_back
        opt.step = orig_step
        Split.n, Split.piece, Split.replay, Split.source = 1, 0, None, None
        Counter.step = 0


def checkpoint_blocks(model):
    """Activation checkpointing on every repeated block, without touching the model's code.

    Which modules are the blocks is a guess here (the ``ModuleList``); Ravex
    would need a rule for it. Reentrant, so the meter below also sees what the
    backward recomputes; the numbers are the non-reentrant variant's too.
    """
    for blk in model.blocks:
        if getattr(blk, "_checkpointed", False):
            continue
        orig = blk.forward
        blk.forward = lambda x, _f=orig: checkpoint(_f, x, use_reentrant=True)
        blk._checkpointed = True


# ─── measuring activations, and a simulated GPU limit ───────────────


class SimulatedOOM(torch.OutOfMemoryError):
    pass


class ActivationMeter:
    """Bytes of the tensors saved for the backward, once per storage.

    A tensor counts while the graph holds it; when the backward lets it go,
    a finalizer takes it off. The peak is the largest sum. Over ``budget``,
    the next save raises as a GPU would.
    """

    class _Box:
        __slots__ = ("t", "__weakref__")

        def __init__(self, t):
            self.t = t

    def __init__(self, model, budget=None):
        self.params = {p.untyped_storage().data_ptr() for p in model.parameters()}
        self.live = {}
        self.now = 0
        self.peak = 0
        self.budget = budget

    def pack(self, t):
        box = self._Box(t)
        ptr = t.untyped_storage().data_ptr()
        if ptr in self.params:
            return box
        if ptr in self.live:
            self.live[ptr][1] += 1
        else:
            self.live[ptr] = [t.untyped_storage().nbytes(), 1]
            self.now += self.live[ptr][0]
            self.peak = max(self.peak, self.now)
            if self.budget is not None and self.now > self.budget:
                raise SimulatedOOM("simulated CUDA out of memory")
        weakref.finalize(box, self._free, ptr)
        return box

    def _free(self, ptr):
        entry = self.live.get(ptr)
        if entry is None:
            return
        entry[1] -= 1
        if entry[1] == 0:
            self.now -= entry[0]
            del self.live[ptr]

    @staticmethod
    def unpack(box):
        return box.t

    def reset(self):
        gc.collect()
        self.live, self.now = {}, 0

    @contextmanager
    def on(self):
        with torch.autograd.graph.saved_tensors_hooks(self.pack, self.unpack):
            yield


# ─── the sections ───────────────────────────────────────────────────


def train(parts, steps, *, n=1, ac=False, dtype=torch.float64, norm="ln", batch=B, **kw):
    model, opt, sched = build(dtype, norm)
    if ac:
        checkpoint_blocks(model)
    with patches(opt):
        Split.n = n
        user_train(model, opt, sched, loader(parts, batch), steps, **kw)
    return flat(model)


def diff(a, b):
    return {"max_abs": (a - b).abs().max().item(), "relative": ((a - b).norm() / b.norm()).item()}


def same(d):
    return d["relative"] < 1e-12


def _table(header, rows):
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for row in rows:
        print("| " + " | ".join(str(c) for c in row) + " |")


def equivalence():
    steps = 30
    data = [markov_tokens(B * steps, T, seed=1)]
    ref = train(data, steps)
    out = {}
    for name, kw in [("split in 2", dict(n=2)), ("split in 4", dict(n=4)),
                     ("activation checkpointing", dict(ac=True)), ("checkpointing + split in 2", dict(ac=True, n=2))]:
        out[name] = diff(train(data, steps, **kw), ref)
    # The user's own accumulation: batches of 8, a step every 2, against the same split.
    theirs = train(data, steps, batch=8, user_accum=2)
    out["user accumulates 2 with their own counter + split in 2"] = diff(
        train(data, steps, batch=8, user_accum=2, n=2), theirs)
    out["control: user's accumulation against the whole batch"] = diff(theirs, ref)
    # float32's floor: the same arithmetic, only the order of the sums changed.
    out["float32: split in 2 against the whole batch"] = diff(
        train(data, steps, dtype=torch.float32, n=2), train(data, steps, dtype=torch.float32))
    print("\n## 1. Weights after %d steps against the whole batch (float64)\n" % steps)
    _table(["arm", "max abs diff", "relative diff"],
           [(k, "%.1e" % v["max_abs"], "%.1e" % v["relative"]) for k, v in out.items()])
    return out


def breaking():
    steps = 10
    data = [markov_tokens(B * steps, T, seed=2)]
    out = {}

    def case(name, **kw):
        try:
            out[name] = diff(train(data, steps, n=2, **kw), train(data, steps, **kw))
        except Exception as exc:  # a case that raises is the good kind of broken
            out[name] = {"error": "%s: %s" % (type(exc).__name__, exc)}

    case("packed tokens, mean loss (pretraining)")

    # Right padding: every sequence its own length, the mean over its real tokens.
    g = torch.Generator().manual_seed(5)
    lengths = ((torch.rand(B * steps, generator=g) * 0.9 + 0.1) * T).long()

    def padded(logits, tgt):
        start = padded.at
        padded.at += tgt.shape[0]
        real = lengths[start:padded.at].unsqueeze(1)
        t = tgt.masked_fill(torch.arange(tgt.shape[1]) >= real, -100)
        return F.cross_entropy(logits.reshape(-1, V), t.reshape(-1), ignore_index=-100)

    padded.at = 0
    ref = train(data, steps, loss_fn=padded)
    padded.at = 0
    out["padding, mean over the real tokens"] = diff(train(data, steps, loss_fn=padded, n=2), ref)
    case("loss with reduction='sum'",
         loss_fn=lambda lg, t: F.cross_entropy(lg.reshape(-1, V), t.reshape(-1), reduction="sum") / 1e4)
    case("BatchNorm instead of LayerNorm", norm="bn")
    case("a batch size written into the loop", hard_batch=B)

    print("\n## 2. Where splitting in 2 changes the weights (float64, %d steps)\n" % steps)
    rows = []
    for k, v in out.items():
        if "error" in v:
            rows.append((k, "raises: `%s`" % v["error"][:60], "-"))
        else:
            rows.append((k, "same" if same(v) else "**different, silently**", "%.1e" % v["relative"]))
    _table(["case", "result", "relative diff"], rows)
    return out


ARMS = [("whole batch", {}), ("split in 2", dict(n=2)), ("split in 4", dict(n=4)),
        ("activation checkpointing", dict(ac=True)), ("checkpointing + split in 2", dict(ac=True, n=2))]


def _peak(t, n=1, ac=False):
    model, opt, sched = build(torch.float32)
    if ac:
        checkpoint_blocks(model)
    meter = ActivationMeter(model)
    with patches(opt), meter.on():
        Split.n = n
        user_train(model, opt, sched, loader([markov_tokens(B, t, 3)], B), 1)
    return meter.peak, model


def memory():
    _, model = _peak(T)
    params, states = state_bytes(model)
    out = {"parameters": params, "state_bytes": states, "arms": {}}
    rows = []
    base = None
    for name, kw in ARMS:
        short, _ = _peak(T, **kw)
        long_, _ = _peak(2 * T, **kw)
        total = states + long_
        base = base or total
        out["arms"][name] = {"activations_t%d" % T: short, "activations_t%d" % (2 * T): long_,
                             "total_t%d" % (2 * T): total, "of_whole_batch": total / base}
        rows.append((name, "%.0f MB" % (short / MB), "%.0f MB" % (long_ / MB), "%.0f MB" % (total / MB),
                     "%.0f%%" % (100 * total / base)))
    print("\n## 3. Memory (float32, batch %d)\n" % B)
    print("%.1f M parameters; weights + gradients + AdamW: %.0f MB.\n" % (params / 1e6, states / MB))
    _table(["arm", "activations T=%d" % T, "T=%d" % (2 * T), "total T=%d" % (2 * T), "of the whole batch"], rows)
    return out


def timing(repeats=3, steps=5):
    out = {}
    rows = []
    base = None
    for name, kw in ARMS:
        best = []
        for _ in range(repeats):
            data = [markov_tokens(B * (steps + 1), 2 * T, 4)]
            model, opt, sched = build(torch.float32)
            if kw.get("ac"):
                checkpoint_blocks(model)
            with patches(opt):
                Split.n = kw.get("n", 1)
                user_train(model, opt, sched, loader(data, B), 1)  # warm-up
                t0 = time.perf_counter()
                user_train(model, opt, sched, loader(data, B), steps + 1)
                best.append((time.perf_counter() - t0) / steps)
        s = min(best)
        base = base or s
        out[name] = {"s_per_step": s, "of_whole_batch": s / base}
        rows.append((name, "%.3f" % s, "%.2fx" % (s / base)))
    print("\n## 4. Seconds per optimizer step (float32, CPU, %d threads, T=%d)\n" % (torch.get_num_threads(), 2 * T))
    _table(["arm", "s/step", "of the whole batch"], rows)
    return out


def _skip(parts, rows):
    out = []
    for p in parts:
        take = min(rows, len(p))
        rows -= take
        if take < len(p):
            out.append(p[take:])
    return out


def _train_saving(model, opt, sched, parts, batch, steps, every, saves):
    """The user's loop, with a save every ``every`` steps taken from outside it."""
    if not saves:
        saves.update(step=0, rows=0, model=copy.deepcopy(model.state_dict()),
                     opt=copy.deepcopy(opt.state_dict()), sched=copy.deepcopy(sched.state_dict()))
    start_rows, start_step = saves["rows"], Counter.step
    orig = opt.step

    def step_and_save(*a, **k):
        before = Counter.step
        result = orig(*a, **k)
        if Counter.step != before and Counter.step % every == 0:
            saves.update(step=Counter.step, rows=start_rows + (Counter.step - start_step) * batch,
                         model=copy.deepcopy(model.state_dict()), opt=copy.deepcopy(opt.state_dict()),
                         sched=copy.deepcopy(sched.state_dict()))
        return result

    opt.step = step_and_save
    try:
        user_train(model, opt, sched, loader(parts, batch), steps)
    finally:
        opt.step = orig


def scenario():
    first, second = 20, 20
    parts = [markov_tokens(B * first, T, 6), markov_tokens(B * second, 2 * T, 7)]
    steps = first + second
    ref = train(parts, steps)

    model, opt, sched = build(torch.float64)
    meter = ActivationMeter(model)
    with patches(opt), meter.on():
        user_train(model, opt, sched, loader([parts[0][:B]], B), 1)
    budget = int(meter.peak * 1.25)

    out = {"budget_bytes": budget, "policies": {}}
    rows = []

    def run(name, ladder, save_every=None):
        model, opt, sched = build(torch.float64)
        meter = ActivationMeter(model, budget)
        ooms, used, redone, saved, batch, data = 0, [], 0, {}, B, parts
        result = None
        with patches(opt):
            rungs = iter(ladder)
            while True:
                try:
                    with meter.on():
                        if save_every:
                            _train_saving(model, opt, sched, data, batch, steps, save_every, saved)
                        else:
                            user_train(model, opt, sched, loader(data, batch), steps)
                    break
                except SimulatedOOM:
                    ooms += 1
                    meter.reset()
                    rung = next(rungs, None)
                    if rung is None:
                        result = {"steps": Counter.step, "ooms": ooms, "rungs": used, "finished": False}
                        break
                    used.append(rung)
                    if save_every:
                        # As a restart would: back to the last save, with half the batch.
                        redone += Counter.step - saved["step"]
                        model.load_state_dict(saved["model"])
                        opt.load_state_dict(saved["opt"])
                        sched.load_state_dict(saved["sched"])
                        Counter.step = saved["step"]
                        Split.source, Split.replay = None, None
                        Split.real_zero()
                        data = _skip(parts, saved["rows"])
                        batch //= 2
                        continue
                    # The step in flight is dropped and its batch run again, one rung up.
                    Split.real_zero()
                    Split.replay = Split.current
                    if rung == "checkpointing":
                        checkpoint_blocks(model)
                    else:
                        Split.n = int(rung.split()[-1])
            if result is None:
                result = {"steps": Counter.step, "ooms": ooms, "rungs": used, "finished": True,
                          "redone_steps": redone, "against_unlimited": diff(flat(model), ref)}
        out["policies"][name] = result
        if result["finished"]:
            verdict = "same" if same(result["against_unlimited"]) else "**different**"
            verdict += " (%.1e)" % result["against_unlimited"]["relative"]
        else:
            verdict = "run lost"
        rows.append((name + (" (%d steps redone)" % redone if save_every else ""),
                     "%d of %d" % (result["steps"], steps), ooms, ", ".join(used) or "-", verdict))

    run("no recovery (today)", [])
    run("split, then checkpointing", ["split 2", "split 4", "split 8", "checkpointing"])
    run("checkpointing, then split", ["checkpointing", "split 2", "split 4", "split 8"])
    run("back to the save every 8 steps, half the batch, no accumulation", ["half"] * 4, save_every=8)

    print("\n## 5. An OOM halfway (float64)\n")
    print("%d steps of %d tokens, then %d of %d. Memory for activations: %.0f MB, the first phase's "
          "peak plus 25%%.\n" % (first, T, second, 2 * T, budget / MB))
    _table(["policy", "steps done", "OOMs", "rungs used", "final weights against a run with no limit"], rows)
    return out


SECTIONS = {"equivalence": equivalence, "breaking": breaking, "memory": memory, "timing": timing,
            "scenario": scenario}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--only", nargs="+", choices=list(SECTIONS), default=list(SECTIONS))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--json", type=Path, default=DEFAULT_JSON)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    results = {"machine": "%s %s" % (sys.platform, torch.__version__), "threads": args.threads}
    for name in args.only:
        results[name] = SECTIONS[name]()
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("\njson: %s" % args.json)


if __name__ == "__main__":
    main()
