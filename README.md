# Ravex

Checkpoint and resume for PyTorch training, from one decorator on the function
that trains. Inside that function nothing changes: Ravex notices the model, the
optimizer, the LR scheduler, the AMP scaler and the dataloader as they are
built, counts every `optimizer.step()`, and writes a checkpoint on the cadence
you configured. If the process dies, running the same command again picks up
where it stopped.

Use it on its own, with no account; or send its metrics to the free
[GPU Zero](https://gpuzero.dev/?utm_source=github&utm_medium=readme&utm_campaign=ravex) console,
with a token and no cloud keys; or let GPU Zero start the GPUs too, in your own
RunPod, vast.ai, Scaleway or AWS account.

## Install

```bash
pip install ravex
```

Ravex is pure Python and needs Python 3.11 or later. It does not depend on
torch, so that it attaches to whatever build you already have (CUDA, ROCm, CPU)
instead of pulling another one in. On a machine without torch, install it
first, the build for your hardware from [pytorch.org](https://pytorch.org/get-started/locally/),
or for a quick try on a CPU:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

On Python 3.10 or older `pip install ravex` stops with "No matching
distribution found for ravex": every release that said it ran there is yanked.
Check `python --version`.

torch's CPU wheels do not bring NumPy, and torch says so on import with a
`UserWarning: Failed to initialize NumPy`. It is torch's and harmless, and
`pip install numpy` silences it; with NumPy installed Ravex also restores its
RNG on a resume.

Its default checkpoint engine is [Moonclip](https://github.com/gpuzero-dev/moonclip),
installed with `pip install "ravex[moonclip]"`. Moonclip publishes wheels for
Linux on x86_64 and aarch64 and for macOS on Apple silicon; elsewhere it has
to be built from source, and where it is not installed Ravex says so and falls
back to `torch_save`.

## Use

This runs as it is, on a CPU, in a few seconds. Save it as `train.py`:

```python
import torch
import ravex

@ravex.train_loop(max_steps=2000)
def train():
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(16, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randn(4096, 16)
    data = torch.utils.data.TensorDataset(x, x.sum(dim=1, keepdim=True))
    loader = torch.utils.data.DataLoader(data, batch_size=32, shuffle=True)
    for epoch in range(100):
        for x, y in loader:
            loss = torch.nn.functional.mse_loss(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if ravex.step() % 200 == 0:
                print(f"step {ravex.step()}  loss {loss.item():.4f}")

train()
```

```bash
python train.py      # press Ctrl-C after a few lines
python train.py      # the first line is past where you stopped, not step 200
```

Ctrl-C ends in Python's traceback for `KeyboardInterrupt`, as in any script;
the line just above it says the run was not lost:

```text
ravex: stopped; step 600 is saved in ./checkpoints, and the same command resumes from it
```

The checkpoints are in `./checkpoints`; delete it to start over. Ravex says
two things on stderr, whatever the log level: where the first checkpoint went,
and, on a restart, the step it came back at:

```text
ravex: resumed from step 1400 in ./checkpoints; it stops at step 2000 (max_steps)
```

`announce=False` silences them; nothing is sent anywhere.

**Set `max_steps`.** It is the length of the whole training across restarts,
and it is what makes a resumed run end where the uninterrupted one would have:
without it, the resumed script runs its own `for epoch in range(100)` from the
top again, from the step it came back at, and trains more than the run that
never stopped. For longer examples, each of which the test suite stops and
resumes: [`examples/train_mlp.py`](examples/train_mlp.py), a DataLoader loop;
[`examples/train_gpt.py`](examples/train_gpt.py), a small GPT with nanoGPT's
loop, batches drawn with `torch.randint` and no DataLoader; and
[`examples/train_ddp.py`](examples/train_ddp.py), two processes with DDP on a
CPU under `torchrun`.

A resumed run continues rather than restarting from a good place, because
Ravex restores everything around the weights too: optimizer state, LR
scheduler, AMP loss scale, the torch, CUDA, Python and NumPy RNGs, and the
position in the dataset. The test suite holds it to the strong form of that: a
run killed at step 20 and resumed produces the same losses, step by step, and
the same final weights as the run that was never interrupted.

On SIGTERM (a spot preemption, `scancel`, `docker stop`) the training stops at
the next iteration, writes a final checkpoint and exits with status 143; run
the same command again and it resumes there. That is on by default, and
`preemption_handler=False` turns it off. Any other keyword argument to `train_loop` is a
configuration override, and an unknown name raises `TypeError` rather than
being ignored.

The decorator is the only way in: nothing is ever checkpointed by code that
does not say so. Importing Ravex does nothing until a decorated function is
called, and its patches on PyTorch come off when that function returns or
raises.

**What it charts on its own.** With nothing in the script but the decorator:
the learning rate, the time per step and the gradient norm; for a language
model the tokens and samples per second per GPU, the TFLOP/s and the MFU (on a
GPU Ravex knows the peak of); the goodput, where the step time goes (data,
saves, rounds) and, given the machine's price, the cost per million tokens; given an index of the benchmarks, how much of
MMLU, HellaSwag, GSM8K and ARC the data contains (`ravex contamination build`);
histograms per layer of the weights, the gradients, the update-to-weight
ratio and the activations, for the embedding, the first, middle and last block
and the head; and the machine's GPU, CPU and memory. Log the loss as
`train/loss` (and `val/loss`) with `ravex.log` and the perplexity comes
with it. The full list, and how each is measured, is in
[docs/configuration.md](docs/configuration.md#metrics).

When "noticed on its own" is a guess, such as two models of which only one
trains, or an optimizer built before the function was entered, name it with
`ravex.track(model, optimizer)`. What is not a torch object, such as an EMA
whose shadow weights sit in a dict, the best metric so far or an
early-stopping counter, Ravex cannot notice at all: declare it with
`ravex.track(state=stats)`, a dict it updates in place on resume or an object
with `state_dict()` and `load_state_dict()`. The one moment a checkpoint is consistent,
the top of an iteration, Ravex takes from the `DataLoader` iterator or, in a
loop without one, from the first forward of the trained model after each
step; `ravex.batch_boundary()` hands it over by hand where neither is seen.

## Configuration

`ravex.yaml`, at or above the working directory:

```yaml
checkpoint_every: 500        # optimizer steps between checkpoints (default 100); see below for Moonclip
backend: moonclip            # moonclip | torch_save
storage:
  type: local                # local | s3 | r2
  path: ./checkpoints
keep_last: 5
max_steps: null              # stop at this step however many times the process restarted
sharded_checkpoints: gather  # gather | per_rank, for FSDP
```

Every option is also read from a `RAVEX_*` environment variable, which wins
over the file, and the keyword arguments to `train_loop` win over both. A
resume is the default (`resume: true`); `RAVEX_ENABLED=0` turns Ravex off for
one run without touching the code.

**How often it saves.** With `torch_save`, a checkpoint every
`checkpoint_every` steps, and `keep_last` of them are kept. With Moonclip, the
default, a checkpoint every `checkpoint_every` steps and, between two, as
many saves as Moonclip finds room for: it times what saving costs - the copy,
the write, the upload - and saves more often while it is cheap, down to a
delta at every step, so a crash costs as few steps as the machine allows.
`checkpoint_every` is also how often the store is synced to a bucket and the
window it keeps (the last that many steps and the full they stand on), and
`keep_last` is the most a window holds, in fulls' worth of bytes. `delta: false` goes back to one full save every
`checkpoint_every`
([docs](docs/configuration.md#saves-between-checkpoints)).

**Precision.** `save_dtype` (Moonclip only) stores parts of the checkpoint at
a lower precision to make it smaller. It is lossy: a run resumed from a
`bf16` optimizer state is close to, not identical with, the run that never
stopped. Leave it unset when a resume must be exact
([docs](docs/configuration.md#precision-per-component)).

**Storage.** Ravex decides when a checkpoint is due and what goes in it, and
puts it back into the live objects; Moonclip decides how the bytes are written
and where, bucket included, and how often to save between two checkpoints. So `storage` says where the bucket is, and the credentials are never
read by Ravex or from the config file: Moonclip reads them from
`MOONCLIP_S3_ACCESS_KEY` / `MOONCLIP_S3_SECRET_KEY`, the usual `AWS_*` pair, a
profile in `~/.aws/credentials`, or the machine's IAM role
([Moonclip's README](https://github.com/gpuzero-dev/moonclip#s3)). Restoring
reads only tensors and plain data from a checkpoint, never code (GPU-538,
`SECURITY.md`); write access to the bucket still decides what a resume trains
on, so give it only to what you trust with your runs.

**More than one GPU or machine.** DDP and FSDP resume on every rank. With FSDP,
`gather` writes one checkpoint that loads at any world size, bounded by what
rank 0 can hold; `per_rank` has each rank write its own shard, which is much
cheaper and resumes only at the same world size (`reshard_on_resume` handles a
different world size or 1D/2D/3D `DeviceMesh` layout after a restart, and
`@ravex.train_loop(elastic=True)` supports in-process regroup re-entry via
`ravex.request_regroup()`). Across machines without a bucket or a shared
filesystem, `replicate_every` copies each rank's store to a peer on another
machine, so losing one machine costs at most that many checkpoints; with a
bucket, a rank that comes up with an empty disk pulls its store back. Ravex
also trains across slow links between distant nodes with an outer loop that
exchanges parameter differences every `outer_inner_steps` instead of gradients
every step.

The full option list, with the measurements behind the defaults:
[docs/configuration.md](docs/configuration.md). How the patches, the step
count and the resume work: [docs/how-it-works.md](docs/how-it-works.md).
The Ravex ↔ Moonclip capability contract: [docs/moonclip-contract.md](docs/moonclip-contract.md).

## Next to other tools

- **PyTorch Lightning, Accelerate, the Hugging Face Trainer** have their own
  checkpointing, resumed by passing the checkpoint back. Ravex works under
  them as under a plain loop, since it hooks PyTorch itself, and also puts
  back the counter their loop stops on; it warns when the framework's own
  checkpointing would save the same thing twice. Use one of the two.
- **torch DCP** is a format and a save call; Ravex decides when to save, what,
  and how to put it back into a live run, and writes through Moonclip or
  `torch.save` (DCP is read, to resume from a checkpoint another framework
  wrote: `convert_foreign`).
- **W&B, MLflow** keep working as they are: Ravex does not touch their calls,
  and its own `ravex.log` is optional. Runs already logged there come over
  as Ravex stores of their own, scalars only, with `ravex import wandb
  entity/project/run_id --storage DIR` (it needs the `wandb` package),
  `ravex import neptune ./exports/data --storage DIR` for the Parquet files
  `neptune-exporter` writes (it needs `pyarrow`; `--run` picks one run where
  they hold several), or `ravex import table metrics.csv --storage DIR` for
  any CSV or JSONL file of metrics, a row per step or a row per value;
  `ravex ship` then sends one to a backend like any other run.
- **Slurm without internet on the compute nodes.** Metrics are written into
  the store, so a run whose endpoint it cannot reach trains on, and
  `ravex ship --storage DIR --endpoint URL` from the login node, on the shared
  filesystem, sends what it never could: during the run, after it ends or
  after a resume, every point once and all of it as one run, however many
  GPUs it had. Two `ship` on one store at once are one too many: the second
  exits 1 and leaves it to the first.

## Versioning and compatibility

Ravex is 0.x. A patch release (the last number) only fixes. A minor release
may change an option's default or remove what was deprecated, each said in the
CHANGELOG; what is removed warns for at least one minor release first. A
newer Ravex resumes runs an older one wrote. An older one does not resume a
newer one's checkpoint: it says so and starts from scratch, so pin a minor
version (`ravex~=0.13.0`) for a run that may restart on another machine.
Python 3.11 and later, each for as long as CPython supports it.

## Limits

- Under HuggingFace `Trainer` and Lightning the state comes back exactly, but
  with shuffling and dropout on, the resumed run sees a different random draw,
  because the framework drives the dataloader and the RNG on its own schedule.
  Plain loops, DDP and FSDP replay exactly. Under DDP that takes rebuilding
  its gradient buckets as the stopped run had them, which Ravex does unless
  the wrapper has a comm hook, `static_graph`, `find_unused_parameters` or
  mixed precision; with more than two ranks the order of the sum then differs
  on the first resumed step. Every rank gets its own random state back, so
  ranks that draw from their own seed resume their own draws; it is kept
  beside the store, so a rank whose machine and disk are gone comes back with
  rank 0's and says so. Kernels that are not deterministic by themselves
  (atomics, autotuning) differ between any two runs, resumed or not.
- An `IterableDataset` has no index sampler, so its position cannot be
  replayed unless the loader (e.g. `torchdata.stateful_dataloader.StatefulDataLoader`)
  or dataset exposes `state_dict()` and `load_state_dict()`, in which case Ravex
  saves and restores it natively; otherwise everything else is still restored.
  Stopped by a Ctrl-C or an error between a batch and its `optimizer.step()`,
  such a run skips that batch when it resumes; an index sampler is put back.
- A sharded model gets no final checkpoint at exit, since collecting one is a
  collective and ranks stop being in lockstep at shutdown; the newest
  checkpoint is the last periodic one.
- A failed checkpoint is lost, logged, and tried again at the next one;
  a failure inside Ravex never stops the training (`fallback_on_error`).
- Mid-run OOM recovery (`oom_recovery`, on by default) coordinates across ranks
  and escalates through activation checkpointing, opt-in micro-batch splitting
  (`split_on_oom=True`, safe only for packed fixed-length batches with mean
  loss), and optimizer CPU offload before stopping cleanly. An OOM inside
  `optimizer.step()` rolls back to the last checkpoint on disk instead of
  saving potentially half-updated weights. See
  [`docs/configuration.md`](docs/configuration.md#automatic-oom-recovery).

What changed between versions is in the [CHANGELOG](CHANGELOG.md).

## Ravex and GPU Zero

[GPU Zero](https://gpuzero.dev) is a hosted service built on Ravex and
Moonclip: it shows a run's metrics and checkpoints, resumes or forks it from
any checkpoint, and starts GPUs in your own cloud account for it. Ravex does
not need it, and sends it nothing unless a run is given its address.

## Development

```bash
pip install -e ".[dev]"
pytest tests/unit
```

`tests/unit` runs in one process on any OS. `tests/distributed` and
`integration/` start several processes, use `torchrun` or kill a process with
SIGKILL, and need Linux. The integration tests run in their own image, with
`--init` so that the SIGKILL they send is not a no-op:

```bash
docker build -f integration/Dockerfile -t ravex-integration .
docker run --rm --init ravex-integration
```

## Licence

Apache-2.0 — [GPU Zero](https://gpuzero.dev)
