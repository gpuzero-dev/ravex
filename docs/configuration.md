# Configuration

Ravex resolves its configuration from three places. Later ones win:

1. built-in defaults
2. `ravex.yaml` — at `RAVEX_CONFIG`, or the first one found walking up from the
   working directory
3. `RAVEX_*` environment variables

Environment variables come last on purpose: a platform or a CI job has to be
able to override a config file committed to the user's repository.

Check what a given directory resolves to:

```bash
ravex status
```

## Options

Options are grouped into four tiers: **Core** (what most runs touch),
**Distributed, preemption, and outer loop**, **Telemetry, metrics, and logging**,
and **Advanced, storage engine, and diagnostics**. All keys remain flat in
`ravex.yaml` and `RAVEX_*` environment variables.

### Core options

| Key | Env var | Default | What it does |
|---|---|---|---|
| `enabled` | `RAVEX_ENABLED` | `true` | Master switch. `RAVEX_ENABLED=0` disables Ravex for one run. |
| `checkpoint_every` | `RAVEX_CHECKPOINT_EVERY` | `100` | Optimizer steps between checkpoints. Not micro-batches: with gradient accumulation, one accumulation cycle is one step. With Moonclip and `delta` on, Moonclip saves between checkpoints as often as saving costs it room to, and this is how often the store goes to the bucket, and the window the store keeps: the last this many steps and the full they stand on. See [Saves between checkpoints](#saves-between-checkpoints). |
| `max_steps` | `RAVEX_MAX_STEPS` | `null` | Hard stop, in optimizer steps. See [Step budgets](#step-budgets). |
| `backend` | `RAVEX_BACKEND` | `moonclip` | `moonclip` or `torch_save`; another name is reported and read as `moonclip`. Falls back to `torch_save` if Moonclip is missing, or will not open a store that is still empty; on a store with checkpoints in it the run stops. |
| `storage` | `RAVEX_STORAGE_*` | `local` (`./checkpoints`) | Where checkpoints go (`local`, `s3`, or `r2`). |
| `keep_every` | `RAVEX_KEEP_EVERY` | `0` | Moonclip only: keep for good a full checkpoint every this many steps, to fork from later. The first save at or past each multiple is written as a full and pinned, whatever `keep_last` and the window drop. Each weighs a whole checkpoint. `0` keeps none. |
| `keep_last` | `RAVEX_KEEP_LAST` | `5` | Checkpoints to retain. Older ones are deleted. With Moonclip and `delta` on, where `checkpoint_every` is the window, the most a window may hold instead, in fulls' worth of bytes. |
| `resume` | `RAVEX_RESUME` | `true` | Look for an existing checkpoint at startup. Set false to always start clean. |
| `checkpoint_on_exit` | `RAVEX_CHECKPOINT_ON_EXIT` | `true` | Take a final checkpoint when the process exits normally or on SIGTERM. |

### Distributed, preemption, and outer loop

| Key | Env var | Default | What it does |
|---|---|---|---|
| `sharded_checkpoints` | `RAVEX_SHARDED_CHECKPOINTS` | `gather` | How FSDP state is written: `gather` or `per_rank`. See [Sharded models](#sharded-models). |
| `sharded_cpu_offload` | `RAVEX_SHARDED_CPU_OFFLOAD` | `null` (`auto`) | Whether FSDP `per_rank` calls `get_state_dict(..., cpu_offload=True)`. `auto` leaves shards on device for Moonclip's pinned staging and uses `cpu_offload=True` for `torch_save`. |
| `reshard_on_resume` | `RAVEX_RESHARD_ON_RESUME` | `false` | Resume a `per_rank` checkpoint at a different world size, rebuilding each shard from the old ones. See [Resuming onto a different number of ranks](#resuming-onto-a-different-number-of-ranks). |
| `replicate_every` | `RAVEX_REPLICATE_EVERY` | `10` | Checkpoints between copies of each rank's store to a peer on another machine. Only ever used when the storage turns out to be neither remote nor shared. `0` turns it off. See [More than one machine](#more-than-one-machine). |
| `replication_transport` | `RAVEX_REPLICATION_TRANSPORT` | `auto` | How replica bytes travel between ranks: `sockets`, `collectives`, or `auto`. |
| `agreement_transport` | `RAVEX_AGREEMENT_TRANSPORT` | `auto` | Where ranks agree on small values: `store`, `collectives`, or `auto`. |
| `handle_sigterm` | `RAVEX_HANDLE_SIGTERM` | `true` | On SIGTERM — the signal a preempted spot instance receives, and what `scancel`, `docker stop` and `timeout` send — stop at the next iteration, write a final checkpoint and exit with status 143. Only installed if nothing else has claimed the signal, and removed when the run ends. See [SIGTERM on one machine](#sigterm-on-one-machine). |
| `emergency_coordination` | `RAVEX_EMERGENCY_COORDINATION` | `true` | For sharded models split across more than one machine only: wait for every rank to notice a SIGTERM before attempting the collective save FSDP checkpointing needs. No effect on a replicated (DDP) job or a single machine. See [Emergency checkpoint on preemption](#emergency-checkpoint-on-preemption-sharded-models). |
| `emergency_check_every` | `RAVEX_EMERGENCY_CHECK_EVERY` | `1` | Optimizer steps between checks for a SIGTERM on any rank. Only spent when `emergency_coordination` is active for this run (sharded, multi-machine). |
| `emergency_timeout` | `RAVEX_EMERGENCY_TIMEOUT` | `20` | Seconds before the SIGTERM-detection channel gives up, if the rank that raised it disappears before the others get there. Isolated from the main process group's own timeout — see the section below. |
| `emergency_transport` | `RAVEX_EMERGENCY_TRANSPORT` | `auto` | How the ranks learn one of them was preempted: `store` announces the step everybody saves at on the rendezvous store, `collectives` asks with an `all_reduce` every step, `auto` takes the store where there is one. See [What a step of a run nobody preempts pays for this](#what-a-step-of-a-run-nobody-preempts-pays-for-this). |
| `preemption_notice` | `RAVEX_PREEMPTION_NOTICE` | unset | Seconds from SIGTERM to SIGKILL on the provider. When the last checkpoint cost more than this, a preempted rank does not attempt the coordinated save and flushes the last periodic one instead. See [When the save cannot fit the notice](#when-the-save-cannot-fit-the-notice). |
| `outer_loop` | `RAVEX_OUTER_LOOP` | `false` | Train across distant nodes exchanging parameter deltas every `outer_inner_steps` instead of gradients every step. |
| `outer_inner_steps` | `RAVEX_OUTER_INNER_STEPS` | `500` | Local optimizer steps per outer round (`auto` enables `outer_auto_steps`). |
| `outer_auto_steps` | `RAVEX_OUTER_AUTO_STEPS` | `false` | Adjust `outer_inner_steps` toward the target `outer_network_share`. |
| `outer_network_share` | `RAVEX_OUTER_NETWORK_SHARE` | `null` | Target share of round time spent waiting for the network (default `0.25` blocking, `0.0` overlapped). |
| `outer_min_inner_steps` / `outer_max_inner_steps` | `RAVEX_OUTER_MIN_INNER_STEPS` / `RAVEX_OUTER_MAX_INNER_STEPS` | `32` / `2000` | Bounds for `outer_auto_steps`. |
| `outer_min_rounds` | `RAVEX_OUTER_MIN_ROUNDS` | `5` | Minimum rounds left in a run with `max_steps` when `outer_auto_steps` chooses `H`. |
| `outer_round_seconds` | `RAVEX_OUTER_ROUND_SECONDS` | `0.0` | Close rounds by wall clock as well as step count (`0` disables). |
| `outer_lr` / `outer_momentum` / `outer_momentum_warmup` | `RAVEX_OUTER_LR` / `RAVEX_OUTER_MOMENTUM` / `RAVEX_OUTER_MOMENTUM_WARMUP` | `0.7` / `0.7` / `0` | Outer Nesterov optimizer hyperparameters. |
| `outer_combine` | `RAVEX_OUTER_COMBINE` | `mean` | Delta combination mode: `mean`, `normalized`, or `step_weighted`. |
| `outer_deadline` | `RAVEX_OUTER_DEADLINE` | `900` | Seconds to wait for peers' reports before closing the round without them. |
| `outer_save_dtype` / `outer_error_feedback` | `RAVEX_OUTER_SAVE_DTYPE` / `RAVEX_OUTER_ERROR_FEEDBACK` | `null` / `false` | Compress outer deltas (`bf16`, `fp8`, `fp8_block`, `fp4_block`) and carry quantization residual to the next round. |
| `outer_overlap` | `RAVEX_OUTER_OVERLAP` | `false` | Keep training while round deltas travel in the background. |
| `outer_root` | `RAVEX_OUTER_ROOT` | `null` | Directory for round report staging (default `<storage.path>.rounds`). |
| `outer_rendezvous` / `outer_member` / `outer_job` / `outer_min_nodes` / `outer_region` | `RAVEX_RENDEZVOUS` / `RAVEX_OUTER_MEMBER` / `RAVEX_OUTER_JOB` / `RAVEX_OUTER_MIN_NODES` / `RAVEX_OUTER_REGION` | `null` / `null` / `default` / `2` / `null` | Standalone rendezvous addresses, member slot, job name, starting node count, and region label. |

### Telemetry, metrics, and logging

| Key | Env var | Default | What it does |
|---|---|---|---|
| `metrics` | `RAVEX_METRICS` | `true` | Write what `ravex.log` is given, and the metrics Ravex takes on its own, to `metrics/` in the store. See [Metrics](#metrics). |
| `metrics_every` | `RAVEX_METRICS_EVERY` | `10` | Steps between two records of the automatic step metrics: learning rate per param group, time per step, and the gradient norm. |
| `training_metrics` | `RAVEX_TRAINING_METRICS` | `true` | Take the gradient norm and the parameter histograms on Ravex's own, from the parameters the optimizer steps. `false` leaves the learning rate and time per step. See [Metrics](#metrics). |
| `histograms_every` | `RAVEX_HISTOGRAMS_EVERY` | `200` | Steps between two histograms of the weights and gradients of the largest parameters. `0` turns them off. |
| `system_metrics_every` | `RAVEX_SYSTEM_METRICS_EVERY` | `30` | Seconds between two samples of the machine: GPU utilisation and memory, CPU, RAM. `0` turns them off. |
| `price_per_hour` | `RAVEX_PRICE_PER_HOUR` | none | What the machine costs an hour, in dollars, for `perf/usd_per_m_tokens`. Whoever rents the machine sets it; without it no cost is written. |
| `contamination_index` | `RAVEX_CONTAMINATION_INDEX` | none | The benchmarks' n-gram index the training data is checked against, built by `ravex contamination build` for the model's tokenizer: a local path or `s3://bucket/key`. Without it no `data/*` metric is written. See [Metrics](#metrics). |
| `contamination_every` | `RAVEX_CONTAMINATION_EVERY` | `10` | Steps between two samples of a training forward's token ids for that check. |
| `contamination_rows` | `RAVEX_CONTAMINATION_ROWS` | `8` | How many rows of the batch each sample reads. |
| `metrics_chunk_every` | `RAVEX_METRICS_CHUNK_EVERY` | `15` | Seconds between two metric chunks: how late a reader of the bucket sees a value, and the most a crash loses. See [Metrics](#metrics). |
| `metrics_endpoint` / `metrics_token` | `RAVEX_METRICS_ENDPOINT` / `RAVEX_METRICS_TOKEN` | `null` / `null` | Hosted backend endpoint and bearer token for shipping runs and metrics. |
| `audit_log` | `RAVEX_AUDIT_LOG` | `false` | Append one hash-chained entry per durable checkpoint to `audit.jsonl` in the store: step, content fingerprint, config digest. See [Audit trail](#audit-trail). |
| `run_id` | `RAVEX_RUN_ID` | `null` | Recorded in checkpoint metadata, and the run's id in `run.json` when the store is new; also used as the storage prefix when none is set. See [The run as a document](#the-run-as-a-document). |
| `name` | `RAVEX_NAME` | `null` | What a person calls this run, written into `run.json`. Unlike `run_id` it may repeat between experiments. Defaults to the store directory's name. |
| `announce` | `RAVEX_ANNOUNCE` | `true` | One line on stderr from rank 0, whatever the log level: where the first checkpoint went, and on a restart the step it resumed or forked from and where it will stop. `false` silences them. Nothing is sent anywhere. |
| `log_file` | `RAVEX_LOG_FILE` | `null` | Log destination. Unset means stderr, WARNING and above only. |
| `log_level` | `RAVEX_LOG_LEVEL` | `INFO` | |

### Advanced, storage engine, and diagnostics

| Key | Env var | Default | What it does |
|---|---|---|---|
| `full_every` | `RAVEX_FULL_EVERY` | `0` | Moonclip with `delta` on: steps between full snapshots. Every delta is taken against the last full. `0` means `checkpoint_every`, a full once a window. |
| `resume_step` | `RAVEX_RESUME_STEP` | `null` | Come back at this step instead of the newest. A step the store does not hold stops the run and lists the ones it has; see [The run as a document](#the-run-as-a-document). |
| `require_resume` | `RAVEX_REQUIRE_RESUME` | `false` | Stop instead of starting from step 0 when no checkpoint is found or the model no longer fits. |
| `fork_from` / `fork_step` | `RAVEX_FORK_FROM` / `RAVEX_FORK_STEP` | `null` / `null` | Start a new run from another run's store (local or `s3://`) and optional step. |
| `keep_hyperparameters` | `RAVEX_KEEP_HYPERPARAMETERS` | `false` | Keep the script's current hyperparameters on resume instead of restoring the checkpoint's. |
| `delta` | `RAVEX_DELTA` | `true` | Moonclip only: Moonclip saves between checkpoints as often as saving costs it room to, deltas while they pay. Off, a full every `checkpoint_every`. See [Saves between checkpoints](#saves-between-checkpoints). |
| `compression` | `RAVEX_COMPRESSION` | `zstd` | `zstd` or `none`. |
| `compression_level` | `RAVEX_COMPRESSION_LEVEL` | `3` | zstd level. |
| `save_dtype` | `RAVEX_SAVE_DTYPE` | `null` | Moonclip only: what precision each part of the checkpoint is stored at. A dtype for everything, or a mapping of component to dtype. See [Precision per component](#precision-per-component). |
| `keep_base_in_memory` | `RAVEX_KEEP_BASE_IN_MEMORY` | `true` | Moonclip only: keep the last full snapshot's bytes resident so the next delta does not have to read them back. Costs a copy of the saved state. See [The write path](#the-write-path). |
| `async_save` | `RAVEX_ASYNC_SAVE` | `true` | Moonclip only: write in the background. Off, the loop stops until the checkpoint is durable. Diagnostic; see [The write path](#the-write-path). |
| `convert_foreign` | `RAVEX_CONVERT_FOREIGN` | `false` | Resume from a checkpoint another framework wrote — DeepSpeed ZeRO, or a torch distributed checkpoint (which is what Megatron-core writes). See [Resuming from another framework's checkpoint](#resuming-from-another-frameworks-checkpoint). |
| `track_dataloaders` | `RAVEX_TRACK_DATALOADERS` | `true` | Track and restore the dataset position. |
| `track_rng` | `RAVEX_TRACK_RNG` | `true` | Save and restore torch / CUDA / Python / NumPy RNG state. |
| `fallback_on_error` | `RAVEX_FALLBACK_ON_ERROR` | `true` | On an unexpected error, log it and let training continue; the checkpoint is retried at the next one. Set `false` to raise instead. |
| `oom_recovery` | `RAVEX_OOM_RECOVERY` | `true` | Coordinate across ranks on mid-run OOM and step down a recovery ladder on the same machine (`activation_checkpointing`, optional `split_2`/`split_4`/`split_8`, `optimizer_cpu_offload`) before stopping cleanly. See [Automatic OOM recovery](#automatic-oom-recovery). |
| `split_on_oom` | `RAVEX_SPLIT_ON_OOM` | `false` | Allow micro-batch splitting (`split_2`, `split_4`, `split_8`) during OOM recovery. Opt-in because dividing loss by `N` is exact only for packed fixed-length token batches with a mean reduction. |
| `oom_memory_margin` | `RAVEX_OOM_MEMORY_MARGIN` | `0.10` | Warn once during steps 1–3 if free CUDA headroom `(total - peak) / total` drops below this fraction (in `[0.0, 1.0)`). Set `0` to disable. |
| `frameworks.auto_detect` | — | `true` | Whether to identify the training framework in use. File only: there is no environment variable for it. |

### Automatic OOM recovery

When `oom_recovery: true` (the default), Ravex sets
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` at startup if neither
`PYTORCH_CUDA_ALLOC_CONF` nor `PYTORCH_ALLOC_CONF` is set, and warns once
during steps 1–3 when CUDA memory headroom falls below `oom_memory_margin`.

On a mid-run OOM, ranks coordinate over the rendezvous store (falling back to
collectives) so every rank agrees on the highest-severity phase and the next
rung supported by all ranks:

1. **`activation_checkpointing`** — wraps blocks in the largest
   `nn.ModuleList` (at least 2 blocks) with `use_reentrant=False`. Bit-identical
   gradients, moderate extra compute.
2. **`split_2` / `split_4` / `split_8`** — **opt-in only** via
   `split_on_oom: true`. Splits each batch along dimension 0, scales backward
   by `1 / N`, and defers `zero_grad`, `clip_grad_norm_`, `optimizer.step`, LR
   scheduler, and AMP scaler calls until the last micro-batch. Safe **only**
   for packed fixed-length token batches with a mean loss reduction; unsafe
   for variable-length padding, batch-dependent reductions (e.g. BatchNorm),
   or sum losses.
3. **`optimizer_cpu_offload`** — keeps optimizer state tensors on CPU between
   steps and moves them to the parameter device only during `optimizer.step()`.
   Significant host-device copy cost, preserves exact step math.
4. **Clean stop** — if no rung remains (or if OOM hits in `optimizer.step()`
   with no checkpoint on disk), Ravex stops cleanly and records structured
   diagnostics under `failure` in `status.json`.

OOM during `forward`/`backward` rewinds the sampler to the first batch that no
optimizer step has used yet (with gradient accumulation, the first of the
cycle), restores the RNG from before it, captures live state in memory, and re-enters `train_loop` on the
next rung. OOM during `optimizer.step()` never saves an exit checkpoint and
never resumes from in-memory state: it rolls back to the last checkpoint on
disk.

### Sharded models

With FSDP each rank holds a slice of every parameter and of the optimizer
moments beside it. There are two ways to turn that into a checkpoint, and they
trade against each other.

**`gather`** (default) collects the whole unsharded state on rank 0, which
writes it. The checkpoint is then independent of the topology that produced
it — eight GPUs in, one out — and it does not scale.

**`per_rank`** has every rank write its own shard into its own store,
`<storage.path>/rank_<n>` (and the same suffix on `storage.prefix` for a remote
store). Nothing is gathered, so nothing is bounded by one rank's memory, and
each rank keeps its own background writer, delta chain and retention.

Measured on 8× RTX 5060 Ti, FSDP2, a 1.48B model with Adam — 16.5 GiB of state
(5.5 model + 11 optimizer):

| collecting the state | wall time | held | peak host RSS | still on device |
|---|---|---|---|---|
| `gather` | 15.6 s | 16.5 GiB on rank 0 | 18.1 GiB on rank 0 | 0/44 |
| `per_rank` | 1.5 s | 2.1 GiB per rank | 6.1 GiB, every rank alike | 0/44 |
| `per_rank`, shards left on device | 4 ms | 2.1 GiB per rank | 6.1 GiB | 44/44 |

Three things in that table are worth naming. The gather is **10× slower** than
taking the same state per rank, and it is slower on the rank that then has to
do the writing. Its 18.1 GiB of resident memory is the whole state on one
process; per-rank, no rank grows at all past the model it already had. And the
last row is not really a copy: `to_local()` is a view, so 4 ms is bookkeeping
and nothing else — the device→host copy has not happened yet, which is the
point. Under `gather` torch does that copy itself, into pageable memory, before
Moonclip is handed anything; left on the device it goes through Moonclip's
pinned staging instead (9.4× on the transfer, measured separately).

With Moonclip (the default) and `sharded_cpu_offload: null` (`auto`),
`per_rank` keeps shards on device so Moonclip's pinned staging performs the
transfer; `torch_save`, or `sharded_cpu_offload: true`, uses PyTorch's
`cpu_offload=True`.

What you give up is the resharding — unless you ask for it back. Per-rank
shards are cut for one topology and compose into nothing on another, so by
default the checkpoint only resumes at the same world size with the same
sharding, and resuming at a different one starts the run clean on *every* rank
(a resume half the ranks complete leaves the others in collectives nobody
joins). `reshard_on_resume` rebuilds the shards instead; see
[Resuming onto a different number of ranks](#resuming-onto-a-different-number-of-ranks).

Two further consequences worth knowing:

- Ranks write independently, so a kill can leave rank 3 holding step 8 and rank
  5 only step 6. On resume the ranks agree on the newest step *all* of them
  have and load that one.
- `per_rank` needs FSDP2. FSDP1 falls back to `gather` with a warning —
  including with `use_orig_params=True`, which is worth stating because it
  sounds like it should be enough: measured on torch 2.12, FSDP1 leaves the
  parameters as plain `Parameter`s and hands back a sharded state dict of
  `ShardedTensor`, which carries no mesh and no placements and so cannot be
  put back shard by shard.

### Resuming onto a different number of ranks

`reshard_on_resume: true` lets a `per_rank` checkpoint be resumed at a world
size it was not written at. Each rank rebuilds its own shard out of the old
ones: the shards are measured rather than recomputed, so the arithmetic never
depends on reproducing how torch chunks a tensor, and no rank ever holds the
whole tensor.

```yaml
sharded_checkpoints: per_rank
reshard_on_resume: true
```

**Off by default, and not out of caution about the arithmetic.** A resume that
reshards silently is a resume that silently succeeds when the launcher started
three ranks where the job wants four — the run continues, the loss looks
plausible, and nothing says the world shrank. So the mismatch is *always*
detected and logged; only acting on it is opt-in.

Two preconditions, both refused loudly rather than worked around:

- **1-D, 2-D, or 3-D `DeviceMesh` with `Shard` and `Replicate` placements** —
  including FSDP2 + tensor parallel `(dp, tp)` and HSDP + tensor parallel
  `(dp_rep, dp_shard, tp)`, repeated `Shard(dim)` axes, and same-world-size
  mesh layout changes (e.g. `(4,)` → `(2, 2)`). `Partial` and unknown
  placements are refused by name.
- **Every old rank's store readable from here**, as itself or as a complete
  peer copy (see [`replicate_every`](#more-than-one-machine)). Every old shard
  is needed, including the ones this rank reads nothing from: where a shard
  starts is the running sum of all the lengths before it, so one missing store
  is an unknown alignment for everybody. Carrying on without it would produce
  tensors with a band of uninitialised rows — every shard valid, the model
  wrong, and nothing downstream able to notice.

Local storage only, so far. On remote storage the mismatch is reported and the
run starts from scratch.

**What a resharded resume does not promise.** It continues the *model*, not the
run, and the two differences are worth knowing before you rely on it:

- **The data order.** The sampler partitions the epoch by world size, so at a
  different world size each rank walks different samples in a different order.
  The position is rescaled to preserve the total amount of data consumed, and
  every sample is still seen once per epoch — but it is not bit-identical
  continuation and it cannot be.
- **Per-rank RNG.** There were N generator states and there are now M ranks;
  there is no correct mapping. The saved states are not restored, and random
  draws continue from whatever seeding your script did. A log line says so.

### Resuming from another framework's checkpoint

`convert_foreign: true` lets a run start from a checkpoint Ravex did not write:
a DeepSpeed ZeRO directory, or a `torch.distributed.checkpoint` one — which is
also what `megatron.core.dist_checkpointing` writes, so a Megatron checkpoint
is one of these.

```yaml
convert_foreign: true
storage:
  type: local
  path: /checkpoints/from-the-other-team
```

Nothing else changes, and the training script does not change at all. At resume
Ravex looks at the storage path, recognises what is in it, rebuilds the whole
unsharded tensors, matches their names against the live model, and hands the
result to the same restore path a gathered Ravex checkpoint takes — including
scattering onto FSDP shards if this run has them.

**Off by default, and this is the stronger of the two opt-ins here.** A foreign
checkpoint sitting where Ravex's own store belongs usually means a path points
somewhere unintended. Converting it quietly would turn that into a run trained
on someone else's weights with nothing in the log to say so. The detection is
unconditional and always reported; only acting on it is a setting.

**A DeepSpeed run resuming a DeepSpeed checkpoint is declined.** The engine
loads its own checkpoints; doing it twice by two routes leaves the optimizer
disagreeing with itself. Ravex says so and stands aside.

What comes across and what does not:

- **Weights and optimizer moments**, matched by parameter name. Verified
  bit-exact against DeepSpeed's own `zero_to_fp32` across ZeRO stages 1, 2 and
  3 at several world sizes, in fp32 and in bf16 (where the fp32 masters in the
  optimizer are what comes across, not the bf16 copy in the module), with the
  parameters split into groups, and with stage 3 cut into sub-groups as a
  large model is.
- **A Megatron checkpoint at any tensor and pipeline parallelism** reads whole:
  every tensor comes back as Megatron's own loader reassembles it, checked at
  TP and PP up to 2 x 2. Under Megatron's names, though, and those are not a
  module's: Megatron saves a block's layers as **one tensor with the layer as
  its first axis** (`decoder.layers.mlp.linear_fc1.weight`, shape
  `[layers, ...]`) and renames a few on the way (the input norm is saved as
  `linear_qkv.layer_norm_weight`). A model that names its layers one by one
  does not match them, and the conversion says which names it could not place.
- **Not the step count's meaning, the data order, or the RNG.** A foreign
  checkpoint carries no Ravex sampler position and no per-rank generator state.
  The model continues; the run does not.
- **Not hyperparameters the receiving optimizer lacks.** DeepSpeed's Adam
  records `bias_correction` and torch's does not; it is dropped and named in
  the log rather than translated into something with no correct value.
- **Not an optimizer state keyed by position** onto a sharded model. A plain
  `optimizer.state_dict()` inside a distributed checkpoint numbers its entries
  by the writing run's parameter order; a sharded restore matches by name. The
  weights convert, the moments do not, and the log says which.

Two things worth knowing before pointing `storage.path` at a checkpoint you
did not write:

- **Ravex will write its own checkpoints there too.** After converting, the
  next save lands in the same directory in Ravex's layout, so the directory
  then holds two formats. Point `storage.path` at a copy, or at a fresh
  directory once the conversion has happened.
- **One model.** Converting needs one model to convert into; a run with
  several sharded groups is refused rather than guessed at.

#### The other direction: exporting to a distributed checkpoint

A Ravex store is a format only Ravex reads. To hand a checkpoint to something
that reads `torch.distributed.checkpoint` — a plain FSDP job,
`megatron.core.dist_checkpointing`, or `dcp.load` in a script of your own:

```bash
ravex export --storage ./checkpoints --out ./exported-dcp
```

`--backend torch_save` for a store written by that backend (the default is
`moonclip`), `--step N` for a checkpoint other than the latest, and `--model
KEY` when the checkpoint holds more than one model — the error lists the keys.
The directory gets `model` and `optim` at its top level, the two keys a DCP
reader looks for first, plus `ravex` with the step it came from.

How exact each half is depends on what the checkpoint holds, and the command
prints which case it was:

- **A sharded model in `gather` layout** exports exactly, weights and moments
  both keyed by parameter name — the form an FSDP or Megatron loader expects.
- **A plain model** exports its weights exactly and its optimizer **keyed by
  position**, which is how `optimizer.state_dict()` recorded it. It restores
  onto an optimizer that lists the same parameters in the same order; it cannot
  be matched by name, and Ravex does not invent names for it.
- **A `per_rank` checkpoint is refused.** Each rank's store is one shard,
  meaningful only at the topology that wrote it. Resume it at that size — or
  reshard it with `reshard_on_resume` — and export the gathered checkpoint.

What leaves is the model and its optimizer. The sampler position, the RNG and
the schedulers stay behind: a DCP reader has nowhere to put them.

#### Exporting to DeepSpeed

To resume a Ravex run under DeepSpeed - "start in FSDP, resume in DeepSpeed":

```bash
ravex export --storage ./checkpoints --out ./exported-ds --to deepspeed
```

What comes out is a DeepSpeed **universal checkpoint**: one file per parameter
and per optimizer buffer, whole, which DeepSpeed partitions itself when it
loads. So it resumes at ZeRO stage 1, 2 or 3 and at any data-parallel size,
none of which the export has to know. Resume it with

```json
"checkpoint": {"load_universal": true}
```

in the DeepSpeed config and `engine.load_checkpoint("./exported-ds")`. Use
DeepSpeed's own Adam (its default), not `torch_adam`: the universal loader puts
the step back as an int, as DeepSpeed's own converter writes it, and torch's
Adam wants a tensor there.

The moments need parameter names, and the export has them in two cases: a
sharded model in `gather` layout, and an optimizer built from
`model.named_parameters()`, for which torch records the names. An optimizer
built from `model.parameters()` holds its moments by position only; the export
then writes the weights and leaves the moments out, and says so - DeepSpeed
resumes those weights with a fresh optimizer.

The loss scaler, the overflow flag and the gradient clipping are not written:
they are the resuming run's to set, in its DeepSpeed config.

`integration/frameworks/check_deepspeed_export.py` checks all of this against
DeepSpeed itself, and is the check to rerun after a DeepSpeed upgrade: the
export resumed at stages 1 to 3 and one to three ranks, the weights and moments
read back equal by name, and the next step equal to the one from DeepSpeed's own
`ds_to_universal` - verified with DeepSpeed 0.19.7.

### Elastic training: a cluster that changes size while it runs

A job whose nodes come and go needs no Ravex API of its own. `torchrun` already
has one — its elastic agent negotiates membership between the nodes and
restarts the workers at the new world size — and what Ravex has to do on the
other side of that restart is exactly what it does after any restart: resume.
The resharding above is what makes the resumed world size allowed to differ.

Five things have to be true together, and four of them are the launcher's:

```sh
torchrun --nnodes=1:8 --nproc-per-node=8 \
         --rdzv-backend=c10d --rdzv-endpoint="$HEAD:29500" --rdzv-id=myjob \
         --max-restarts=3 \
         train.py
```

```yaml
sharded_checkpoints: per_rank
reshard_on_resume: true      # the world changing is the point here
storage:
  type: s3                   # or any path every node can see
  bucket: my-checkpoints
```

And in your script, a collective timeout you chose:

```python
dist.init_process_group("nccl", timeout=timedelta(minutes=2))
```

**That last line is not a detail.** The default is **1800 seconds**. When a node
disappears, the survivors do not fail — they block in the collective they were
in, and `torchrun`'s agent restarts a worker group on *failure*, so until that
timeout expires there is nothing for it to react to. A cluster that lost a node
looks perfectly healthy for half an hour. With a timeout in the low minutes the
survivors fail fast, the agent re-rendezvouses, and the run continues.

**The storage has to be shared or remote.** With a local path per machine, each
survivor can see only the shard it wrote itself, and the resharding refuses —
correctly, since rebuilding from the shards that happen to be present is the
uninitialised-rows failure above. Measured on two rented machines on
2026-08-31: moving shards between machines runs at the speed of the link
between them, while the same bytes to object storage went up 5x and came back
down 13x faster. Shared storage is not the fallback here, it is the answer.

Verified end to end in `integration/elastic/probe.sh`, which runs several
`torchrun` agents in one container, kills one, and checks what the survivors
do. On a 3-node job losing a node, the agents re-rendezvoused in about 40
seconds and the run resumed from the last checkpoint at world size 2.

What you give up is what any resharded resume gives up — the data order and the
per-rank RNG, both described above. What you do not give up is the model, the
optimizer moments, or the step count.

### Saves between checkpoints

With Moonclip and `delta` on - the default - a save goes through three
places, each on its own thread:

1. **Memory.** The state is copied, and the training loop goes on. That copy is
   the whole of what a save costs the loop.
2. **Disk.** Moonclip's writer takes the delta against the last full,
   compresses it and writes it to the local store, in the background. One save
   is in flight at a time; the next waits for it, and measured on a 1.5B model
   that wait was 4-12% of the save, the rest being the copy.
3. **The bucket.** At every checkpoint Moonclip's sync sends what the bucket
   does not hold yet, the manifest last.

**How often is Moonclip's to choose** (GPU-517). Ravex offers it every step,
and it takes every checkpoint - each `checkpoint_every` steps - and between two
as many steps as what a save costs leaves room for. At each checkpoint the
window that just closed says how much of its wall clock went into saving - the
copy and the writer, or the upload if that was longer - and the gap between two
saves moves so that this is half the window: down when saving was cheap, to a
save at every step, up when it was not, to one per checkpoint. After the first
measurement it moves at most twice as far in one window. A run starts at one
save per checkpoint and nothing before the first, so a state whose saves
are heavy writes nothing it would not have written with `delta: false`.

**No more than `keep_last` fulls a window.** However cheap saving is, a window
holds at most `keep_last` fulls' worth of bytes, judged from the size of the
last window's saves. Without it, a state saved in fulls came down to a full at
every step on a fast disk and link, a window of them on the node and in the
bucket - on deepseek-1b, about 190 GB. A state whose deltas are light is not
held back by it.

**Deltas while they pay.** The first delta written is weighed against its
full. Under half of it, deltas go on, and the next save is a full whose bytes
stay in memory as the base of those after it (see `keep_base_in_memory`); until
then no base is held. Half or more - Adam's moments change everywhere at every
step, and on deepseek-1b with AdamW a delta weighs about a full - and the store
goes on with fulls, which cost the same and need no base.

A full is written at least every `full_every` steps - by default once a window,
every `checkpoint_every` - and every delta is taken against the last one:
loading any step reads two snapshots, never a chain.

Once a window is what keeps a broken full from costing the run (GPU-241).
Every delta in the window is read through its full, and the window keeps only
the fulls its deltas need, so a `full_every` far above `checkpoint_every`
leaves a single full in the store: if it will not read, no step will, and the
run starts over. With a full once a window the previous one stays until the
next is written, and a resume that finds the newest unreadable goes back at
most two windows. Measured with `bench/base_cadence.py` (12.6M parameters,
Adam, fp32, CPU): fulls more often make the deltas smaller, so the bytes per
step go *down* (108-115 MiB against 123 with one full), and the host time per
step goes up by 5-8%.

The store keeps a **window** of the last `checkpoint_every` steps, by age, with
the full they stand on; the bucket mirrors it. A step that slid out of the
window is gone: to keep points further back, set `keep_every`, or `delta: false`,
which writes a full every `checkpoint_every` and keeps `keep_last` of them. A machine lost
between two syncs costs up to `checkpoint_every` steps, and at most that.

### The write path

Two options change what a checkpoint costs, and both default to the fast side.
The numbers below are from a 1B-parameter model with Adam on 8x RTX 5060 Ti —
they will not transfer exactly, but the shape of the trade will.

**`keep_base_in_memory`** holds the last full snapshot's bytes so Moonclip can
compute the next delta against them. That is one extra copy of the saved state
resident for the life of the run: about +11 GiB at that size. Turning it off
does **not** make collection cheaper — `collect` measures identical — it moves
the cost to `store`, which goes from 1.0 s to 20-23 s because the base is read
back from storage for every delta. It is an option for a run with memory as the
binding constraint, paid for in I/O. It is not an optimisation.

**`async_save`** off makes the training loop wait for the checkpoint to be
durable, which took the average total stall from ~10 s to ~27 s per checkpoint
on that same configuration. It exists to make timings attributable while
diagnosing something, not to make a run safer. The background write is already
durable before the next one starts.

### Precision per component

`save_dtype` decides what precision each part of a checkpoint is stored at. It
is off by default, and it is the single largest saving available on a run that
checkpoints often.

```yaml
save_dtype:
  optimizer: bf16
```

Keys are component names — `model`, `optimizer`, `scheduler`, `scaler`,
`dataloader` — or raw Moonclip globs over the tensor name for anything they do
not cover. Values are `none`, `bf16`, `fp16`, `fp32`, `fp64`, `fp8`
(= `fp8_e4m3`) or `fp8_e5m2`. A bare value applies to everything:

```yaml
save_dtype: bf16
```

**The first matching rule wins**, in the order written, which is how an
exception is expressed:

```yaml
save_dtype:
  model: none      # the weights, untouched
  "*": bf16        # everything else
```

Written the other way round the catch-all comes first and the exception never
applies. One rule overrides the written order: a glob that names tensors —
anything but a component or the bare `*` — goes ahead of every component and
`*`, wherever it appears. `{model: bf16, "*expert*": fp8}` used to cast the
experts to bf16, because `model` matched them first; it now casts them to fp8.

From the environment, `RAVEX_SAVE_DTYPE=bf16` for the bare form and
`RAVEX_SAVE_DTYPE=model:none,optimizer:bf16` for rules, ordered left to right.

#### On the module: `@ravex.save_dtype`

A glob is a string about an attribute name. Rename `experts` to `moe_experts`
and `"*expert*": fp8` still matches — rename it to `ffn` and the experts go
back to whatever the rest of the model is stored at, with nothing to say so.
The precision can be declared on the module instead, where a rename cannot
detach it:

```python
@ravex.save_dtype("fp8")
class Expert(nn.Module):
    ...

# or on one instance, for a model that is not yours to edit
ravex.save_dtype(model.experts, "fp8")
ravex.save_dtype(model, "bf16")        # the rest
```

It covers the module's parameters and buffers — the weights, sharded or not —
and not its optimizer state, which stays with the `optimizer` component. It
needs no active `train_loop`: a decorator runs at import, and a bad dtype
raises there. `none` is a valid value, and keeps a module inside an annotated
one at the precision it arrives in.

When more than one thing speaks for a tensor:

| | wins over |
| -- | -- |
| a deeper annotation | the annotations around it |
| an annotation on an instance | the one on its class |
| a `save_dtype` glob that names tensors | any annotation |
| any annotation | a component name, `*`, or a bare `save_dtype: bf16` |

The last two lines are the reason for the split. The author of a model knows
which pieces tolerate fp8; a component name or a bare value in the file is a
default for the run, and should not undo that in silence. A glob that names
tensors is someone being specific, and wins. So everything at full precision,
annotations included, for a debug:

```
RAVEX_SAVE_DTYPE='ravex/*:fp32'
```

— not `'*:fp32'`: the bare `*` is the catch-all default, and has to stay one
for `{model: none, "*": bf16}` to keep meaning "everything but the weights".

Annotations are read when the checkpoint backend is built, on the first
checkpoint or resume, from the models registered by then. **A declaration that
has no effect is logged**, once: a class no checkpointed model contains, an
instance that is not part of one, a module whose every tensor sits under a
deeper annotation, and one a configured glob overrides entirely.

#### Why it is worth setting

Measured on a 1.5B model under FSDP2, 8x RTX 5060 Ti, per rank per checkpoint:

| component | share of the state | what the delta saves |
|---|---|---|
| model weights | ~1/3 | **-70%** |
| `exp_avg` | ~1/3 | -1.1% |
| `exp_avg_sq` | ~1/3 | -4.0% |

The optimizer moments are two thirds of the state and **85% of the bytes
actually written**, because they are the part deltas cannot compress: with
β₁ = 0.9 a tenth of each value is replaced by fresh gradient every step, which
moves nearly every mantissa bit, so the XOR between two steps is noise.

They are also the part that tolerates the least precision. `exp_avg_sq` reaches
Adam through `sqrt(v)`, which halves the relative error — the same reason
8-bit optimizers are ordinary practice rather than an experiment. The weights
are the model and are left alone.

So `{optimizer: bf16}` halves 85% of the volume and changes nothing about the
model. It is the best ratio of saving to risk in the whole write path.

#### What it does not do

Integer, boolean and complex tensors are stored unchanged whatever this says —
step counters, causal masks and indices travel through, they are never cast.
Casting weights to an integer type would be quantization, which needs a scale
and a zero-point a checkpoint entry has nowhere to keep, so those names are
refused rather than accepted into something that produces wrong numbers
quietly.

`fp64` is a valid target but only ever widens: it recovers no precision the
source did not have and writes twice the bytes. It is there for reference runs
that want one width throughout.

The float8 targets quantize against a per-tensor scale. They are a quarter the
size of fp32 and keep four significant bits — a few percent of relative error
on every element, twenty times what bf16 costs. Reasonable for an archived copy,
poor for a checkpoint a run will resume from, and optimizer moments in
particular do not survive it.

#### Why components rather than patterns

An optimizer is written in two places. Unsharded, its state goes under
`ravex/optimizers/…`; under FSDP, the same optimizer goes under
`ravex/sharded/<key>/optimizer/…`, because sharded state has its own
collection path. A pattern written by hand as `ravex/optimizers/*` is correct
on a single GPU and silently casts **nothing** on the sharded run the setting
was chosen for. Naming the component covers both.

Raw patterns still work for anything the component names do not reach, and they
are passed through untouched, ahead of the components. For the parts of a model,
an annotation on the module is the sturdier way to say it — see above.

#### Turning it on mid-run

It changes the numbers a resumed run gets back, so it stays off across an
upgrade and is never enabled for you. Turning it on part-way through a run is
safe — a checkpoint records the original dtype of every tensor it cast and
restores it on load — but the steps written before and after are stored at
different precision, and only the later ones are smaller.

An unusable value never stops a run: it is dropped, the run continues storing
that component unchanged, and the reason is logged once at startup along with
every other configuration problem.

### Reading the handoff log

At `INFO` each checkpoint logs its phases:

```
Checkpoint at step 200 handed off in 13.6s (drain 11.1s, collect 1.4s, store 1.0s)
```

**`drain` is not a cost of checkpointing.** It is the wait for the accelerator
queue to empty, and CUDA is asynchronous: at a wide `checkpoint_every` the
training steps since the last checkpoint have been queueing work that comes due
right there, because that is the first point anything asks for it. At
`checkpoint_every=20` it was 11.1 s of a 13.6 s handoff — the largest entry, and
none of it caused by the checkpoint. Reading it as checkpoint overhead leads to
the wrong conclusion; that mistake is what
[GPU-54](https://linear.app/gpuzero/issue/GPU-54) cost.

When the handoff, `drain` left out, takes a fifth of the wall time between two
checkpoints, Ravex says so once, as a warning with both times
(`45 ms of handoff per 120 ms step`). Not before step 50, where the first full
and the writer starting up still dominate, and not for a handoff under 10 ms,
which is a large share of nothing on a model that steps in a millisecond.

On a sharded checkpoint with more than one rank, a `skew` phase can appear
before it:

```
Checkpoint at step 200 handed off in 141.2s (skew 138.6s, drain 0.1s, collect 1.4s, store 1.0s)
```

**`skew` *is* a cost, and it is usually the checkpoint's own.** A barrier runs
immediately before the accelerator drain, so what it absorbs — a rank that
reaches the checkpoint before its peers, and waits there — is measured apart
from the device queue. Splitting them mattered because they look identical
from outside: two machines running the same job, one flat at ~35 s of `drain`
and the other oscillating between ~104 s and ~139 s, with the *other* phases of
the same checkpoints identical on both. Compute does not explain a three- to
four-fold difference between otherwise identical ranks; a peer that is late
because it is itself checkpointing does. Measured on two machines, the same
five checkpoints: `skew 34.6s / drain 0.000s` on one rank and `skew 103.8s /
drain 0.000s` on the other — all of what a single `drain` number would have
hidden. See [GPU-98](https://linear.app/gpuzero/issue/GPU-98).

The phases that *are* the handoff are `skew` (waiting for a peer at the
barrier), `collect` (building the state dict, a collective on a sharded
model), `store` (the shadow copy the backend takes so the loop can carry on
mutating weights), and `backpressure` (waiting for the *previous* checkpoint's
writer, which allows one write in flight).

`store` and `backpressure` are reported apart because they answer to different
things: `store` is memory bandwidth and grows with the model, `backpressure`
grows with the cadence and with the speed of the storage. A large
`backpressure` means checkpoint less often or write somewhere faster; a large
`store` means the state is big, and no cadence will change it.

### Storage

| Key | Env var | Default |
|---|---|---|
| `storage.type` | `RAVEX_STORAGE_TYPE` | `local` |
| `storage.path` | `RAVEX_STORAGE_PATH` | `./checkpoints` |
| `storage.bucket` | `RAVEX_STORAGE_BUCKET` | `null` |
| `storage.prefix` | `RAVEX_STORAGE_PREFIX` | `""` |
| `storage.endpoint` | `RAVEX_STORAGE_ENDPOINT` | `null` |
| `storage.region` | `RAVEX_STORAGE_REGION` | `us-east-1` |
| `storage.path_style` | `RAVEX_STORAGE_PATH_STYLE` | `false` |

`type: s3` and `type: r2` are the same S3 protocol; R2 just needs an
`endpoint`. With a remote store, `storage.path` stays in use as the local
staging directory — checkpoints land on local disk first and sync from there,
so a step is never blocked on the network.

A remote type without a bucket falls back to local storage with a warning
rather than failing the run.

### Credentials

Never in `ravex.yaml` — that file lives in the user's repository — and not
read by Ravex at all: Moonclip, which writes to the bucket, reads them from
the environment, in order:

1. `MOONCLIP_S3_ACCESS_KEY` / `MOONCLIP_S3_SECRET_KEY`
   (and `MOONCLIP_S3_SESSION_TOKEN` for temporary credentials)
2. `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` (and `AWS_SESSION_TOKEN`)

Each pair is taken whole from one of the two. See Moonclip's README.

### Audit trail

*Which checkpoint produced the model deployed six months ago, and under what
configuration?* With `audit_log: true` the store keeps the answer in
`audit.jsonl`, one JSON object per line, appended once per checkpoint:

```json
{"step": 3000, "written_at": "2026-09-14T15:57:09+00:00",
 "fingerprint": "9c1e…", "fingerprint_kind": "sha256:file",
 "config_sha256": "41ab…", "metadata": {"step": "3000", "run_id": "…"},
 "previous_sha256": "d07f…", "entry_sha256": "5e22…"}
```

```bash
ravex audit verify --storage ./checkpoints   # is the chain intact
ravex audit list   --storage ./checkpoints   # one line per checkpoint
ravex audit find 9c1e --storage ./checkpoints # which step has this fingerprint
```

**The fingerprint is not equally strong on both backends, and the entry says
which one it is.**

- `torch_save` — `sha256:file`, the SHA-256 of the `.pt` file. A commitment to
  every byte. Hashed on the writer thread, before older files are pruned.
- `moonclip` — `sha256:tensor-xxh3`, a SHA-256 over the hash Moonclip
  already keeps for every tensor, with its name, dtype and shape, asked of
  Moonclip's `describe()`. Needs Moonclip 0.1.1 or later, which reports those
  hashes; with an older one the fingerprint is `null` and the log says why.
  Nothing is re-read — and it is exactly as
  strong as those per-tensor hashes, which are **xxHash3-128**: certain
  against corruption or an accidental swap, *not* proof against a tensor
  crafted to collide. It is the same for a tensor stored as a delta as for one
  stored whole with the same values.

**The chain catches edits, not a forgery from scratch.** Each entry carries the
SHA-256 of the one before, so an edited, deleted or reordered line is reported
where it breaks. A file rewritten from the first line with a consistent chain
verifies too — which is why `verify` prints the last `entry_sha256`: keep that
value somewhere the machine that trains cannot write to (a ticket, a release
note, a signed commit), and a rewrite no longer matches it. Signing is left to
you on purpose; a key on the training machine protects nothing from whoever
controls that machine.

What else to know:

- **An entry is written once its checkpoint is durable**, not when it is handed
  off: after the next save returns, or at shutdown. The hashing runs on a
  thread of its own, and a failure there is logged and never costs the
  checkpoint.
- **With Moonclip, keep `keep_last` above 1.** Retention can merge a snapshot
  out of the manifest before its entry is written, and the entry then records
  `"fingerprint": null` rather than a guess.
- **Under `per_rank` each rank's store has its own log**, in `rank_<n>/`.
- **Not recorded: the loss or the data.** Ravex never sees the loss, and only
  the training script knows what its dataset is. Put a dataset hash in `run_id`
  if you have one — `run_id` is in every entry's metadata.

### The run as a document

Two files in the store, and the split is the point.

`run.json` is **what this run is**: `run_id`, `name`, `created_at`, the
configuration it started with (credentials removed), and `parent` for a run
that was forked from another. Written once, when the store is born, and never
rewritten — a resume is the same run coming back, and an id that changed under
a resume would break every reference to it. A `run_id` in the configuration
names a *new* store; an existing one keeps the id it was born with and says so
in the log.

`status.json` is **where it has got to**: `running`, `finished` or `failed`,
the last step, and when that was written. With `max_steps` it also has
`final_step`, the step the run stops at, and once a step has been timed
`remaining_seconds`, the steps left at the pace of the steps so far, saves left
out (GPU-549). A run that ends with its data has neither: Ravex does not guess
an end it does not know. Overwritten at every checkpoint and at exit.

**A name is not an id.** The name is what somebody reads and may repeat between
experiments — three runs called `baseline` is normal. The id is what gets
quoted in a command or in a fork's lineage, and never repeats.

```python
import ravex.runs

run = ravex.runs.describe("./checkpoints")
run["run_id"], run["name"], run["parent"]
run["status"]["state"], run["status"]["step"]

ravex.runs.discover("./runs")          # every run in a directory of stores
ravex.runs.looks_alive(run)            # still writing?
```

`looks_alive` is `running` **and** refreshed recently: a process that is killed
outright never gets to write that it stopped, so a stale timestamp counts as
stopped whatever the state says. Only rank 0 writes these files, and like
`ravex.metrics` this module imports nothing compiled.

### Metrics

```python
ravex.log({"train/loss": loss, "train/acc": acc})   # at Ravex's step
ravex.log({"eval/loss": v}, step=1200)               # at a step you choose

@ravex.log                                           # logs what it returns
def evaluate():
    return {"eval/loss": ..., "eval/acc": ...}
```

A number or a one-element tensor is a **scalar**. A tensor, array or sequence
with more than one element is a **histogram**: 64 equal bins between its finite
minimum and maximum, with NaN and infinity counted apart so one of them cannot
flatten the rest into a single bar.

**What it costs.** Nothing that waits for the GPU. A CUDA tensor is not read
back on the training thread, which would synchronise the stream on every call:
the reduction is queued on the device and a writer thread brings the result
home. On CPU, measured: 7 µs to log a float, 63 µs a one-element tensor, 4 ms a
histogram of a million elements.

**Who writes.** Rank 0. The other ranks' calls do nothing, so a script needs no
`if rank == 0` around them. System metrics are per machine, taken by the first
process on each.

**Automatic metrics**, with nothing in the script: `train/lr` (or
`train/lr/group<N>` with several param groups), `train/step_seconds` and
`train/grad_norm` every `metrics_every` steps, `train/checkpoint_seconds` at
every checkpoint, and every `system_metrics_every` seconds `sys/gpu<N>/…`,
`sys/cpu_percent`, `sys/ram_percent` and `sys/process_rss_mb`. GPU utilisation
needs `nvidia-ml-py`; without it only this process's GPU memory is reported.
CPU and RAM need `psutil`.

**Pre-training metrics** (GPU-436), with nothing in the script either:

- `perf/tokens_per_s_per_gpu`, every `metrics_every` steps: the tokens the
  trained model was called with, over this process's time. Counted at the
  model's forward from the shape of its token ids - `input_ids` by name, else
  the first integer tensor - in every forward in training, micro-batches
  included, and not in a forward under `no_grad`, which is an evaluation. A
  model fed no integer tensor (an image model, embeddings computed outside it)
  gets no throughput.
- `perf/mfu`, beside it: the model's FLOPs per token times the tokens per
  second, over the GPU's peak. The FLOPs are `6 x` the parameters that
  multiply (all the trainable ones but an embedding's lookup table), plus
  `12 x layers x width x sequence` for the attention when the model has a
  Hugging Face style `config` (`num_hidden_layers`, `hidden_size`). The peak
  is the datasheet's dense figure for the GPU, per dtype, and each parameter
  is charged at the dtype it is multiplied in: autocast's when the forward runs
  under it, else its own, so a model whose components compute at different
  precisions gets the peak of that mix. That is the compute dtype, not the one
  a component is saved at (`ravex.save_dtype`). Without the GPU in Ravex's
  table (H100, H200, A100, A10, A40, L4, L40S, RTX A6000, RTX 3090 and 4090,
  MI300X), off CUDA, or on a sharded model, there is no MFU: a guessed number
  is worse than none.
- `perf/tflops_per_gpu`, where there is an MFU: the same FLOPs per second
  before the division by the peak (GPU-522).
- `perf/samples_per_s_per_gpu`: the sequences of those forwards, the token
  ids' first dimension, over the same time.
- `train/ppl` and `val/ppl`: `exp` of what the script logs as `train/loss` and
  `val/loss`, at the same steps. Ravex does not see the loss on its own, so
  these come only with the script's `ravex.log`; log the loss under those
  two names. In a multi-node run the model's series has the perplexity of the
  mean loss.

**Compute metrics** (GPU-522), every `metrics_every` steps as well:

- `perf/data_wait_s`, `perf/checkpoint_s` and `perf/comm_s`: per step, on
  the scale of `train/step_seconds`, the time the loop spent waiting for its
  batch from a `DataLoader`, blocked on a save, and waiting for an outer round
  of a multi-node run. The gradients' all-reduce of DDP or FSDP overlaps the
  backward and is inside the step, not in `perf/comm_s`.
- `perf/goodput`: the share of the run's wall-clock spent on steps that end up
  in the model. Outside it: the start and resume of every execution, the three
  waits above and, after a crash, the time between the checkpoint it resumes
  from and the crash, whose steps are trained again. The sums ride in each
  checkpoint's metadata, so they follow the model across executions; the lost
  tail is read from `goodput.json`, which every interval writes beside the
  store, and a resume on a new machine, without that file, does not count it.
- `perf/goodput_tokens_per_s`: the tokens in the model over that wall-clock,
  per GPU; `perf/tokens_total_per_gpu`, the tokens themselves.
- `perf/usd_per_m_tokens`, with `price_per_hour` set: the machine's cost over
  the run's wall-clock, over the tokens of all its GPUs (`LOCAL_WORLD_SIZE`),
  per million.

**Data contamination** (GPU-437), with `contamination_index` set: whether the
training data holds benchmark test items, by 13-gram overlap on the model's
token ids. The index is built once, on a machine with the internet, for the
model's tokenizer:

```sh
pip install datasets transformers
ravex contamination build --tokenizer gpt2 --out s3://my-bucket/indexes/gpt2.pt
```

It holds the test split of MMLU, GSM8K and ARC-Challenge and HellaSwag's
validation (`--benchmarks` picks fewer), as the sorted 64-bit hashes of every
13-token window of every item: exact, with no false positive. Every
`contamination_every` steps the first `contamination_rows` rows of one
training forward's ids are compared with it, on their device, and every
`metrics_every` steps:

- `data/ngram13_overlap`: the share of the sampled 13-grams found in a
  benchmark, over the interval;
- `data/benchmark_overlap`: the share of benchmark items with a 13-gram seen so
  far in this execution, and `data/benchmark_overlap/<benchmark>` for each.

A sample, rank 0's batches only, and an index of another tokenizer finds
nothing: its tokenizer is named in the run's log when the index is read.

Every `histograms_every` steps come the histograms **per layer**, named after
the tracked model's parameters: `train/weights/<name>` and `train/grads/<name>`
of the embedding, of attention and MLP in the first, middle and last block, and
of what follows the blocks - the final norm and the output head
(`train/weights/blocks.0.attn.q_proj.weight`). The blocks are found by
structure, as the model's longest `ModuleList` of one class; a model without
one gets its four largest parameters instead. Beside them,
`train/updates/<name>` is how far that step moved each of those parameters
relative to its size, `||after - before|| / ||before||` over a sample of its
elements: around `1e-3` is the usual healthy order, far above is a learning
rate too high for that layer, far below a layer that stopped learning. And
`train/activations/<blocks>.<i>` is the output of the first, middle and last
block in that step's forward; not on a compiled model, where a hook that only
sometimes works would make the graph recompile. However deep the model, the
same few parameters are charted, and each tensor is sampled down to a fixed
size: the cost of a histogram step does not grow with the model.

The gradient norm and the
histograms are taken right after `optimizer.step()`, from the gradients the
step used - unscaled already under a `GradScaler`. A script that clips with
`torch.nn.utils.clip_grad_norm_` gets the norm that call returned, the one
before the clip, rather than the clipped gradients' `max_norm`; it costs
nothing, torch has already computed it. Like anything logged they are
queued on the device, never read back on the training thread. With
several optimizers they come from the one that drives the step count. A sharded
model (FSDP) gets neither: rank 0 holds one shard, and gathering the rest would
be a collective. The loss is not among them, because Ravex does not see it
without wrapping `backward()`: that one line stays the script's, as
`train/loss`, and `val/loss` for an evaluation. `training_metrics: false` turns
off the norm and everything per layer; the throughput, the MFU and the
perplexity stay with `metrics`.

**In a multi-node run, the model's metrics** (`outer_loop: true`). Every node
computes its own loss, on its own shard, at its own step count, and a run is
one model. So nothing the script logs is written as it is logged: each node
keeps the mean of every name over the round and sends it with its round report,
and at the end of the round **one node** - the lowest-numbered member of the
round, the same answer on every node - writes one point per name: the mean over
the nodes, weighted by the steps behind each. The step of that point is the
model's, every step taken by every node in every round applied, so a run on four
nodes and one on a single node are on the same axis. With it come
`train/outer/round`, `train/outer/nodes`, `train/outer/steps` (the round's total) and
`train/outer/seconds`. The `step=` argument does not apply, and system metrics stay
per machine. Histograms are not averaged: each node keeps its latest one per
name, and the writer logs its own on the model's series.
The model's series is its own segment, under rank `-1`, cut only by segments of
its own kind. For the nodes to be **one run** on the platform they share a
`run_id`, which the platform's agent sets; without one each node keeps its own
record, and the model's series is in the store of the node that wrote it.

**Reading them back.**

```python
import ravex.metrics

history = ravex.metrics.read("./checkpoints")      # the run's storage.path
history["scalars"]["train/loss"]                  # {"step": [...], "time": [...], "value": [...]}
history["histograms"]["weights"]                  # [{"step", "min", "max", "counts", ...}]
history["system"]["<host>"]["sys/gpu0/utilization"]
```

**Across a resume there is one history, not two.** Every execution writes its
own segment, `metrics/<segment>/`, headed by the step it resumed from. A
run killed at step 700 with its last checkpoint at 500 comes back at 500, and
what it logged between 501 and 700 describes a model that no longer exists:
`read` keeps each segment only up to the step the next one resumed from. System
metrics are kept whole, because they describe the machines, and the machines
really did spend those 200 steps.

**In the bucket while the run goes on.** A segment is a directory of chunks,
`000000.jsonl` for its header and then one file every `metrics_chunk_every`
seconds, each written once and never touched again. With `storage.type: s3`
each chunk is handed to Moonclip's `sync_prefix` as it lands and goes up on
Moonclip's own sync thread, over the client that already carries the
checkpoints. Files rather than one growing file because a bucket has no append,
and Moonclip skips a file the bucket already holds by name. This needs Moonclip
0.1.2; with an older one, or a `per_rank` store, the metrics stay local and
Ravex says so.

**Reading without a directory.** `read(path)` does the I/O and
`ravex.metrics.resolve(chunks)` does the rest: give it each object's key below
the store (`"metrics/<segment>/000003.jsonl"`) and its text, and the timeline
comes out the same. That is what a dashboard reading the bucket calls.
`ravex.metrics` imports nothing compiled and not torch, so it loads where
neither can, such as Cloudflare's Python Workers.

### More than one machine

A job spanning several machines with `sharded_checkpoints: per_rank` and local
storage splits one checkpoint across disks that cannot see each other. Ravex
detects this at activation — by probing the storage, not by reading the path —
and says so in the log.

`replicate_every` is the answer when there is no bucket and no shared
filesystem: every this many checkpoints, each rank sends a copy of its store to
a peer on another machine.

```yaml
sharded_checkpoints: per_rank
replicate_every: 10
```

The interval is what keeps the copy from becoming backpressure on the training
loop — average bandwidth is one store per rank divided by it — and what it buys
is bounded in the same breath: losing a machine costs at most that many
checkpoints of progress.

Left at its default it costs nothing on a job that does not need it. With a
bucket or a shared filesystem the copies stay off, because there the checkpoint
is already reachable from anywhere and the bandwidth would buy nothing. An
uneven spread of ranks over machines also turns them off, and says so, since no
peer can then be shown to be on a different machine.

`storage.type: s3` covers the same ground more cheaply when you have a bucket:
checkpoints leave the machines on their own, and a rank that comes up with an
empty disk pulls its store back. See
[More than one machine](how-it-works.md#more-than-one-machine) for what each
one actually guarantees.

### SIGTERM on one machine

With `handle_sigterm` on (the default), a SIGTERM stops the training at the
top of the next iteration: the dataloader's next batch, `ravex.batch_boundary()`,
or the first forward after the step. The final checkpoint of that step is
written on the way out, the run is recorded as `interrupted`, and the process
then exits as SIGTERM asks, with status 143 — which is what `scancel`,
`docker stop`, `timeout` and a cloud's preemption read as "stopped as asked".
Running the same command again resumes at that step.

This is what happens for one process, for a replicated (DDP) job, where every
process acts on its own signal and only rank 0 writes, and for a sharded model
on one machine, which stops and flushes but skips the final checkpoint because
gathering a sharded model at shutdown can hang (its last periodic checkpoint
stands). A sharded model across several machines takes the coordinated path in
the next section instead.

The stop is raised inside the training function as `ravex._runtime.Preempted`,
a `BaseException` like `KeyboardInterrupt`, so an `except Exception` around a
step does not swallow it. Until 0.10.1 the signal was caught and then ignored
on all of these runs (GPU-294).

### Emergency checkpoint on preemption (sharded models)

**Read the numbers before relying on this.** A preempted spot instance gets
SIGTERM roughly 10s before it is killed. The local handoff alone — copying
state off the GPU and handing it to the backend, no network involved — has
been measured at 10.6s on 8× RTX 5060 Ti (see the CHANGELOG). That is already
the whole budget, before this mechanism's own cost. **This is a best-effort
attempt that will often not complete, not a guarantee that spot training under
FSDP is reliable.** For a plain-replicated (DDP) job the existing SIGTERM
handling already writes a complete checkpoint reliably, with nothing in this
section relevant — this only concerns `sharded_checkpoints: per_rank` split
across more than one machine.

The reason it needs anything beyond `handle_sigterm` at all: extracting even
one rank's own shard goes through PyTorch's own checkpoint machinery
(`torch.distributed.checkpoint.state_dict.get_state_dict`), which is
collective even when nothing is being gathered across ranks. A lone rank
cannot produce a writable shard by itself. So on SIGTERM, the affected rank
raises a flag; every rank checks for that flag at the same cadence
(`emergency_check_every` steps); if any rank has it set, every rank enters the
same save together. If the flag never reaches every rank in time, or the
detection channel itself fails, nothing happens beyond what already happens
today — the last periodic checkpoint stands, same as if this were switched
off.

#### When the save cannot fit the notice

```yaml
preemption_notice: 30   # seconds from SIGTERM to SIGKILL on this provider
```

Before the preempted rank announces the save, it logs what the last periodic
checkpoint cost it, skew included. With `preemption_notice` set and that cost
above it, **the save is not attempted**: the rank flushes the last periodic
checkpoint, which is what a save killed half-way would have cost it, and exits
without joining the announcement or the detection collective. The other ranks
time out of the emergency round in `emergency_timeout` seconds, on the
short-timeout group, and keep the periodic checkpoint. Unset, the estimate is
still logged and the save is always attempted.

It is unset by default because it belongs to the provider, not the run: AWS
gives two minutes, GCP and Azure thirty seconds, a rented spot box ten or none.
From the environment, `RAVEX_PREEMPTION_NOTICE=30`.

The estimate is a floor: on an async store the checkpoint is durable some time
after the handoff that was timed. A rank that has not checkpointed yet has no
estimate, and attempts.

**Synchronous FSDP across continents is out of scope for this path.** Measured
on 2026-09-15 between RunPod EU and US-NC (RTT 131 ms, ~10 MB/s): the protocol
held — both ranks read the announcement and saved at the same step — and the
save took 95 s against ten of notice, because a periodic checkpoint there
already spent ~127 s of ~130 in skew. That is not a transport problem this
section can fix. Training across continents goes through the outer loop
([Training across the internet](#training-across-the-internet)), where the
sharded save stays inside each machine.

### How wide the channel is

The save this coordinates is collective on the **model's** group:
`get_state_dict` is handed no `process_group`, so what it posts is what FSDP
built. The ranks that have to enter it together are therefore the ranks
holding shards of the same model — not every rank of the job.

So the detection channel is one group **per machine** whenever the sharding
stays on a machine, and one group over the whole job whenever the sharding
itself crosses one. The second is not a fallback: where the shards span
machines the save's collective spans them and the detection has to as well.

The difference shows up on a job whose nodes are not in lockstep. With
`outer_loop: true` each node trains on its own between rounds, and a channel
spanning the nodes puts a collective across them on every step — which makes
them wait for each other exactly as often as the outer loop exists to stop
them doing. Measured in `tests/distributed/test_emergency_checkpoint_nodes.py`: with the channel
confined to a machine, a machine that walks away costs the other one
milliseconds; on one group over the job, the same walk-away costs it the
group's whole timeout, per step.

Which ranks share a machine is settled once, with a gather on the training
group rather than on the store. That is deliberate: `new_group` is collective,
so a rank that reached a different verdict from its peers would not disagree
with them, it would hang them. A store round hands `None` to whoever runs out
of deadline first; a collective cannot.

The detection channel runs on its own process group, separate from the one
carrying gradient synchronization, with its own short timeout
(`emergency_timeout`). That isolation is deliberate: this project's own
two-machine testing has already shown the network between rented boxes to be
flaky enough that shortening the *main* group's timeout would risk killing
otherwise-healthy runs on an ordinary transient blip. A stuck detection round
fails on its own short timeout without ever touching that.

Only the rank that actually received SIGTERM terminates afterward. Every
other rank that entered the save together goes back to ordinary training,
exactly as after any periodic checkpoint — a false alarm costs one
out-of-cadence checkpoint, not a stopped job.

### What a step of a run nobody preempts pays for this

The channel used to ask its question with a collective: an `all_reduce(MAX)`
of one int32 on the isolated group, once per `emergency_check_every` steps.
Perfect agreement, and a collective on every step of a run that will almost
certainly never be preempted at all. Measured on loopback: **376 µs at 4
ranks, 773 at 8** — and 5.8 ms on every rank when one of them is 5 ms late,
because a gather waits for the slowest whatever carries it.

`emergency_transport` (`auto` by default, `store` or `collectives` to pin it)
moves the common case off that collective. The preempted rank writes one key
on the rendezvous store, and the key does not say *whether* — it says **which
step everybody saves at**:

- an ordinary step is now `check` on a key that is not there: **83 µs at 4
  ranks, 162 at 8**, and 92 µs rather than 5.8 ms with a straggler, since
  the absence of a key is answered by the store alone and no rank waits for
  another;
- the collective has not gone away, it has moved to the announced step, where
  it is what proves every rank arrived. A rank that never read the alarm never
  posts it, the others run out of `emergency_timeout`, and nobody saves. That
  matters: without the proof, a rank that missed the alarm would leave the
  others inside a *sharded* collective on the main process group, whose
  timeout is thirty minutes of billed idle GPUs;
- a rank that reads the alarm after the announced step has missed it and does
  not reschedule. Announcing a second round would put the ranks back into
  disagreement, which is the one thing this is for. The fallback is a job with
  the channel off: the last periodic checkpoint stands.

**The announced step is a step number, so it means the same thing on every
rank only where a collective every step keeps the counters together.** That is
DDP and FSDP, which is also the only shape where this channel is on. It is not
true of nodes training independently between outer rounds — see
`outer_loop` below, and GPU-125.

`collectives` is the road back, and it is not deprecated: a job that would
rather pay per step than have its preemption path depend on a key-value store
asks for it by name.

## Training across the internet

Nodes on different continents cannot synchronise gradients. The link between
two rented boxes carries about 7 MB/s, and an all-reduce of a 1B model's
gradients is 3 GB per node — **429 seconds per step**. So instead of
communicating every step, each node trains locally for `outer_inner_steps` and
then the nodes exchange the *difference* between the parameters they started
the round with and the ones they hold now. An outer optimizer takes one step on
the average. The bytes per round are the same as one gradient all-reduce; they
are paid once per H steps.

```yaml
outer_loop: true
outer_inner_steps: 500       # or auto, see below
outer_network_share: null    # with auto: the share of the round spent waiting; 0.25, or 0 overlapped
outer_min_inner_steps: 32    # with auto: the bounds H moves inside
outer_max_inner_steps: 2000
outer_min_rounds: 5          # with auto and max_steps: H leaves the run this many rounds
outer_round_seconds: 0       # or a wall clock, see below
outer_lr: 0.7
outer_momentum: 0.7          # not DiLoCo's 0.9, see below
outer_momentum_warmup: 0     # rounds to ramp the momentum in from 0
outer_combine: mean          # mean | normalized | step_weighted
outer_deadline: 900
outer_save_dtype: null       # bf16 takes a fifth off a round; fp4_block 7.6x
outer_error_feedback: false  # carry the quantization residual to the next round
outer_overlap: false         # train on while the round travels, see below
outer_root: null             # defaults to <storage.path>/rounds
```

**It never turns itself on.** Everything else in Ravex activates by itself
because the worst it does is write a checkpoint. This changes what the run
*trains* — the weights get averaged with other machines'. `outer_loop` is
`false` until somebody writes otherwise.

**A node dying does not stop the round.** Reports are pulled over Ravex's own
sockets, each with its own deadline, and the round closes over whoever
answered. There is no collective to hang in. `outer_deadline` is that deadline:
running out of it is the answer, not a failure. It bounds a transfer that is
merely *slow* as well as one that never starts: a fetch cut halfway leaves the
round closed over fewer nodes and costs a resend on the next one, not the run.

**Each node reads data of its own, and the script does not know** (GPU-417).
The script builds its `DataLoader` as it would on one machine. In a run that
starts on two or more nodes, Ravex cuts the loader's order under it:

- a starting node takes the positions of its place, `outer_member`, out of
  `outer_min_nodes`: node 1 of 2 reads positions 1, 3, 5... of the epoch. A
  shuffled loader without a generator of its own is given one seeded from
  `outer_job`, so every node cuts the same order and the parts are disjoint;
  one the script seeded keeps the script's seed;
- a node that joined later has no place, and reads the whole data in an order
  of its own, from a generator seeded afresh;
- a resumed node carries on in its own part: the position Ravex tracks and
  replays is the part's.

A starting node's place comes from the platform with the list of rendezvous
addresses, one per place (GPU-237); a run whose nodes are numbered by
arrival has none, and every node reads its own order. A `DistributedSampler`
is the script's split among the processes of one node, and is left alone.
Data read without a `DataLoader` is not split: a script that draws its batches
by hand reads the same ones on every node.

**Resuming a run on several nodes** (GPU-212). Each node saves the outer
loop's own state - the outer parameters, the momentum, the round and the
model's steps - so a node that resumes is where it was, not at round 0 with no
momentum. It is saved when it changes, at the start and as each round closes,
in a store of its own inside the checkpoints' one (`outer_loop/`), and not in
every checkpoint: with a delta at every step that was two copies of the model
per step for a state that had not moved. A resume takes the newest one at or
before its step; a fork, its parent's. It goes to the bucket with the
checkpoints, and keeps one per round of the steps they keep. Each node
resumes its own store. Then the nodes agree on the one that
had got furthest, and every node takes its state, the round's start included:
what one node trained after the last round closed, the others never saw. A run
that starts fresh has every node at round 0 and goes on from rank 0, as before.
A resume keeps the checkpoint's outer `lr` and `momentum`; a fork, or
`keep_hyperparameters`, keeps the script's.

**What a round costs, measured.** Every round logs where its seconds went —
network, of which the part spent waiting for a peer to reach the round; the
delta; the publish, of which the part spent waiting for a peer's fetch; and the
outer step. On a link throttled to 7 MB/s with 200 ms of round trip, a 15.8 MB
report takes 2.97 s to move, against the 2.26 s the bytes alone are worth: the
transport gets about **76% of the link**, and the rest is decode and store.
Extrapolated, a 1B model's bf16 delta is roughly **375 s per round** — set
`outer_deadline` above that, and `outer_inner_steps` high enough that it is a
small share of the round. `bench/round_link_cost.py` runs that measurement on
any machine, with no privileges and no second box.

**`outer_overlap` takes the network out of the round** (GPU-230). Blocking, a
round stops the node from its publish to its outer step: the GPU waits for
every byte. With `outer_overlap: true` the node takes its delta and a copy of
its parameters at the boundary and starts the next round at once; the
exchange runs on a thread of its own. When the round is back, at the first
batch boundary after, the model becomes the round's result plus what the node
trained meanwhile, and that training goes into the next round's delta, so it
counts once. The next boundary waits for a round still out, so at most one is
in flight and the training waits only for what the network outlasts a round
by. The decision on the store, the recovery of a missing report, the rejoin
and the rendezvous failover are the ones a blocking round goes through.

What it costs: one more fp32 copy of the trainable parameters in host memory,
and an outer update that arrives up to a round late. A checkpoint taken while
a round is out resumes from the round before it, as one taken mid-round
always resumes from the round's start: nothing is applied twice. Every landed
round logs how long the training waited for it, and the model's series has
`train/outer/stalled_seconds` - the whole round when blocking.

**What the lateness costs, measured** (`bench/outer_convergence.py --overlap`,
two nodes, 0.48M parameters, three seeds). A round that lands a quarter of a
round late costs under 0.01 of held-out loss, half a round 0.015, a whole
round 0.05-0.07 - which still leaves the pair 0.11-0.12 ahead of one node
given the same wall clock. It is off until a run on rented machines puts a
real network time against those numbers.

**`outer_inner_steps: auto` lets the link set H** (GPU-231), the same as
`outer_auto_steps: true`. The run starts at 500 and, after every round, moves
H toward the value at which the training waits `outer_network_share` of the
round for the network, measured by the round itself: blocking, the whole
exchange against the round's training; with `outer_overlap`, only what the
network outlasted the next round's training by. H comes down as well as up -
fewer steps per round has been the better model wherever it was measured - at
most halved or doubled in one round, and between `outer_min_inner_steps` and
`outer_max_inner_steps`. Each node proposes from its own clock and the
rendezvous store keeps the first proposal, so every node changes H at the same
round: blocking, the round that starts right after; with `outer_overlap`, the
one after that, since the next round is already training when a result lands.
A node that joins or resumes takes the H the run had reached. Each change is
logged, and the model's series has `train/outer/inner_steps`.

It optimises what the network costs, not the model: nothing during a run says
what an H does to the loss. `bench/round_steps_auto.py` puts it against fixed
H at equal wall clock on a simulated link (two nodes, a small model, three
seeds): on a fast link and a medium one it ends within 0.02 of the better
fixed H - a different one on each - where each fixed H loses 0.05-0.1 on the
link it does not suit. On a slow link it used to lose to H=500, because the H
it reached left the run three rounds.

**`outer_min_rounds` keeps the run some rounds** (GPU-282). With `max_steps`
known, H never goes above the steps left divided by the rounds still owed to
`outer_min_rounds` (5 by default): after the first round of 500 in a run of
4800 steps, H can reach at most 4300 / 4 = 1075. The ceiling wins over the halving limit and over
`outer_min_inner_steps`, and every node computes it from the run's step count
and round, which they share, so two nodes that measure their link differently
still end up with the same H. `0` turns it off; without `max_steps` there is
nothing to divide and H moves as above. On the slow link of
`bench/round_steps_auto.py` it takes auto from 1.81 to 1.43, 0.075 ahead of
H=500 on each of three seeds; on the medium link it does not bite.

**With `outer_overlap` the share left unset is 0** (GPU-283), not a quarter.
Overlapped, the training waits only for what the network outlasts the next
round by, so a share of 0 is the smallest H the network fits behind, the
network's seconds over a step's, and a quarter had auto shrink H below that to
wait more. Measured overlapped on the same bench: on the medium link auto
lands 0.003 from H=120, the H that just hides the network, and 0.017 ahead of
H=500; on the slow link it is level with H=500, which already hides it. On a
fast link the H that hides the network can be under `outer_min_inner_steps`,
and there H=64 beat auto at the floor of 32 by 0.02: raise the floor. A share
set by hand is kept in either mode; 0 is accepted only overlapped, where it
means something. It does not go with
`outer_round_seconds`: the clock closes the round wherever H stands, so the
rule would read every round as too short. Both set, H stays fixed and the
problem is logged.

**`outer_round_seconds` is what makes nodes of different speeds work.** With a
step count, every node does the same work and the slowest sets the pace. With a
clock, every node stops at the same moment having done as many steps as it
could, and the step counts differing becomes the normal case. Set both and
whichever comes first closes the round.

**`outer_combine` was decided by measurement.** A delta is already proportional
to the work behind it, so weighting *again* by step count counts a fast node
twice. On nodes drawing from the same distribution that is invisible;
give each node its own data and `step_weighted` costs **45% more loss** than
the default. Leave it on `mean` unless you have measured otherwise.

**A round closes at the top of an iteration.** Never inside
`optimizer.step()` — closing it there would write the averaged parameters into
the model underneath an optimizer mid-step. Ravex takes that moment from the
`DataLoader` iterator or, without one, from the first forward of the trained
model after each step (GPU-276). A loop where it sees neither - one that calls
`model.forward` directly, say - has to give it explicitly:

```python
for begin in range(0, len(data), batch_size):
    ravex.batch_boundary()
    ...
    optimizer.step()
```

Without it no round closes until the run ends - the function returning closes
the one left due - and every node trains alone until then. Ravex warns once,
naming the call, a couple of steps after the first round comes due.

**What it needs from the launcher: a store, from one of two places.** Peer
addresses, the job token and who is in the run live in a key-value store.

*torch's*, when the ranks have called `init_process_group` — `torchrun`,
including across machines with `--rdzv-backend=c10d`. The group is used for its
store and never for the exchange. What it constrains is everything around that:
every rank has to be there at the start, a node that arrives later has no rank
to be given, and the store lives in the torchrun agent on the endpoint's
machine — which the exchange reads on every fetch, so losing that machine stops
every round.

*Ravex's own*, from `ravex rendezvous` (GPU-129):

```bash
ravex rendezvous --port 29400        # on a machine that stays up; it trains nothing
```

```yaml
outer_loop: true
outer_rendezvous: 10.0.0.5:29400     # or RAVEX_RENDEZVOUS
outer_job: my-run                    # or RAVEX_OUTER_JOB: keeps runs apart on one server
outer_min_nodes: 2                   # or RAVEX_OUTER_MIN_NODES
```

Each node is then plain `python train.py`: no torchrun, no process group, no
`RANK`. It takes the next number from a counter on the server that never hands
one out twice. The first `outer_min_nodes` wait for each other and start the
run; every node after them joins the run in progress — it takes the outer
parameters and momentum the members publish for a round they all agree on, and
contributes from that round. A node that crashes and is started again is a new
node, and joins the same way.

**Set `RAVEX_JOB_TOKEN`, on the server and on every node** (GPU-134): a secret
whoever launches the run makes and hands out with the address.

```bash
RAVEX_JOB_TOKEN=$(openssl rand -hex 32) ravex rendezvous --port 29400
```

With it the store listens on loopback only, and the port is a gate that lets a
connection through only once it has proved the token; a node reaches it through
a forwarder `connect` opens on its own loopback. A stranger at the port never
touches the store: no number, no key read or written, no place in the run. On
their own connections the round exchange and the replication ring prove the
same token again, and it never crosses the wire in either place — only HMACs of
it bound to a nonce and to both ends. One token per server, so jobs sharing a
server have to trust each other; the simple rule is a server per run.

**Without it the server has no authentication**: whoever reaches its port can
take a number, write any key, and read the token rank 0 leaves on the store.
Keep that port on a private network.

**If the server dies, the nodes can elect another** (GPU-229). Give
`outer_rendezvous` several addresses, the same list in the same order on every
node, and give each node its place in it:

```yaml
outer_rendezvous: 10.0.0.5:29400,10.0.0.6:29400,10.0.0.7:29400   # the first is where the run starts
outer_member: 1                      # or RAVEX_OUTER_MEMBER: this node's address in that list
```

A starting node's place is also its number in the run (GPU-237): node 1 is
node 1 in every line of the log and in the round reports, also when it reaches
the server before node 0, as it does when it restores its store first on a
resume. Which nodes start the run is still decided by who arrives first; a
node that arrives once they all have joins in progress, with a number of its
own above theirs.

When the server stops answering, the nodes still training look for one serving
the run's next *epoch* at those addresses, in order; if none does, the node
whose place comes first starts `ravex rendezvous` on its own address, in a
process that outlives its training. Nothing of the dead server's state is
copied: the nodes register again on the new one and take the outer parameters
from the node that got furthest, as at the start of a run, and a node that was
a round behind then rejoins to take the momentum too. The new epoch opens only
once more than half of the last round's nodes are on it, so a network cut in
two never trains two models: its smaller side stops instead. So a run on two
nodes with the server on one of them cannot carry on when that node dies: the
survivor is one of two, not more than half. A node started later is given the same list and finds the run where
it is now.

One more limit: without that list the server is a single point,
and restarting it loses the job's state — though a small process is easier to
keep alive than a spot GPU.

A run that has lost one of its starting nodes takes a new one in its place:
the joiner waits for the acknowledgement of the starting nodes still in the
run, and a node that died without a word is not among them (GPU-406). Each
starting node marks the rounds it writes the run's state down for a joiner,
and one that has stopped marking them has stopped training. The joiner takes
the outer parameters and the momentum from the nodes still there, and
contributes from the round it announced, like any other join.

A node that joined serves the next joiner as the starting nodes do: it gives
the run's state, marks its rounds and acknowledges (GPU-408). So a run whose
starting nodes have all been replaced, one preempted box at a time, still
takes a new node, from the nodes that took their place.

**`RAVEX_EXCHANGE_ADDRESS` is required whenever the nodes are not on one
network.** Behind NAT, nothing a process can ask its own kernel returns the
address a peer dials. Set it to the address peers should reach this node at,
optionally with a port.

**Nodes in several regions: `outer_region`** (GPU-143). A flat round has every
node download every other node's delta, `(N-1) x S` bytes per node per round,
over whatever link joins them - and between regions that link is the slow one,
5-12 MB/s measured between Europe and the US. Give each node its region and
the round closes in steps instead:

```yaml
outer_region: eu                     # or RAVEX_OUTER_REGION; another node: us
```

1. within each region, the round as usual among that region's nodes;
2. one delegate per region - the lowest node of its region's round - sums its
   region's deltas into one aggregate, and only the delegates exchange those:
   the link between regions carries `(R-1) x S` per region instead of
   `(N-1) x S` per node;
3. every delegate combines the same aggregates in the same order and serves
   the result, and every node takes the outer step with it - so every node
   holds the same parameters, bit for bit.

A region enters a round whole or not at all, and the combine modes give the
answer they give flat, up to the order of the additions. A node whose delegate
cannot serve the result takes it from another region's delegate - over the slow
link, for that round - and stops and rejoins only if none answers. Every node
of the run sets a region, or none does; with none the round is the flat one.

A region is one network, so its nodes must reach each other: before the first
step every node connects to each peer, and one that cannot connect to a node of
its own region stops with `RegionUnreachable`, naming it (GPU-233) - two halves
of a region would train two models. Start the run again on other machines. A
peer in another region that does not answer is only warned about: its round
closes over whoever answered.

A node that cannot reach the rendezvous at all is the same fault, found
earlier (GPU-242): while it waits for the rendezvous to be up - up to
`outer_deadline`, since node 0 may boot minutes later - a dial that is refused,
or a name that does not resolve yet, is a server or a machine not up yet, and
is waited for; two minutes in which every dial goes unanswered, the packets
lost, is a network that does not carry the pair, and the node stops with
`RegionUnreachable` rather than after the whole `outer_deadline`.

**When it pays, measured - and when it does not.** The round over regions
cuts what crosses regions and pays for it in time: its three steps run one
after the other, where the flat round fetches from every peer at once. On
2026-10-02, four RunPod boxes, two in Romania and two in North America
(Montreal and North Carolina), 116 ms apart (GPU-143):

| delta per node | flat round | over regions | bytes across the ocean, per round |
| -- | -- | -- | -- |
| 100 MB | 4.5 s | 8.3 s | 800 MB flat, 200 MB over regions |
| 400 MB | 12 s | 17 s | 3.2 GB flat, 800 MB over regions |

That link carried some 80 MB/s per node across the Atlantic, so the flat
round's two crossings overlapped and cost little more than one. A region
pays in time when a crossing costs more than twice a fetch within a region -
on the 5-12 MB/s measured between the same continents in September, the same
arithmetic puts a 400 MB round at about half the flat round's time - and the more
nodes per region, the sooner: a flat node fetches every node outside its
region, a delegate one aggregate per region. With one node per region it never
pays: the delegate is that node, and the round is the flat one plus a step.
Where bytes across regions are what is billed, it pays from the first round.

**What `outer_inner_steps` costs the loss, measured.** A byte-level transformer
on two contiguous shards, 2048 local steps per node, held-out loss: H=1 **2.69**,
H=8 1.51, H=64 **1.45**, H=512 1.78 — against 1.55 for one node given the same
wall clock and 1.38 for one node given the same *tokens*. Two things to take
from it. **Small H is not the safe direction**: H=1 is the worst arm, because an
outer step per inner step compounds the Nesterov buffer at `outer_lr` thousands
of times and overwrites the inner optimizer each time. There is no small-H limit
where this becomes ordinary data parallelism. And **H=512 degrading is about
rounds, not about H**: at equal tokens a larger H is fewer exchanges, and 512
there was four of them in the whole run. Pick H from the link —
`bench/round_link_cost.py` reports the H at which the network is a quarter of
the round — and make sure the run gets more than a handful of rounds at it.

**`outer_momentum` is 0.7, not DiLoCo's 0.9, and that is measured** (GPU-192).
DiLoCo spreads a 0.9 buffer over thousands of rounds; a run here gets tens, and
at round 0 a Nesterov step with 0.9 already travels 1.9 times the delta. On the
two-node teacher of `bench/outer_momentum.py`, five seeds, H=50, the held-out
loss at 2000 steps against one node training alone (negative is the group
winning):

| inner optimizer          | 0.9       | 0.7       | 0.5       | warmup to 0.9 |
| ------------------------ | --------- | --------- | --------- | ------------- |
| Adam 1e-4, batch 8       | **−0.25** | −0.20     | −0.10     | −0.24         |
| Adam 1e-3, batch 64      | −0.02     | −0.02     | −0.02     | **−0.04**     |
| Adam 1e-3, batch 8       | +0.19     | −0.07     | **−0.08** | −0.04         |

and on the transformer of `bench/outer_convergence.py`, three seeds, held-out
loss against 1.81 for one node: 0.9 gives 1.69 at H=32 and 1.73 at H=64, 0.7
gives 1.56 and 1.65, the warmup 1.53 and 1.64. 0.9 is the best arm only where
the inner optimizer moves slowly, and the worst where a round's delta is large
and noisy, where it loses to one machine on every seed. 0.7 and 0.5 both beat one node on
every seed of every arm, and 0.7 by more everywhere but the noisy arm. If your rounds are many and
small, `outer_momentum: 0.9` is worth trying; `outer_momentum_warmup: 10` ramps
it in over the first ten rounds and is the best arm on the transformer at H=32,
but at H=25 on the noisy teacher it lost to one node, so it is not the default.

**`outer_save_dtype` is measured now, and still `null`.** Same bench: every
dtype column within ±0.005 of no cast at every H, with fp8 marginally ahead at
H=64 — noise, in other words. Including the
specific worry, that a delta truncated the same way every round accumulates its
error instead of averaging it out: at H=8 there are 256 rounds to accumulate
over and the column is flat. On the link this is for, bf16 took the report from
15.8 MB to 11.7 MB and the round's network from 3.28 s to 2.61 s — **a fifth
off every round** — for no measurable change in publish time, even though a cast
makes each node read its own report back before averaging it (local disk, not
network).

So it stays off not because nobody has looked, but because turning it on is what
surfaced a defect in the seed round, and because the evidence is one 0.48M model
on one box. Set `outer_save_dtype: bf16` and take the fifth — it is the smaller
of the two bets that measured free, keeping fp32's exponent range and losing
only mantissa (0.14% of relative error per element against fp8's 2.3%). `none`,
`off` and an empty value all turn it off again.

**Block formats: `fp8_block` and `fp4_block` (GPU-139).** One power-of-two
scale per 128 elements (fp8) or 32 (fp4, the MXFP4 layout) instead of one per
tensor, so a block of small values keeps a scale of its own. Ravex quantizes
the delta and hands Moonclip bytes it does not cast again; the format travels
in the report, so a reader needs no setting to match. Measured on the delta of
a real H=8 round, after compression:

| `outer_save_dtype` | on the wire | bits per element |
| -- | -- | -- |
| `none` | 1.00x | 27.5 |
| `bf16` | 2.35x | 11.7 |
| `fp8` | 4.90x | 5.6 |
| `fp8_block` | 4.79x | 5.8 |
| `fp4_block` | **7.58x** | **3.6** |

And what it costs the loss, `bench/outer_convergence.py`, 2026-09-30: two nodes,
contiguous shards, H=8 for 2048 local steps — 256 rounds for the error to
accumulate over — three seeds:

| seed | `none` | `fp4_block` | `fp4_block` + feedback |
| -- | -- | -- | -- |
| 0 | 1.5284 | +0.016 | +0.020 |
| 1 | 1.5015 | −0.013 | +0.000 |
| 2 | 1.4935 | +0.004 | +0.007 |

**fp4 costs nothing this bench can see**, at 3.2x fewer bytes than bf16 — the
difference between H of ~3200 and ~800 for a 1B model on 7 MB/s. Error feedback
(`outer_error_feedback: true`) does not help at this size either, so it stays
off; it keeps a copy of the trainable parameters per node, never exchanged and
not passed to a node that joins.

**Every node can produce either format**, on any device: the quantization is
plain torch, so the format is one per job, not negotiated per node.

**Quantized on the GPU when there is one.** The outer delta lives on the host,
and quantized there fp4 costs ~30 ns per element — some 30 s a round for 1B
parameters. So each tensor goes to the GPU, is quantized there, and only its
codes come back. With TileLang installed, a kernel does the GPU part; without
it, the same torch code does. Measured on an RTX 4090 through the platform,
2026-09-30, 64M elements from host to host:

| | torch on the CPU | torch on the GPU | TileLang kernel |
| -- | -- | -- | -- |
| `fp8_block` | 0.34 s | 0.073 s | 0.075 s |
| `fp4_block` | 1.90 s | 0.062 s | 0.047 s |

The kernels write the torch path's bytes exactly — `bench/quant_cost.py`
checks it on every run and says `CHECK OK` — so a node with the kernel and one
without send the same report. Most of the win is being on the GPU at all;
the kernel adds a quarter of a second a round at 1B parameters.
`bench/quant_compile.py` compiles the kernels for a list of GPUs on a machine
without one.

**What is not handled.** Floating-point buffers — batch-norm running statistics
— are not exchanged; each node keeps its own, and it says so once at startup.

## Diagnostics

One environment variable exists to make something measurable that is
otherwise unreachable. **Not a setting.** It has no place in `ravex.yaml`, it
does nothing useful in a real run, and it carries a rule about how it must be
applied across machines.

### `RAVEX_ASSUME_NO_NUMPY`

Forces Ravex to behave as though torch cannot convert a tensor to NumPy.

Every agreement between ranks — the step to resume from, which stores each
machine can see, the run id, whether the storage is shared, whether every rank
succeeded — goes through one object-gather helper. That helper has two
implementations, and it picks the NumPy-free one *only* when
`tensor.numpy()` fails. Every image worth renting ships NumPy, so without this
variable the replacement is unreachable on real hardware and would ship having
never run on a network.

**Set it per machine, deliberately.** The interesting case is one rank with
NumPy and one without, which is what two boxes from one provider look like
when they come up from different images. Setting it on one node and not the
other is the *intended* use.

`RAVEX_SPLIT_DRAIN` used to live here as a second diagnostic. It has been
promoted to the normal path — see [Reading the handoff
log](#reading-the-handoff-log) — and is no longer read.

## Step budgets

A resumed script runs its own loop from the top. `for epoch in range(10)` has
no idea that 7 epochs already happened in a previous process, so it does 10
more — from the right state, but well past the intended budget.

`max_steps` fixes this from Ravex's side. Once the counter reaches it, the
dataloader stops handing out batches: the epoch in progress ends there, any
remaining loop iterations fall through instantly, and the script exits on its
own terms — Ravex never raises anything into user code.

```yaml
max_steps: 50000
```

Total optimizer steps across every restart is then exactly 50000, not "50000
rounded up to the end of whatever epoch that fell in".

The unit is optimizer steps, which under AMP is not the same as loop
iterations: an overflowing gradient makes `scaler.step()` skip the optimizer,
and a skipped step does not count because nothing about the model changed.

## Example

```yaml
# ravex.yaml
checkpoint_every: 250
max_steps: 50000
backend: moonclip
keep_last: 3

storage:
  type: r2
  bucket: my-training-runs
  prefix: gpt2-wikitext
  endpoint: https://<account>.r2.cloudflarestorage.com
  path: /workspace/.ravex-cache

log_file: /var/log/ravex.log
```
