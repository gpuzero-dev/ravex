# Changelog

## Unreleased

### Fixed

- **A DDP run stopped with Ctrl-C resumes from its final checkpoint.** The stop
  can find the ranks one step apart. The final checkpoint was written, but the
  resume went back to the last periodic one, up to `checkpoint_every` steps
  earlier, because not every rank had its random state for the final step.
- **A run stopped or failed inside an iteration no longer skips a batch.** The
  final checkpoint counted the batches read since the last `optimizer.step()` as
  trained, so the resume went on from the next one; with gradient accumulation
  it could skip several. It now reads them again, with the random state they
  had. This covers a `DataLoader` whose position Ravex counts, not one with a
  `state_dict()` of its own.
- **A node joining from far away no longer stops the nodes already in the run
  (GPU-643).** With rounds of a couple of seconds and a slow link to the
  rendezvous, its request to join could arrive after the round it named, and
  every healthy node that read it ended with `MembershipError`. The joining node
  now allows for the time its own calls take, and a late request is turned down
  and made again for a later round.

## 0.25.1 — 2026-12-27

### Security

- **The store behind `ravex rendezvous` listens only where it was told.** With
  `RAVEX_JOB_TOKEN` or TLS it was meant to be on loopback, behind the gate, but
  torch opened it on every interface, on a port of its own, and it answered
  there without the token. `--host` was ignored the same way without a token.
  Affected: outer-loop runs whose rendezvous machine has ports other machines
  can reach. Until you upgrade, let only the rendezvous port through its
  firewall.

## 0.25.0 — 2026-12-26

### Added

- **`keep_every` keeps a full checkpoint every so many steps for good
  (GPU-646)**, to fork from later. Off by default.

### Changed

- **Needs Moonclip 0.6.0**, which has `keep_every` and can reduce the store of
  a run that is over to its last checkpoint (GPU-644).

## 0.24.0 — 2026-12-26

### Added

- **Recovery from a GPU out-of-memory error in the middle of a run (GPU-591),
  on by default.** The ranks agree on it, turn on activation checkpointing,
  then optimizer state on the CPU, and carry on, on the same machine. Splitting
  the batch is opt-in (`split_on_oom=True`). Batches whose gradients were lost
  are drawn again, a whole accumulation cycle included. An OOM inside
  `optimizer.step()` goes back to the last checkpoint on disk. When nothing is
  left to try the run stops, with the reason in `status.json`. Turn it off with
  `oom_recovery=False`. Measured on the CPU with simulated OOMs, not yet on a
  GPU. See `docs/configuration.md`.
- With `oom_recovery` on, Ravex sets
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` when no allocator setting
  is given, and warns in the first three steps when less than
  `oom_memory_margin` (10%) of the GPU's memory is free.

### Changed

- **`ravex.log_metrics` is now `ravex.log`.** Same arguments, same decorator
  form. The old name still works, so no script has to change.

### Fixed

- A node whose gather from its peers failed no longer proposes a round of its
  own, which could split it from the nodes still alive (GPU-568).

## 0.23.0 — 2026-12-20

### Added

- **Optional TLS 1.2+ / mTLS transport for rendezvous and delta exchange.**
  Configured via `RAVEX_TLS_CERT`, `RAVEX_TLS_KEY`, `RAVEX_TLS_CA`, and
  `RAVEX_TLS_SERVER_NAME` (`ravex/_dist/tls.py`). Network threat model and TLS
  deployment guidance documented in `SECURITY.md`.
- **N-D `DeviceMesh` resharding.** Added pure N-D reshard planner
  (`shard_dims`, `mesh_coord_from_rank`, `global_boxes`, `plan_reshard_nd`,
  `check_covered_nd`, `sources_needed_nd`) and tree helpers (`shard_specs`,
  `take_shard_slices_nd`, `build_resharded_tree_nd`) supporting 2D FSDP2+TP,
  3D HSDP+TP, repeated `Shard(dim)` axes, replicated-axis deduplication, and
  same-world-size layout transitions when `reshard_on_resume=True`.
- **In-process elastic re-entry.** `@ravex.train_loop(elastic=True)` now
  catches `RegroupRequested` raised by `ravex.request_regroup()`, tears down
  the runtime cleanly without writing a spurious exit checkpoint or overwriting
  `status.json`, runs the optional regroup callback, and re-enters the loop
  resuming from in-memory state (capped by `MAX_ELASTIC_REGROUPS = 1000`).
- **Native stateful `DataLoader` and `IterableDataset` support.** Automatically
  detects, saves, and restores `state_dict()` / `load_state_dict()` on
  `StatefulDataLoader` subclasses and stateful `IterableDataset`s.
- **Formal Ravex ↔ Moonclip capability contract.** Added
  `MOONCLIP_PROTOCOL_VERSION = 1`, `MoonclipCapabilities`, and
  `probe_moonclip_capabilities()` (safe with opaque PyO3/Rust signatures),
  surfaced as `moonclip_cap` in `ravex status`, and documented in
  `docs/moonclip-contract.md`.
- **`sharded_cpu_offload` configuration option.** Lets FSDP `per_rank` saves
  stage device tensors directly through backends with `prefers_device_tensors`
  (Moonclip pinned staging) instead of forcing pageable CPU offload.
- **Tiered configuration metadata and documentation.** Added `CONFIG_TIERS`
  covering all 77 user-facing fields and reorganized `docs/configuration.md`
  into 4 tiers.
- **Expanded GPU `PEAKS` table.** Added dense TFLOPS entries for `B200`,
  `RTX 5090`, `RTX 5060 Ti`, `RTX 6000 Ada`, `L40`, and `MI325X`.
- **CI/CD improvements.** Added `pull_request` trigger with `ruff` and
  `pyright` checks in `CI.yml` and a manual `workflow_dispatch` workflow
  (`gpu-check.yml`) for CUDA / TileLang / FSDP2 verification.

### Changed

- Decomposed `RavexRuntime` (`ravex/_runtime.py`) from 5,387 lines into 4
  cohesive lazy controllers: `PreemptionController`, `TelemetryController`,
  `CheckpointCoordinator`, and `OuterLoopController`.
- Updated `pyproject.toml` metadata (`authors = [{ name = "GPU Zero" }]`,
  `Development Status :: 4 - Beta`) and added `[tool.ruff]` and `[tool.pyright]`
  configuration.

### Fixed

- Replaced the two-thread `_pipe` forwarder in `ravex/_dist/rendezvous.py`
  with a single-threaded non-blocking `select.select` loop handling TLS
  `pending()`, `SSLWantReadError`, and `SSLWantWriteError`, eliminating an
  OpenSSL / Python 3.14t free-threaded deadlock.
- Hardened rendezvous listener with `MAX_CONNECTIONS = 256` cap, dual-stack
  IPv4/IPv6 bind, and `close_forwarders()` cleanup wired into shutdown/reset.
- Anchored `ResumeManager._fall_back()` at `failed_step` so shared-store
  fallback never resumes past the step agreed across ranks (GPU-548 + GPU-241).
- Persisted `ravex._contamination.Check` state across checkpoints via
  `state_dict()` / `load_state_dict()` with per-device coefficient caching.
- Rejected non-finite floats (`nan`, `inf`, `-inf`) in
  `RavexConfig._normalize()`.

## 0.22.12 — 2026-12-07

### Fixed

- **A node that cannot read its outer loop state is healed, or the run
  stops (GPU-618).** The failure was a warning, and the node went on from its
  weights with no momentum, even as the node the others take their state
  from. It is now never chosen while a node that read its own spoke, so it
  takes that node's state in the seed round; when no node could read its
  own, every node stops with an error instead of starting without momentum.

## 0.22.11 — 2026-12-07

0.22.10 was never published: its release was cancelled during an outage of
GitHub Actions, and everything it held is here.

### Fixed

- **Ranks agree where each one used to decide alone (GPU-618).**
  - Several ranks resuming from the store rank 0 wrote for them resume at the
    same step, or all start from scratch together. A read error on one rank
    used to send it to an older step, or to step 0, beside the others.
  - The replication ring picks sockets or collectives for every rank at
    once. A rank whose sockets did not open used to wait in `dist.recv` for a
    neighbour still on its socket, for the process group's timeout, at every
    interval. The ring's sockets give up after 600 s without a byte, so a
    neighbour gone without a reset no longer holds the training thread.
  - A node that joins a run, or takes the starting state from another,
    receives the outer optimizer's round count. Under `momentum_warmup` it
    weighed the momentum buffer at 0 while the others used the ramp, and the
    models parted from the round it entered.
- **A gated rendezvous reuses one forwarder per server (GPU-618).** Each
  `connect` used to leave a listening socket and a thread behind, once a
  second during a failover.
- **No silent fallbacks where a run's history is at stake (GPU-618).**
  - A machine that came up without its store and cannot read the bucket
    stops with `ResumeRefused`. It used to start from scratch, and its first
    save would sync a fresh store over the bucket's.
  - A Moonclip that will not open a store with checkpoints in it stops the
    run. Falling back to `torch.save` there trained again from step 0 beside
    the run's history; the fallback stays for a store that is still empty.
    An unknown `backend` name is reported and read as `moonclip`.
  - `storage_is_shared` enters the gather even when this rank cannot write
    its marker, so the other ranks no longer wait out the process group's
    timeout at startup.
  - Under `save_dtype`, a node that cannot read back its own round report
    raises instead of averaging the uncast delta, which parted it from its
    peers by a quantization error for the rest of the run. In a round the
    node leaves and rejoins; at the seed the run does not start.

### Removed

- The branches for a Moonclip without `sync_prefix` or tensor hashes, dead
  at the 0.5.0 floor. A snapshot without hashes is now an error, which the
  audit log records and the checkpoint does not pay for.

## 0.22.9 — 2026-12-07

### Changed

- **Moonclip 0.5.0 or later (GPU-617).** From 0.4.11 a store's pins are
  sealed, and an older Moonclip fails on them. The sync of 0.4.13 copies a
  pack a piece at a time, where an older one held it whole in memory beside
  the run, and uploads its parts to S3 in parallel. 0.5.0 releases the GIL
  while it pins and finalizes a snapshot.

## 0.22.8 — 2026-12-07

### Changed

- **The last checkpoint of a run is a full (GPU-597).** A resume or a fork
  from where a run ended reads one snapshot and does not depend on an earlier
  full surviving retention. When the delta window had already saved the last
  step as a delta, the end of the run writes it again as a full; only rank 0
  of a model that is not sharded does that, so no peer waits on it.
- **Moonclip 0.4.10 or later.** 0.4.9 shuffles the bytes of a full before
  compressing it, about 10% smaller on deepseek-1b, and writes stores in a
  format an older Moonclip refuses (GPU-596); 0.4.10 takes the request for a
  full that the last save makes.

## 0.22.7 — 2026-12-07

### Changed

- **Moonclip 0.4.8 or later (GPU-578).** It says once, with its numbers,
  when the link to the bucket cannot carry a checkpoint before the next one
  is due, and at the end what the last sync still has to send. With an older
  one the bucket fell behind in silence, and a node idle while it uploaded
  looked stuck. Its trial delta that weighs as much as a full is also written
  as a full, so a fork from that step downloads one full instead of a full
  and a delta (GPU-583).

## 0.22.6 — 2026-12-04

### Fixed

- **A fork from a bucket no longer fails where the folder of the stores is
  not the run's to write (GPU-577).** The parent came down beside the store
  and failed with EACCES on a node that runs the training as a user of its
  own; it now comes down in the temporary folder there.

## 0.22.5 — 2026-12-04

### Fixed

- **A fork no longer starts from step 0 when another thread asks
  `ravex.step()` first (GPU-577).** The resume ran on that thread, the loop
  trained from 0 beside it, and its error was lost there. It now runs only
  on the thread that opened the run; any other reads the count.

## 0.22.4 — 2026-12-04

### Changed

- **Moonclip 0.4.7 or later (GPU-571).** Its pool takes at most four threads
  unless `MOONCLIP_THREADS` says otherwise, where an older one took a thread
  per core and, on a big node, the cores the training needed while a
  checkpoint was written in the background.

## 0.22.3 — 2026-12-03

### Changed

- **Two costs paid on the training thread went (GPU-568), measured with
  `bench/hook_overhead.py`.** A CPU scalar metric is read when it is logged
  instead of cloned and read later by the writer, and `goodput.json` is
  written at most once a second rather than at every `metrics_every`, which on
  NTFS was half a millisecond: a run with the default metrics went from about
  340-440 µs a step to 280 on a tiny CPU model. NumPy's random state is still
  read at every step without a dataloader: leaving it for the checkpoint
  saved 33 µs, and resumed a loop that draws with `np.random` one draw late.
### Fixed

- **No value in `ravex.yaml` stops the run (GPU-568).** `.inf`, or text where
  an int or a float field wants a number, is reported in `problems` instead of
  raising, and so are an unknown key and an unreadable `RAVEX_*` variable,
  which used to be dropped without a word.
- **A shard dim that is not an int is unknown (GPU-568).** `int()` made a
  dimension of 2.5, `"1"` and `True`; `shard_dim` now refuses them.
- **A round decision with the wrong types is unreadable (GPU-568).** It is no
  longer forced into a set and applied.
- **A resume that landed exactly on an epoch boundary replayed that epoch
  (GPU-568).** `TrackedSampler.restore` installed the epoch offset only when
  the sampler's epoch was above zero, so the one resume that lands on a
  boundary - the offset the next epoch needs - was the one that did not get
  it, and the run trained the same epoch again. Found by a property over every
  batch position of a resumed run; the property is
  `test_a_resume_after_any_batch_reads_exactly_the_rest_of_the_uninterrupted_run`.
- **A joiner gives a late member a moment before entering (GPU-568).** Under
  the one-round margin a live member can reach the admit round's boundary
  after the joiner, with a mark from before the announcement. Acknowledgements
  are now waited for on every member, bounded by `ACK_WAIT_SHARE` of a round
  and `ACK_WAIT_MAX`. Only a member that marked a round since the announcement
  can keep the joiner out: a node that died just before it does not.
- **Two zero-length tensors on the wire raised `ValueError` (GPU-568).**
  `torch.frombuffer` refuses a zero-length buffer, so a rank replicating an
  empty tensor - an empty shard, a buffer of no elements - failed the round
  with "both buffer length (0) and count (-1) must not be 0". A zero-length
  block now travels and loads as the empty tensor it is.
- **`state_digest` raised on a strided one-element tensor, and on an empty one
  (GPU-568).** `view(torch.uint8)` refuses a tensor whose last stride is not
  1, and torch reports every one-element tensor as contiguous whatever its
  stride; a model with a single-element view among its parameters could not be
  digested, so a joining node compared nothing. Empty tensors are skipped and a
  strided last dimension is copied into a fresh row first.

## 0.22.2 — 2026-12-01

### Changed

- **Ravex needs Moonclip 0.4.5 (GPU-566).** Moonclip 0.4.5 writes stores in
  a new format - a journal beside the manifest, which keeps a save from
  slowing as the store grows, and a checksum on every file of it - and an
  older Moonclip fails to open such a store. A node whose cached environment
  still had 0.4.4 could not resume a run a node with 0.4.5 had saved; it now
  refuses to start, saying which version it needs (`MoonclipTooOld`), as for
  every earlier floor.

## 0.22.1 — 2026-12-01

### Fixed

- **Two `ravex ship` on one store no longer both send it (GPU-541).** A cron
  on a cluster's login node that fires again before the last ship ended sent
  the whole backlog twice and appended to the same ledgers from two machines.
  `ship` now holds a lock on the store (`.ship.lock`, released with the
  process); the second one says so and exits 1, which a caller that retries
  until everything arrived already treats as "again later". A training run
  does not take the lock, so the login node can ship a run while it trains.

## 0.22.0 — 2026-11-30

### Added

- **`status.json` says where the run stops and how long it has left
  (GPU-549).** With `max_steps` set it carries `final_step`, and once a step
  has been timed `remaining_seconds`: the steps left times a moving average of
  this process's own step time, with the time blocked on saves taken out, so
  one checkpoint does not push the estimate up. After a resume or a fork it
  counts only the steps left, and says nothing until it has timed one of its
  own. A run without `max_steps` has neither field - its end is its data's,
  and an ETA made up from it would be wrong. The platform reads them for the
  run page's progress bar.

### Fixed

- **A finished FSDP run no longer dies at exit with SIGABRT (GPU-547).**
  `terminate called without an active exception`, now and then, on one rank
  of a gloo job after the last step: the run had finished and exited -6,
  which torchrun and smith read as a crash. The cause is in torch and shows
  without Ravex too: an FSDP model sits in reference cycles, so its gloo group
  outlives `destroy_process_group()` until the collection the interpreter
  runs while it finalizes, and a gloo worker that needs the GIL then is ended
  mid-destructor. Measured on torch 2.15 under CI load: 3 runs in 240 without
  Ravex, 1 in 60 with it. A function decorated with `train_loop` now collects
  those cycles from an `atexit` hook, before finalization starts: 0 in 480.

## 0.21.2 — 2026-11-28

### Fixed

- **Every rank of a DDP job resumes with its own random state (GPU-548).**
  A replicated checkpoint is written by rank 0 alone, and it carried rank
  0's generators; on resume every rank got them. Ranks that draw from their
  own seed (`torch.manual_seed(seed + rank)`, random augmentation, a sampler
  of their own) then drew rank 0's batches, and the run was another one -
  found by an 8-node kill benchmark that resumed at the right step every time
  and matched 28 steps of 400. Each rank now records its own state at every
  checkpoint, beside the store (`<storage.path>.rng`) and with no collective,
  so the save on the way out still works when the peers are gone; on resume
  each rank takes its own back for the checkpoint's step. A rank killed
  outright records nothing on the way out, while the survivors' rank 0 still
  writes a checkpoint as it stops; so the ranks agree on the newest step every
  one of them recorded and resume there - a few steps trained again, and the
  same run. A rank that has no record at all - its machine and disk are gone -
  continues with rank 0's and logs it. Not under the outer loop, where every
  node has its own store. `tests/distributed/test_ddp_buckets_nodes.py`
  proves it on 3 and 8 ranks, with a rank SIGKILLed mid-run among them.

- **Training on the CPU runs at PyTorch's own speed again (GPU-443).** Since
  0.14.4 a run held glibc's mmap threshold at 128 KB, so that memory a
  checkpoint frees goes back to the system. On a GPU that costs nothing, but
  on the CPU every activation over the threshold became an `mmap` and a
  `munmap` per step: 8 DDP ranks went at 31 steps/s where plain PyTorch
  went at 52. The threshold is now held only on a machine with CUDA; a CPU
  run gets 50-53. And the per-rank random state of GPU-548 is recorded at
  checkpoints and on the way out, not at each save of a delta window, where
  rewriting it at every step had brought the same run down to 18 steps/s.

## 0.21.1 — 2026-11-27

### Fixed

- **A DDP resume on more than two ranks replays exactly (GPU-542).** DDP
  regroups its gradient buckets after the first backward, and a resumed
  process reduced its first step with the initial layout; with three or more
  ranks the position of a gradient in its bucket decides the order the ring
  all-reduce adds the ranks in, so the run drifted by a rounding error from
  that step on. A checkpoint now records the rebuilt layout and a resume
  rebuilds it before the first forward. Proven on three gloo ranks in
  `tests/distributed/test_ddp_buckets_nodes.py`; the two-rank test could not
  see it.
- **An FSDP resume with an optimizer that holds no tensors (GPU-543).** SGD
  without momentum keeps no state but its hyperparameters, and torch's
  restore, which reads the device off that state, stopped on "Expected
  device to be set": the run refused to resume. The model is restored and the
  hyperparameters put back group by group.

## 0.21.0 — 2026-11-27

### Added

- **`ravex.track(state=...)`: the state a resume used to lose (GPU-540).**
  An EMA kept as a dict of tensors, the best metric, an early-stopping
  counter: none is a torch object, so Ravex never saved them, and a resumed
  run started the average over and forgot its best. Pass a dict, updated in
  place on resume, or an object with `state_dict()`/`load_state_dict()`. It
  is read back like the rest of the checkpoint, tensors and plain data only.

## 0.20.2 — 2026-11-27

### Security

- **A resume no longer runs code from the checkpoint (GPU-538).** The
  `torch_save` backend and the import of other tools' checkpoints read them
  with `torch.load(..., weights_only=False)`, so whoever could write to the
  checkpoint directory or bucket could run code in the process that resumed.
  They now go through `ravex._safe_load.load`: `weights_only=True`, plus
  NumPy's arrays and dtypes for NumPy's RNG state, and `UnsafeCheckpoint` on
  anything else. Under Moonclip the same comes from Moonclip's own reader,
  in Moonclip 0.4.3, which this release now requires.

### Fixed

- **With the audit log and Moonclip, every checkpoint gets its fingerprint
  (GPU-539).** The previous step was fingerprinted from `list_snapshots()`,
  which since GPU-517 does not wait for a save in flight: a step still being
  written was missed, and with `keep_last: 1` retention removed it before its
  entry asked again, so the entry said `null`. The backend now waits for the
  writer first.

## 0.20.1 — 2026-11-27

### Fixed

- **After a resume from an older step, the latest step is the last one
  saved (GPU-530).** `latest_step()` returned the largest step in the store:
  a pinned step of the history a resume left stays there, and a resume, and
  the ranks' agreement on a step, went back to the abandoned history. It is
  now the step `load_latest()` restores. Needs moonclip 0.4.2, which drops
  that history when an older step is saved.

## 0.20.0 — 2026-11-26

### Added

- **Data contamination (GPU-437).** `ravex contamination build --tokenizer
  <name>` writes an index of the 13-grams of MMLU, HellaSwag, GSM8K and
  ARC-Challenge in that tokenizer's ids (exact hashes, no Bloom filter), to a
  file or `s3://`. With `contamination_index` set, a run compares a sample of
  its training forwards' token ids with it on the device and logs
  `data/ngram13_overlap` and `data/benchmark_overlap` (per benchmark too)
  every `metrics_every` steps.

## 0.19.0 — 2026-11-26

### Added

- **Compute metrics (GPU-522).** With nothing in the script but the
  decorator, every `metrics_every` steps: `perf/goodput` (the share of the
  run's wall-clock spent on steps that stay in the model, across resumes and
  crashes) and `perf/goodput_tokens_per_s`; `perf/tflops_per_gpu` beside the
  MFU; `perf/samples_per_s_per_gpu` and `perf/tokens_total_per_gpu`;
  `perf/data_wait_s`, `perf/checkpoint_s` and `perf/comm_s`, where the step
  time goes; and `perf/usd_per_m_tokens` when `RAVEX_PRICE_PER_HOUR` says what
  the machine costs. The goodput sums ride in the checkpoint's metadata, not
  its state, so the same training still fingerprints the same.

## 0.18.0 — 2026-11-26

### Fixed

- **An automatic H with `outer_overlap` counts only the training (GPU-521).**
  The wait for the previous round to land counted as training time, so on a
  link slower than the training H read the round as long enough, halved,
  met no wait the next round, doubled, and swung between two values without
  ever hiding the network. Measured on `bench/hsdp_link.py` (4 Mbit/s): H now
  climbs, the time spent waiting drops by 10-16 points and the steps per
  second rise by 10-65%.

### Changed

- **An HSDP node takes an automatic H (GPU-213).** `outer_auto_steps` was
  refused on a node of several processes, because each shard's run measured
  and decided its own H and a node could end up holding shards of different
  rounds. Every shard now decides H on shard 0's job, under the same key for
  the round: the first proposal of any process of any node is everyone's H,
  with no collective between the processes of a node. `outer_overlap` works
  across shards as it is, each landing its own round, and is now tested
  there. `outer_round_seconds` is still refused, since a clock is per process.

## 0.17.0 — 2026-11-26

### Added

- **HSDP: a node of several processes in the outer loop (GPU-213).** With
  `outer_rendezvous` and torchrun inside each machine, process `r` of every
  node exchanges its own shard of the model with process `r` of the others,
  in a run of its own on the same rendezvous (`<outer_job>.shard<r>`). Under
  FSDP2 a parameter is a DTensor and the outer loop trains its local shard,
  so each GPU sends its part of the model at the same time as the others
  instead of one process sending all of it. Each shard keeps its rounds and
  its outer state in a directory of its own. The processes of a node have to
  close every round at the same step, so such a node takes rounds counted in
  steps and its `outer_member`, and refuses `outer_round_seconds` and
  `outer_auto_steps`.

### Changed

- **A node joins a run a round sooner (GPU-213).** A joiner announced the
  round after next and stood idle for the whole round in between, so that
  every member met the announcement at a boundary before the round it takes
  effect. A member reads announcements at a boundary before it says who that
  round is over, so meeting one at the admit round's own boundary is in time
  too, and is accepted now. A joiner that saw the run's round move announces
  the next round, when rounds last a second or more; otherwise it keeps the
  two-round margin. Once its round has come it waits a moment for the
  members still passing that boundary to acknowledge it, rather than asking
  for a later round. In the benchmark against torchft, on rounds of about
  3 s, a joiner now takes 12 s to contribute, from 15; torchft's takes 7.
- **The outer loop is built at the top of the first iteration, before any
  step (GPU-213).** It was built at the first `optimizer.step()`, when every
  node had already trained one step on its own data, so no two held the same
  parameters and the shortcut below could never apply: on RunPod the
  download it was written to skip still happened. A model registered after
  the first batch is still taken at its first step.
- **A `DistributedSampler` is split across the nodes too (GPU-213).** In a run
  of several nodes each with several processes, the sampler is widened from
  the node's processes to the run's: node `k` of `n`, process `r` of `p`,
  reads part `k * p + r` of `n * p`. It was left alone, and rank 0 of every
  node read the same data, which the outer loop then averaged.
- **A node that already holds the run's starting state does not download
  it (GPU-213).** At the start of a run every node but the source fetched the
  outer parameters and momentum from the source, even when it had built the
  same model from the same seed: 40 s for 0.5 GB on a RunPod private network,
  the source training meanwhile and then waiting as long at the end of the
  first round. The source now writes a SHA-256 of its state before the state,
  and a node whose own state has the same digest - parameters, momentum, step
  counts and round, bit for bit - starts at once. Any difference downloads as
  before. torchft skips its transfer with `init_sync=False` by assuming the
  seeds agree; this checks.
- **A node takes the run's starting state as soon as it is written
  (GPU-213).** It asked for it every 0.2 s, and the source writes it within
  moments of every node agreeing on it, so a start lost about that long on
  every node but the source. It asks every 0.05 s.

### Fixed

- **The ranks of a sharded run save at the same steps between two
  checkpoints (GPU-520).** Each rank has its own Moonclip, and each one's
  steps between saves follow how busy its own writer was. In a gathered run
  only rank 0 writes, so rank 1 came down to a save at every step while rank
  0 did not, entered a save alone and waited in a collective until NCCL's
  watchdog killed both ranks: found on two RTX 5080 with FSDP1 resumed from a
  step between two checkpoints. Rank 0's Moonclip now decides: at each
  checkpoint it hands its number to the other ranks, which follow Moonclip's
  rule with it until the next one. One small collective per checkpoint.

- **HuggingFace `Trainer` resumes exactly from a checkpoint in the middle
  of an epoch (GPU-519).** Accelerate's `DataLoaderShard`, the loader that
  `Trainer` iterates, fetches one batch before it yields the previous one.
  Ravex counted the batches on the `DataLoader` underneath it, so every
  checkpoint taken mid-epoch recorded one batch more than the loop had
  trained. A resume then skipped that batch, and every later batch was off
  by one. The step budget let the batch already fetched through as one step
  too many. A run killed at step 14 and resumed from 12 fast-forwarded 5
  batches instead of 4 and trained 29 steps instead of 28. Ravex now counts
  the batches on Accelerate's loader. A checkpoint on an epoch boundary was
  never affected, which is why the test, always killed there, did not catch
  this. It now also kills mid-epoch.

## 0.16.2 — 2026-11-25

### Fixed

- **A node that finishes no longer waits for a peer that died rounds ago
  (GPU-213).** On its way out a node lingers until its peers have taken its
  last round's report, so none closes that round one short. It waited for
  every peer of the run, a dead one included, for the whole linger (up to 60
  s), and a peer still training, which asked it for a round it would never
  publish, waited as long. It waits now only for the peers its last round
  was decided with. In the benchmark against torchft a kill had been charged
  44 s that came from this, at the end of the run; it costs 0 s, and the
  arm's tokens/s went from 251 to 607.

## 0.16.1 — 2026-11-25

### Fixed

- **A checkpoint no longer holds the training loop for its own write
  (GPU-517).** At each `checkpoint_every` step the run sent the platform its
  list of checkpoints from the training thread, and listing the store waits
  for the write in flight - the checkpoint's own. On deepseek-1b a 9.5 GB full
  stopped training for the 80 s of its write, every checkpoint. The listing
  thread of GPU-504 sends the list now, woken by the checkpoint; only at the
  end of the run is it sent from the run's thread, before the store closes.

## 0.16.0 — 2026-11-25

### Changed

- **Moonclip chooses the saves between two checkpoints (GPU-517).** With
  `delta` on, Ravex offers Moonclip every step and saves the ones it takes:
  every checkpoint, and between two as often as what a save costs - the
  copy, the write, the upload, timed by Moonclip over each window - leaves
  room for, down to a save at every step. A run starts at one save per
  checkpoint, so nothing is written before the first: on deepseek-1b with
  AdamW that is what 0.15.1 did by a rule, now by measurement. Deltas while
  the first one weighs under half its full, fulls after that. The window of
  `checkpoint_every` steps is kept by age, and holds at most `keep_last`
  fulls' worth of bytes however cheap saving is. Ravex no longer weighs deltas,
  watches the bucket fall behind, or compares the optimizer with the
  checkpoint: those three rules (GPU-418, GPU-516) are gone, replaced by
  Moonclip's measurement. Needs Moonclip 0.4.0.

## 0.15.1 — 2026-11-24

### Fixed

- **The check on the optimizer also covers a store opened to look for a
  resume (GPU-516).** With `resume` on - the default, and the platform's -
  the store is open before the first step, and 0.15.0 asked only when it was
  not: on a GPU deepseek-1b still saved at steps 1 to 4. Now a store that has
  not weighed its deltas yet goes on with fulls before writing one.

## 0.15.0 — 2026-11-24

### Changed

- **A resume that must resume stops when the model no longer fits the
  checkpoint (GPU-497).** With `require_resume` - set by the platform on
  every resume - a model of another shape used to be skipped with a warning:
  fresh weights trained on under the step counter and history of the run
  they replaced. It now stops with `ResumeRefused` and says why ("If a
  parameter that changes the model was changed, start a new run from scratch
  instead"), as a fork and `keep_hyperparameters` already did. A plain re-run
  of a script without `require_resume` still warns and carries on.

### Fixed

- **A run whose optimizer outweighs its deltas starts with fulls (GPU-516).**
  With Moonclip and `delta` on, a run weighed its first deltas before deciding
  between a delta at every step and a full every `checkpoint_every`. With Adam
  on every parameter those deltas are fulls in all but name: on deepseek-1b
  two 9 GB saves at steps 1 and 4 stayed in the bucket, and a stop waited for
  them to go up. At the end of the first step Ravex now compares the
  optimizer's state with the whole checkpoint, and at half or more it starts
  with fulls and writes nothing before the first `checkpoint_every`. A LoRA,
  whose optimizer holds the adapters only, still starts with deltas.

## 0.14.12 — 2026-11-23

### Fixed

- **The platform hears of every checkpoint within half a minute (GPU-504).**
  The checkpoint list went to the backend only at a `checkpoint_every` step
  and at the end. A two-node run stopped at step 69, before its first step
  100, left a complete 9.6 GB full in its bucket with no row on the platform:
  no resume to offer, and nothing in the Checkpoints tab to say what the
  bytes were. A thread of its own now sends the list every 30 s; the store's
  listing waits for writes in flight, so it never runs on the training
  thread, and an unchanged list is not sent again.

### Changed

- **Every file on PyPI comes with a PEP 740 attestation (GPU-491)**, signed
  with Sigstore under the release workflow's identity, so a ravex file can be
  checked to come from this repository's CD and the tagged commit.

## 0.14.11 — 2026-11-22

### Fixed

- **Every node but the first waits for the rendezvous as the first does
  (GPU-501).** With several addresses in `outer_rendezvous` the other
  starting nodes take another way in, and it waited up to `outer_deadline`
  without a word: on 2026-11-22 node 1 of two L40S pods waited 15 minutes,
  silent, for a node 0 its packets never reached. Every 30 s it now says why
  each address has no server yet (no answer, refused, a name that does not
  resolve), and when node 0's address has gone unanswered for two minutes
  with nothing else up it raises `RegionUnreachable`, as a node with one
  address already did (GPU-242).

## 0.14.10 — 2026-11-21

### Fixed

- **An outer loop that cannot start says why at once, and the job ends without
  a checkpoint (GPU-501).** The reason only came out in the traceback after
  the exit, and the exit saved a full checkpoint of a model that had trained
  one step alone: for deepseek-1b, minutes of upload to the bucket with the
  log's last line a checkpoint at step 1, which read like a run training.
- **A node still dialling the rendezvous says so (GPU-501).** A name that
  does not resolve yet, or a refused dial, is waited for up to
  `outer_deadline`, and none of that wait was in the log: every 30 s the node
  now says it is still dialling, why, and how long it will wait.

## 0.14.9 — 2026-11-21

### Fixed

- **A long transfer between nodes says how far it has got (GPU-501).** Every
  30 s a receive that is still going logs the MiB arrived out of those
  expected, the rate and about how long is left. A node taking deepseek-1b's
  starting state (about 9 GB) over RunPod's network was silent for minutes
  with its GPU idle, and read exactly like one that had hung.
- **A starting state that is not written yet is no longer reported as lost.**
  The node asking for it logged "no longer holds round 0" while the source
  was still writing it; it now says the state is not written yet and that it
  is asking again.

## 0.14.8 — 2026-11-21

### Fixed

- **No more alarming warnings on a healthy run whose bucket is far away
  (GPU-498).** With a delta at every step, the time the writer waits on the
  link to the bucket no longer counts as what a save costs the loop: the
  backend already answers a slow link by going on with fulls. A quickstart on
  Scaleway writing to Cloudflare R2 warned of "77% of wall time", 46 ms of
  its 53 ms being that wait, and then stepped in 9 ms. With fulls every
  `checkpoint_every` the wait counts again.
- **Going on with fulls is an INFO that says nothing is wrong.** It is the
  run adjusting itself to the link, or to a delta as heavy as a full; as a
  WARNING it read as a fault.

## 0.14.7 — 2026-11-21

### Fixed

- **A restart within one clock tick still cuts the node's metrics line
  (GPU-488).** On Windows `time.time()` moves in steps of about 15.6 ms, so a
  segment started in the same tick as the previous one had the same start and
  the two could be read in either order. Each segment of a process now starts
  strictly after the one before it.
- **The quickstart no longer warns about checkpoint cost (GPU-448).** The
  observation now stays quiet while a handoff costs less than 50 ms per step
  (it was 10 ms): on Windows the README's quickstart warned of 88% of wall
  time to the first script a new user runs.

### Documentation

- The README says to install torch, with the CPU index for a first try
  (GPU-448).

## 0.14.6 — 2026-11-21

### Fixed

- **A fork keeps a LambdaLR's function (GPU-487).** A fork, or a restart with
  `keep_hyperparameters`, put the script's schedule back with the scheduler's
  `state_dict()`, where `LambdaLR` and `MultiplicativeLR` hold `None` for a plain
  function; the script's function was overwritten with it, and the first
  `schedule.step()` raised `TypeError: 'NoneType' object is not callable`. The
  schedule now goes back through the scheduler's own `load_state_dict`.

## 0.14.5 — 2026-11-21

### Fixed

- **Ravex refuses a Moonclip older than 0.3.8 at start (GPU-443).** 0.14.4
  asked for `moonclip>=0.3.8` in its extra but still accepted 0.3.6 and 0.3.7
  when they were already installed, and with them rank 0 of an outer loop
  still held several copies of the state while saving.

## 0.14.4 — 2026-11-21

### Fixed

- **A node whose peer has gone silent ends the job in 120 s (GPU-443).** It
  used to ask for the seed or the round every 0.2 s for the whole
  `outer_deadline` (900 s), swallowing the broken pipe, and then train
  alone; now it fails with `PeerSilent`, so the agent reports it and the
  machine is given back.
- **Less memory when the outer loop starts (GPU-443).** No second copy of the
  saved state, no clone of the reports read, no momentum allocated only to
  measure it, and glibc's mmap and trim thresholds held at their default for
  the whole run so that freed memory goes back to the system. With
  Moonclip 0.3.8 the peak of rank 0 went from 20.1x to 12.7x the parameters;
  `ravex[moonclip]` now asks for `moonclip>=0.3.8`.
- **With a DataLoader, the errors that stop a resume are no longer swallowed
  (GPU-458)**, and the resume waits for the optimizer to exist.
- **An outer loop that does not start ends the job (GPU-459)**; a node trains
  alone only when there was nobody to train with.
- **A store in a bucket does not fall back to `torch.save` (GPU-469)**, a
  disabled runtime leaves SIGTERM to the process, and the resumed step is
  not saved a second time.
- **An optimizer's step hooks end with the run (GPU-476)**, and a resume that
  fails halfway stops the run instead of going on from a state that is
  neither the checkpoint nor a fresh start.

## 0.14.3 — 2026-11-18

### Added

- **`perf/mfu` on an RTX A6000 (GPU-436).** Its datasheet's dense peaks:
  154.8 TFLOPS in bf16 and fp16, 77.4 in TF32, 38.7 in fp32.

## 0.14.2 — 2026-11-18

### Fixed

- **A mixture of experts is charted and measured as one (GPU-436).** The
  blocks are the list that holds the most parameters, not the longest: a
  block's list of experts is longer than the list of blocks, and the
  histograms were taken from one block's experts. And `perf/mfu` counts the
  routed experts at the share a token goes through, `k / experts` from the
  configuration (`num_experts_per_tok` or `n_activated_experts`); a mixture
  whose configuration does not say it gets no MFU, rather than one several
  times too high. The model's shape is read from `args` too, not only `config`.

## 0.14.1 — 2026-11-18

### Added

- **`bench/pretraining_cost.py` (GPU-436).** A decoder of about a billion
  parameters trained with nothing but the decorator and a logged loss, which
  times each step and says what a histogram step adds. No change to the
  library.

## 0.14.0 — 2026-11-18

### Added

- **The metrics a pre-training run is judged by, with nothing in the script
  (GPU-436).** `perf/tokens_per_s_per_gpu`, counted from the token ids the
  model is called with; `perf/mfu`, against the datasheet's peak of the GPU for
  the dtype each part of the model computes in, and only on a GPU in Ravex's
  table; and `train/ppl` and `val/ppl` beside the `train/loss` and `val/loss`
  the script logs.
- **Histograms per layer.** The embedding, attention and MLP of the first,
  middle and last block, the final norm and the head, in place of the four
  largest parameters; beside them, each one's update-to-weight ratio
  (`train/updates/<name>`) and the blocks' outputs
  (`train/activations/<blocks>.<i>`). The same few parameters however deep the
  model, each sampled down to a fixed size.

### Changed

- **The README no longer gives old versions and platforms (GPU-413).**
  Moonclip's wheels are named for what is published now, and the pin advice
  says which number of the version a patch release moves.

## 0.13.1 — 2026-11-16

### Changed

- **Ravex needs Moonclip 0.3.6 (GPU-422).** Its periodic sync sends each
  snapshot's ranks file with the snapshot's packs. An older one wrote them one
  at a time after the copies: measured from a vast.ai node to R2, ~45 s of a
  ~70 s sync, while the run's metrics and its next sync waited, so the bucket
  fell behind the saves and a node lost mid-run had less to resume from.

## 0.13.0 — 2026-11-14

### Added

- **Each node of a run reads data of its own (GPU-417).** Every node ran the
  same script on the same data, so a round averaged N copies of one node's
  work. Ravex now cuts the order of the `DataLoader` under the script: a
  starting node reads the positions of its place (`outer_member` of
  `outer_min_nodes`), disjoint from the others' and cut from one order seeded
  from `outer_job`; a node that joined later reads all of it in an order of
  its own. The script is unchanged and does not know; on one node nothing
  moves.

### Changed

- **A run whose deltas weigh a full saves fulls instead (GPU-418).** A delta
  at every step is what lets a run resume from any step, and Ravex's default.
  With AdamW the moments change everywhere at every step and Moonclip stores
  such tensors whole, so on deepseek-1b a "delta" weighed a full's 11 GB, at
  every step, more than a rented node's disk holds for a window. Ravex now
  weighs the first two deltas against the full they stand on; when a full is
  64 MiB or more and a delta half of one or more, the run goes on with a full
  every `checkpoint_every` steps, `keep_last` of them, as with `delta: false`,
  and says so once. A resume then starts from the last full. The same happens
  when the deltas are light but the link is not: a bucket more than two
  windows behind the saves at two checkpoints in a row means the syncs cannot
  keep up, and fulls move a window's state once a window instead of once a
  step. Needs Moonclip 0.3.5, which keeps a store it opens again by the new
  retention and says which step the bucket last had whole.

### Fixed

- **Needs Moonclip 0.3.4 or later, whose sync always leaves the bucket a
  checkpoint (GPU-422).** With a delta at every step and a bucket slower than the saves,
  a node preempted after seventeen minutes left no checkpoint in its bucket,
  and its resume started from nothing. Moonclip 0.3.4 puts the newest point up
  first and never deletes what the bucket's manifest names.
- **The checkpoints a run lists to the platform are its bucket's (GPU-422).**
  With a bucket, the list was the local disk's, a window of deltas the link
  had not carried, and the platform offered to resume or fork from steps the
  bucket did not hold: up to step 16800 of a run whose bucket held none. It
  is now the steps the bucket has whole (Moonclip's `remote_steps`), and
  nothing before the first sync has put any there.
- **A run that lost a starting node takes a new one (GPU-406).** A joiner
  waited for the acknowledgement of every starting node, and one that died
  without a word never gave it, so a run that had lost a starting node could
  never take another - the common case on rented machines, where a preempted
  box is replaced. Each starting node now marks the rounds it writes the
  run's state down for a joiner, and the joiner waits only for those that
  marked a round since the one it announced from: two boundaries, so a live
  member that missed one boundary is waited for and the joiner does not
  publish without its acknowledgement. A member that misses the one boundary
  at which it could take the announcement in still leaves and rejoins, as
  before: a safe departure, not two models. Who is averaged in a round is
  still decided on the store, so this changes whom a joiner waits for, never
  which set a round averages.
- **A run whose starting nodes have all been replaced takes a new one
  (GPU-408).** Only starting nodes gave a joiner the run's state and
  acknowledged it, so each one lost for good narrowed who could take a node
  in, and once all of them had been replaced - where a long run on
  preemptible machines ends up - a joiner waited until its deadline, or gave
  up at once reading the run as over. A node that joined now does what a
  starting node does for the next joiner, and marks the round it entered at,
  which is what makes it a member; a number that announced and never got in
  is not waited for.

## 0.12.0 — 2026-11-10

### Added

- **Ctrl-C says the run was kept (GPU-367).** After the final checkpoint, one
  line on stderr just above Python's `KeyboardInterrupt` traceback:
  `ravex: stopped; step 600 is saved in ./checkpoints, and the same command
  resumes from it`. A new user read the traceback alone as a crash.
- `examples/train_gpt.py`, a small GPT with nanoGPT's loop (batches drawn with
  `torch.randint`, no DataLoader, warm-up and cosine LR), and
  `examples/train_ddp.py`, two gloo processes with DDP under `torchrun`. Both
  are stopped and resumed by `tests/distributed/test_examples.py`, which a new
  CI job also runs against the built wheel, installed with Moonclip from PyPI
  in an empty image on 3.11, 3.12 and 3.13 (GPU-367).

### Changed

- **Overlapped, auto H hides the network (GPU-283).** With `outer_overlap`
  and `outer_network_share` left unset, the share is now 0, the smallest H the
  network fits behind, instead of the blocking mode's quarter, which had auto
  shrink H to wait more. On the bench's medium link it lands 0.003 from the H
  that just hides the network and 0.017 ahead of H=500. Blocking the default
  stays 0.25, and a share set by hand is kept; 0 is accepted only overlapped.
- **Auto H keeps the run some rounds (GPU-282).** With `max_steps` known, H
  never goes above the steps left divided by the rounds still owed to the new
  `outer_min_rounds` (5 by default). On a slow link the H the network asked
  for left the run three rounds, and it lost to a fixed H=500. The ceiling
  comes from the run's step count and round, which every node shares, so the
  nodes still agree on H. `outer_min_rounds: 0` restores the old rule.
- **A SIGTERM handler that is already there is a warning (GPU-366)**, not a
  debug line: Ravex does not take it over, so a stop does not save a
  checkpoint first, and nothing else said so. `handle_sigterm: false`
  silences it.

### Fixed

- **A Moonclip older than 0.3.2 stops the run instead of being used
  (GPU-400).** pip holds `ravex[moonclip]` to `moonclip>=0.3.2` only when it
  installs Ravex, so an environment that kept an older Moonclip ran on it, or
  fell back to `torch.save` when it failed. Now activation raises
  `MoonclipTooOld`, before the first step, naming both versions and the
  upgrade command. A Moonclip that is not installed still falls back to
  `torch.save`. The `save_dtype` probe for Moonclip < 0.0.9 is gone with it.
- **The checkpoint list says which steps are deltas and what each weighs
  (GPU-382).** The list a run sends the platform carried only the steps, so
  every checkpoint was stored as a full of no known size. Each entry now has
  `is_delta` and `size_bytes`, read off Moonclip's snapshot list
  (`total_compressed`); `torch_save` answers what is true of it, whole and not
  measured. `ravex ship` sends the same. New: `known_checkpoints()` on every
  storage backend.
- **A node rejoining over slow rounds got back in (GPU-234).** A join waits
  for the run's round to move, announces two rounds later, and takes the
  state written at the end of that round: about three rounds, whatever
  `outer_deadline` was, so with rounds over five minutes against the default
  fifteen no node ever rejoined. The members now write the length of their
  last round beside it, and the join's deadline covers the rounds still to
  come plus one: never earlier than `outer_deadline`, never later than it
  plus the rounds one join takes.
- **A starting node's number is its place, not its arrival (GPU-237).** At a
  resume the node that restored its store first reached the rendezvous first
  and became node 0, so "node 0" in the log, the seed source and the round
  reports was another machine than the one the platform calls node 0. A node
  with `outer_member` now takes that number when it is among the ones that
  start the run (`rendezvous.take_number`); who starts it, and every joiner's
  number, is still decided by arrival, and no two nodes ever hold a number.
- **No false "No run_id is set" on a resume over a rendezvous (GPU-238).** A
  node that resumes a run has the run's identity in the `run.json` its store
  brought back, which wins over any `run_id` and is what its metrics are sent
  under; the warning looked at `run_id` alone, so every node of a run on
  several nodes resumed without `RAVEX_RUN_ID` said it would record a run of
  its own while the platform kept showing one. It now speaks only when the
  node's `run.json` was written by this execution with an id of its own.
- **A loop without a DataLoader resumed on different batches (GPU-367).** Its
  checkpoint is taken at the first forward after the step, and by then a loop
  that draws its batch at the top of the iteration - `torch.randint` over a
  token stream, as nanoGPT does - has drawn the next one: the RNG saved was one
  draw ahead, and a run resumed from it trained on the batch after the right
  one at every step. The losses of `examples/train_gpt.py` killed at step 200
  and resumed were 0.4441 at step 300 against 0.4003 for the run never
  stopped. The RNG is now kept as each counted step leaves it and saved with
  that step's checkpoints, the final one included; the same run resumes on the
  same losses. Loops with a DataLoader are unchanged.
- **The cadence warning fired on one slow handoff, and on a resume's warm-up
  (GPU-367).** It judged a single interval, so the README's quickstart with
  Moonclip, whose handoff averages 4 ms, warned of "79% of wall time" on one
  of 12 ms; and its 50 steps of grace counted from step 0, so a run resumed at
  step 600 warned at step 602, on the writer starting. It now takes the
  average of the last 20 handoffs, and the grace from this process's first.
- The README no longer says pip installs ravex 0.0.4 on Python 3.10: those
  releases are yanked, and pip refuses. It says what torch's NumPy warning on
  a CPU install is.

## 0.11.2 — 2026-11-08

### Fixed

- **A node that cannot reach the rendezvous says so in two minutes (GPU-242)**,
  as `RegionUnreachable`, instead of node 0 waiting the whole `outer_deadline`
  (15 minutes) and the run failing with a generic error. Dials that are
  refused, or a name that does not resolve yet, are still waited for: node 0
  may boot later. Only silence - every dial unanswered for two minutes - is
  taken for a network that does not carry the pair. On 2026-10-18 two RTX
  4090 pods of one region never met, twice, two GPUs paid for nothing.

## 0.11.1 — 2026-11-02

### Added

- **`ravex import neptune` (GPU-355)**: reads the Parquet files that
  `neptune-exporter`, the only export Neptune left when its hosted service
  closed, writes. A run's float series become its metrics, with their steps
  and times; its single values its configuration, and `sys/` its name and
  start. `--run` picks one run where the export holds several. A run that logs
  fractional steps (0.1, an epoch's 2.5), which Neptune allows and Ravex's
  whole steps cannot hold, has its distinct steps numbered 0, 1, 2... in
  order, the same for every metric, and the command says so. It needs
  `pyarrow`, which Ravex does not depend on.

### Fixed

- 0.11.0 said a long CSV is how Neptune exports a run: it is not, Neptune's
  export is Parquet, with the number in `float_value`. `ravex import table`
  stays for any CSV or JSONL file of metrics.

## 0.11.0 — 2026-10-30

### Added

- **`ravex import` (GPU-314)**: a run logged elsewhere becomes a store of its
  own, which `ravex.metrics.read` draws and `ravex ship` sends like any other.
  `ravex import wandb entity/project/run_id` reads a W&B run's full history
  through the `wandb` package, which Ravex does not depend on, with its name,
  configuration and start time; `ravex import table FILE` reads a CSV or JSONL
  export, wide (a column per metric) or long (`metric` or `attribute_path` and
  `value` per row, as Neptune's and MLflow's are). Scalars only; an imported
  run is never resumable, and an import never writes into a store that
  already holds a run.
- The README says how Ravex sits next to Lightning, Accelerate, the Hugging
  Face Trainer, DCP and W&B, what the version numbers promise, and what GPU
  Zero adds (GPU-310). `CONTRIBUTING.md`, `SECURITY.md` and issue templates;
  `NOTICE` points at gpuzero-dev.
- **A resume says so (GPU-308).** One line on stderr, whatever the log level,
  from rank 0: `ravex: resumed from step 1400 in ./checkpoints; it stops at
  step 2000 (max_steps)`, or that no `max_steps` is set and the script's loop
  decides; the same for a fork; and on a fresh run, where the first checkpoint
  went. Without a log file the log shows only warnings, so a resume that
  worked said nothing and could not be told from a fresh start.
  `announce: false` (`RAVEX_ANNOUNCE=0`) silences them.
- `dir(ravex)` lists the API only, not `Any`, `functools`, `logging` and the
  other names the package imports to implement it.

### Changed

- `ravex[moonclip]` asks for Moonclip 0.3.2 or later (GPU-309): a bucket
  reached with a profile or the machine's role, and no keys, needs it.
- **The cadence warning shows its times, and waits (GPU-308).** It printed
  `0.0s of handoff per 0.0s step` as "37% of wall time", at step 12 of a tiny
  model. Times under a second are now in milliseconds, and it is not given
  before step 50 or for a handoff under 10 ms.
- The README says what `checkpoint_every` means with Moonclip (a delta at
  every step; the sync and window interval), that `save_dtype` makes a resume
  inexact, and that `max_steps` is what makes a resumed run end where an
  uninterrupted one would; the history of the `.pth` autoload is left to this
  file.

### Fixed

- **SIGTERM was caught and then ignored on every run but a sharded model
  across several machines (GPU-294).** The handler, on by default, only raises
  a flag, and since GPU-92 the only code reading that flag was the coordinated
  emergency path, which runs for a sharded model split across machines. One
  process, a replicated (DDP) job, a sharded model on one machine: the signal
  no longer killed the process and nothing acted on it, so the run trained on
  to its end and exited 0, and `scancel`, `docker stop`, `timeout` and a
  cloud's preemption stopped nothing until their SIGKILL. Measured on a
  one-process run before the fix: SIGTERM at step 10, the training function
  returned 16.7 s later at step 300, exit status 0. Now the training stops at
  the top of the next iteration (the dataloader's next batch,
  `ravex.batch_boundary()`, or the first forward after the step; mid-step when
  none of those exists), the decorator's teardown writes the final checkpoint
  and flushes, `status.json` says `interrupted`, and the process exits with
  status 143. The same run after the fix: stopped at step 10, exited 0.1 s
  after the signal, and the next run of the same command resumed at step 10.
  A sharded model on one machine stops and flushes but skips the final
  checkpoint, as at any shutdown, because gathering it can hang.
- **The SIGTERM handler outlived the run (GPU-294).** It was never removed, so
  after `train_loop` returned the process could no longer be stopped with
  SIGTERM, and a second `train_loop` in the same process found the signal
  claimed and installed nothing. The teardown now gives SIGTERM back to the
  default, last, after the final checkpoint; a handler the script installed in
  the meantime is left in place.
- **The README's quickstart and `examples/train_mlp.py` did not run (GPU-295).**
  The quickstart called `build_model()` and iterated a `loader` it never
  defined, so copied as printed it raised `NameError`. `train_mlp.py`, the
  "kill it and run it again" example, relied on `examples/ravex.yaml` being
  found by the autoload that 0.0.5 removed: Ravex never switched on, the run
  ignored `max_steps: 1000` and trained 1250 steps, and the second run started
  over. The command its docstring offered instead raised `AttributeError`
  (`ravex.activate` is gone too). The quickstart is now a script that runs on a
  CPU in seconds, and `train_mlp.py` uses `@ravex.train_loop` with its
  configuration as arguments; `examples/ravex.yaml` is gone. Both are run by
  `tests/distributed/test_examples.py`, stopped with Ctrl-C and run again, and
  `train_mlp.py`'s resumed losses are checked against a run never stopped.
- `ravex --version`, which the comment in `pyproject.toml` already promised.
- `examples/dashboard_demo.py` ended by suggesting `python -m gpuzero`, a
  module that is not part of this package; it now says where the runs are and
  how to read one.
- The README's link to Moonclip's S3 section pointed at an anchor that does
  not exist.

## 0.10.1 — 2026-10-24

### Changed

- **Round reports are staged beside the checkpoint store, not inside it
  (GPU-240).** Without `outer_root` they went to `<storage.path>/rounds/`, so
  the closing sync carried every report up to the bucket and a restore brought
  them back down - 24 files and 6.7 MB per node in the GPU-235 bench, for
  files that matter only while their round is open. The default is now
  `<storage.path>.rounds/`. Nothing read them from the store: a peer takes a
  report over the exchange, and a rejoin or a failover opens a directory of
  its own. A bucket written by an earlier version keeps its `rounds/` until it
  is removed by hand; a resume brings it down once and never reads it.

## 0.10.0 — 2026-10-24

### Fixed

- **A node joining a run could be turned away by a member that had already
  taken it in (GPU-279).** A member acknowledged a joiner one step after
  accepting it: an announcement read at the boundary's second look was
  acknowledged only at the next boundary, and within one boundary the round
  was written on the store before the acknowledgements. A joiner that read
  its round in between found one missing, published nothing and asked again -
  while every member waited `outer_deadline` for its report in that round,
  since they had counted it in. The acknowledgement is now written where the
  joiner is accepted, before anything the member publishes after.

### Added

- **Each node's own series in a multi-node run (GPU-232).** Beside the model's
  series - one point per outer round, the mean over the nodes - every node
  now writes what the script logs, as it is logged, on its own steps, into a
  segment whose header says `"node": true`. The first process of each machine
  writes it (`LOCAL_RANK` 0), whatever rank the node holds; scalars only, the
  histograms stay on the model's series. `ravex.metrics.read` returns them
  under `nodes`, `{host: {name: series}}`, kept out of `scalars` and cut at a
  resume of their own machine only, so nodes that all start from step 0 do
  not cut each other's lines. A reader older than this one takes a node
  segment for an ordinary rank-0 one: read a multi-node store with this
  version or later.

- **H can follow the link: `outer_inner_steps: auto` (GPU-231).** Or
  `outer_auto_steps: true`. The run starts from 500 steps per round and after
  every round moves H toward the value at which the training waits
  `outer_network_share` of the round (a quarter by default) for the network,
  from the round's own clock: blocking, the whole exchange; with
  `outer_overlap`, what the network outlasts the next round's training by. At
  most doubled or halved per round, a change under a tenth of H not made, and
  inside `outer_min_inner_steps`..`outer_max_inner_steps` (32-2000). The value
  is decided on the rendezvous store like the round's set, so every node takes
  the same one at the same round - the round now open when blocking, the next
  one with `outer_overlap` - and it travels to a joiner, to a resumed run and
  into the model's series as `train/outer/inner_steps`. Not with
  `outer_round_seconds`, which is said and turns it off. `bench/round_steps_auto.py`
  compares it with fixed H at equal wall clock on a simulated link.

## 0.9.0 — 2026-10-23

### Fixed

- **A loop with no dataloader resumes before its first step (GPU-275).** The
  resume used to happen in the hook after the first `optimizer.step()`: that
  step's forward and backward ran on the fresh weights, the restored state
  overwrote its update, and it was counted anyway - one batch short per
  resume, and the loss at the first resumed step was the loss at step 1. It
  now happens at the first `ravex.batch_boundary()` or `ravex.step()` once an
  optimizer exists, so `ravex.step()` says the resumed step before the first
  one, and a run split in two ends on the weights of the same run in one go.

### Changed

- **Every automatic metric is under `train/` (GPU-274).** `ravex/lr`,
  `ravex/step_seconds` and `ravex/checkpoint_seconds` are now `train/lr`,
  `train/step_seconds` and `train/checkpoint_seconds`; a multi-node run's
  `outer/*` is `train/outer/*`. `sys/*` stays as it is.

### Added

- **No more `ravex.batch_boundary()` in a loop without a DataLoader
  (GPU-276).** Ravex takes the top of each iteration from the first forward,
  after each step, of the models the optimizer trains: a forward pre-hook,
  first in line, that comes off when the run ends. Checkpoints land after the
  LR scheduler instead of mid-step, rounds of a multi-node run close, and the
  run resumes at its first forward. A round the last step made due, which no
  forward follows, closes as the decorated function returns, so the nodes end
  on one model. The call still works, and is still needed
  where Ravex sees neither a dataloader nor the forward - `model.forward`
  called directly.

- **Metrics with nothing but the decorator (GPU-274).** `train/grad_norm`
  every `metrics_every` steps - the norm `clip_grad_norm_` returned, before
  the clip, when the script clips - and every `histograms_every` steps (200)
  `train/weights/<name>` and `train/grads/<name>` of the four largest
  parameters. `training_metrics: false` turns them off. In a multi-node run
  histograms are no longer dropped: the round's writer logs its own.

## 0.8.0 — 2026-10-23

### Changed

- **Ravex no longer reads a bucket's keys (GPU-267).** Moonclip, which
  writes to the bucket, reads them from its environment:
  `MOONCLIP_S3_ACCESS_KEY` / `MOONCLIP_S3_SECRET_KEY` /
  `MOONCLIP_S3_SESSION_TOKEN`, or the `AWS_*` names. **`RAVEX_S3_*` is no
  longer read**: rename those variables. `StorageConfig` loses
  `access_key`, `secret_key`, `session_token` and `resolve_credentials`.
  Needs Moonclip 0.3.1, the first that reads them: `ravex[moonclip]` now
  asks for it.

- **The store transport is Python again (GPU-267).** Replication rounds,
  the pre-staging of a node that joins and `exchange_stores` move stores
  through `ravex/_dist/transport.py` instead of `src/transport.rs`, with the
  same wire format, so nodes of this version and of 0.7.8 still understand
  each other. The two things the Rust bought are kept: the receiving buffer
  has a cursor instead of a memmove per file (GPU-84), and the disk is read
  on a thread of its own, overlapping the socket. On Windows loopback, 1 GiB
  in 8 files: 1508 MB/s, against 977 for the Rust. `prestage_send` and
  `prestage_receive` take the socket, not its descriptor.

- **Ravex is pure Python again (GPU-267).** The reshard planner is
  `ravex/_dist/reshard.py`, the implementation that stood before 0.1.0 and
  that `src/reshard.rs` was held to: the same tests, unchanged, pass on both.
  With the transport already back in Python, nothing is compiled any more:
  the build is hatchling instead of maturin, a release is one `py3-none-any`
  wheel and an sdist instead of a wheel per CPython for Linux x86_64, and
  `pip install ravex` works on any platform torch runs on, with no Rust
  toolchain. The version is written once, in `ravex/__init__.py`.
  `ravex._core`, `Cargo.toml` and `src/` are gone, and `ravex status` no
  longer reports a compiled core.

### Removed

- **`ravex cache` and the S3 client in the compiled core (GPU-267).** The
  cache of compiled wheels and kernels is a machine's work, not a run's, and
  moved to smith (`cache.py`), with the same key, layout and signing
  protocol: a store `ravex cache` wrote is read there as it is. With it go
  `src/s3.rs`, `_core.S3Store` and the `rusty-s3`, `ureq`, `url` and `jiff`
  dependencies; Ravex's Rust core no longer talks to a bucket.

## 0.7.8 — 2026-10-22

### Fixed

- **A node joining a run with short rounds could miss its window and wait
  out its deadline (GPU-263).** Members wrote the outer parameters down for
  a joiner during four rounds from the moment they saw it, while the joiner
  reads the run's round on a clock of its own. With rounds of 16-20 ms the
  four could be over before it had read one: it announced a round nobody
  wrote state for, waited for it until its deadline, and every member waited
  a gather deadline per round for its reports. The joiner now rewrites a
  heartbeat key while it joins, and members keep writing state while it
  moves - closing 30 s after it stops - and through the round the joiner
  announced. A joiner that itself stood still for more than 15 s waits for
  the run's round to move before announcing from it, as for a previous
  join's round (GPU-229). Members of this version serve an older joiner for
  30 s.

## 0.7.7 — 2026-10-22

### Added

- **`outer_overlap`: the training goes on while a round travels (GPU-230).**
  A round used to stop the node from its publish to its outer step, which
  between continents is minutes of a rented GPU waiting. With
  `outer_overlap: true` (or `RAVEX_OUTER_OVERLAP=1`) the node takes its delta
  and a copy of its parameters at the boundary, starts the next round at
  once, and the exchange runs on a thread of its own. When the round is back,
  at the first batch boundary after, the model becomes the round's result
  plus what it trained meanwhile; the next round's delta then carries that
  training, so it is counted once. The next round's boundary waits for a
  round still out, so at most one is ever in flight. The exchange, the
  decision on the store, the recovery, the rejoin and the failover of the
  rendezvous are the ones a blocking round goes through, and a failure in the
  thread reaches them on the training thread. Costs one more fp32 copy of the
  trainable parameters in host memory; the outer update arrives up to a
  round late. Off by default. Each landed round logs how long the training
  waited for it, and the model's series has `outer/stalled_seconds` - the
  whole round when blocking.

## 0.7.6 — 2026-10-21

### Changed

- **A newest checkpoint that will not read is passed over (GPU-241).** A
  pack cut short or bytes that do not match their hash used to stop the
  resume with an error, until somebody reran it with `resume_step` one
  checkpoint back. The resume now tries the one before, and so on to the
  first that reads, logging each step skipped and why. After two deltas in a
  row that fail it goes straight to the full snapshot before them: every
  delta of a window shares one base, and the rest would read that same base
  only to fail again. On several ranks a step one rank cannot read is passed
  over by all of them together, where it used to send every rank back to
  step 0; and a rank whose read raised no longer leaves the others waiting.
  The sentence for the run - "The latest checkpoint, step N, could not be
  read; resumed from step M instead." - is `status.json`'s `notice` for as
  long as this execution runs. A step named with `resume_step` is never
  swapped for another, and when nothing older reads, the first error is
  raised as before.
- **A full snapshot once a window by default (GPU-241).** `full_every`
  defaults to `0`, which means `checkpoint_every`; it was `1000`. Every delta
  of a window is read through its full and the window keeps only the fulls
  its deltas need, so with the old default the store held one full and a
  broken one left no step to resume from. Now the previous full stays until
  the next is written, and the fallback above goes back at most two windows.
  With Adam a delta is 77-93% of a full and shrinks as its base gets closer:
  on `bench/base_cadence.py` (12.6M parameters, CPU) the bytes per step went
  down, 108-115 MiB against 123, and the host time per step up by 5-8%. A
  `full_every` set explicitly is kept as it is.

## 0.7.5 — 2026-10-17

### Changed

- **A run on several nodes resumes where it was (GPU-212).** Each node saves
  the outer loop's state - outer parameters, momentum, round, model steps -
  which `OuterOptimizer.state_dict()` was written for and nothing saved: a
  resumed node rebuilt the loop from its weights mid-round, at round 0 with
  no momentum. It is saved once a round, in `outer_loop/` inside the
  checkpoints' store, and not in each checkpoint: with a delta per step that
  was two copies of the model at every step, and on the rendezvous tests the
  rounds slowed from 7 s to 40 s. A resume takes the newest at or before its
  step, a fork its parent's. And the run starts from the node that had got
  furthest, decided once on the store, with its full state; it used to take
  the parameters alone from rank 0, the node that registered first, so
  nodes resumed from checkpoints of different ages could all step back to the
  oldest. A fresh run still starts from rank 0.
- **A node that cannot reach one of its own region stops the run (GPU-233).**
  With `outer_region` set, the check at the start (GPU-186) no longer only
  warns about a peer of the same region it cannot connect to: it raises
  `RegionUnreachable` before the first step, naming the nodes. A region's
  round is closed by its members together, and two that cannot connect train
  as two models; on rented machines it happened twice in one data centre.
  The name is the last line of the traceback, for a launcher to start the run
  again on other machines. A peer in another region, or a node without
  `outer_region`, is still only warned about.

### Fixed

- **`keep_last` is every snapshot kept with `delta: false`.** Each snapshot
  is then a full one, and Moonclip's own cap on fulls, five, stayed in place:
  `keep_last: 10` kept five.
- **A node arriving as the rendezvous dies finds the next one (GPU-229).**
  `rendezvous.current` probed a server, saw it answer, and failed with its
  connection error when it died before the store was opened - the moment a
  failover begins. It asks again now, and finds the elected one.

## 0.7.4 — 2026-10-16

### Changed

- **The outer momentum defaults to 0.7, not 0.9 (GPU-192).** DiLoCo's 0.9
  is calibrated for thousands of rounds; over the tens a run here gets it
  lost to one node training alone wherever a round's delta was large - on
  GPU-131's teacher, 0.810 against 0.749 at 500 steps - and on a noisy
  inner optimizer it never caught up. 0.7 beat one node on every seed of
  every arm in `bench/outer_momentum.py` and on the transformer of
  `bench/outer_convergence.py`. A run that wants the old behaviour sets
  `outer_momentum: 0.9`; a resumed run keeps the momentum its checkpoint
  carries.

### Added

- **`outer_momentum_warmup`** ramps the outer momentum in linearly from 0
  over that many rounds, so round 0 steps the delta and not 1.9 times it.
  The ramp counts rounds the outer state already carries, so a resume
  continues it. Off by default; numbers in `docs/configuration.md`.
- **`bench/outer_momentum.py`**: the outer loop against one node alone on
  GPU-131's teacher, over seeds, H and momentum schedules, on a CPU.
- **The rendezvous survives its machine (GPU-229).** `outer_rendezvous` takes
  several addresses and `outer_member` a node's place among them. When the
  server stops answering, the nodes still training elect one of those places,
  start `ravex rendezvous` there and carry the run on in a new epoch: they
  register again and take the outer parameters from the node that got
  furthest, as at the start of a run. An epoch opens only once more than half
  of the last round's nodes are on it, so a network cut in two stops its
  smaller side instead of training a second model.

### Fixed

- **A second node joining the same run no longer ends it.** Between joins the
  members' record of which round they are on stays where the last join left
  it; a joiner announcing from it named a round already closed, every member
  raised seeing the announcement late, and the run was over. A joiner now
  waits for that record to move before announcing.

## 0.7.3 — 2026-10-15

### Changed

- **`ravex cache` signs its S3 requests with `rusty-s3` (GPU-203).** The
  bucket client in the compiled core carried a copy of Moonclip's
  hand-written SigV4; it now signs presigned URLs with `rusty-s3`, as
  Moonclip has since 0.2, and keeps only what is its own: retries, the
  multipart upload and its abort, the listing. Still no checksum headers, so
  R2 and GCS take it as before. Building from source now needs Rust 1.85.

## 0.7.2 — 2026-10-14

### Changed

- **`ravex cache` moves sixteen files at a time.** A kernel cache is
  hundreds of small files, and one at a time each waited out a signature
  and a round trip to the bucket: 517 files took four minutes to pull,
  longer than the compilation they saved.

## 0.7.1 — 2026-10-14

### Added

- **Temporary bucket credentials.** `RAVEX_S3_SESSION_TOKEN` (or
  `AWS_SESSION_TOKEN`) goes to Moonclip with the keys, so a store can be
  written with credentials a bucket hands out scoped to one bucket or one
  prefix and for a time, which sign nothing without their token. The
  `moonclip` extra now wants Moonclip 0.2.1: 0.2.0 takes the token, 0.2.1
  also lists an R2 bucket with it, which a restore needs.
- **A put to a signed cache store says its size.** `ravex cache` sends
  `size` with every `put` it asks a signing service for, so the service can
  sign the URL with that length - the bucket then takes no more - and
  refuse a file past what it keeps.

## 0.7.0 — 2026-10-08

### Changed

- **With Moonclip, a delta at every step, and a window of `checkpoint_every`
  steps (GPU-209).** Ravex saved only every `checkpoint_every` (500 by
  default), so until the first checkpoint the bucket held no snapshot and no
  manifest, and a machine lost between two checkpoints cost all the steps in
  between. Now a delta against the last full is saved at every step: copied in
  memory, written to disk by Moonclip's writer, sent to the bucket every
  `checkpoint_every` steps. The store keeps the last `checkpoint_every` steps,
  each one a step to resume or fork from, and the full they stand on, and the
  bucket mirrors that window. `checkpoint_every` defaults to 100; status, the
  steps reported to a metrics endpoint, replication and the log line stay at
  that cadence. With `delta: false` or `torch_save` nothing changes: a full
  every `checkpoint_every`, `keep_last` of them.

  Not Moonclip's merger, which was tried first: it deletes the deltas just
  written, and a pack gone between a sync's listing and its read aborted that
  sync - 20 syncs of 50 on a 500-step run. The window drops the oldest delta,
  which the bucket already holds: 0 of 50.

### Added

- **`full_every` (`RAVEX_FULL_EVERY`), default 1000 (GPU-209).** Steps between
  full snapshots with a delta per step. Moonclip's own cap of ten deltas per
  full is lifted to match, or it would force a full every ten steps.

### Requires

- **Moonclip 0.1.5 (GPU-209).** With a delta per step, retention deletes while
  the sync walks the store; before 0.1.5 a file gone between the sync's
  listing and its read aborted that sync.

### Fixed

- **A start that must resume and finds nothing writes nothing (GPU-206).**
  `NothingToResume` stopped the training but still wrote a `run.json` for the
  empty store, with a new identity, and uploaded it with `status.json`: in a
  run's own prefix that would land over the `run.json` the bucket holds for
  it. Now a refused resume opens no segment and sends nothing.

## 0.6.3 — 2026-10-08

### Fixed

- **Checkpoints reach the bucket as they are written (GPU-206).** With a
  remote store, Moonclip synced every hundred saves - its default, which
  Ravex never changed - so at one save every few hundred steps a run's
  checkpoints reached the bucket only when it closed. A node the provider
  took back left none: a run that had checkpointed to step 1500 resumed on a
  new node with nothing to resume from. Every save is now synced in
  Moonclip's background thread; each sync sends only what the bucket lacks.

### Added

- **`require_resume` (`RAVEX_REQUIRE_RESUME`) (GPU-206).** A start that must
  carry on from a checkpoint and finds none, locally or in the remote, raises
  `NothingToResume` instead of training from step 0 under the same name -
  which overwrote the run's `run.json` in the bucket and paid for training it
  had already done. An agent sets it for a resume somebody asked for.

## 0.6.2 — 2026-10-04

### Added

- **`ravex cache` with no bucket key on the machine: `sign+https://<service>`**
  **(GPU-200).** A machine that runs somebody else's code cannot keep a
  bucket's keys from that code, and a bucket key is worth the whole bucket.
  This store holds only `RAVEX_CACHE_TOKEN` for a service that signs one
  operation at a time (`get` and `put` answer with a presigned URL, `list`
  with the paths) and decides which it allows; the bytes go straight between
  the machine and the bucket.

## 0.6.1 — 2026-10-04

### Added

- **Wheels for Python 3.14t, the free-threaded build (GPU-189).** The
  extension declares itself safe without the GIL, so importing it on 3.14t
  leaves the GIL off; until now a 3.14t install had no wheel to pick and
  compiled from the source distribution, which needs a Rust toolchain. CI
  runs the test suite on 3.14t as well.

### Fixed

- **Metrics reach a backend behind Cloudflare (GPU-193).** They were sent
  under urllib's default name, `Python-urllib/3.x`, which Cloudflare refuses
  as a bot's (403, error 1010) before the request reaches the backend; they
  now go as `ravex`.
- **A refused run description no longer stops the metrics for the rest of
  the run (GPU-193).** The refusal ended the thread that sends them, and
  nothing more went out until the next execution. It is now waited out and
  tried again, as when the backend is down.

## 0.6.0 — 2026-10-03

### Changed

- The README's project layout and size figures, and the CI paths it names,
  now match the repository.

### Added

- **`ravex cache key|pull|push` (GPU-181).** A directory of compiled wheels or
  kernels (Triton, Inductor, TileLang) is filled from what a machine with the
  same key already built, and what this one added is sent back. The key is
  everything that changes the binary: CPU, each GPU's compute capability,
  Python, torch with its CUDA, and the version of each library named with
  `--with`. It is stored whole beside the files and compared field by field
  on every pull, so a machine with another key loads nothing. The store is
  a directory or a bucket (`s3://bucket/prefix`, keys in
  `RAVEX_CACHE_ACCESS_KEY`/`RAVEX_CACHE_SECRET_KEY`), reached through a SigV4
  client in the compiled core copied from Moonclip's, `_core.S3Store`.

- **Rounds over regions: `outer_region` (GPU-143).** With nodes in several
  regions, the round closes within each region first; one delegate per region
  sends a single aggregate of its region's deltas across the slow link, every
  delegate combines the same aggregates in the same order, and every node takes
  the outer step with that result - bit for bit the same everywhere. The link
  between regions carries `(R-1) x S` per region per round instead of
  `(N-1) x S` per node. A region is in a round whole or not at all; a node whose
  delegate does not serve the result takes it from another region's. Unset,
  the round is the flat one, unchanged. `DeltaExchange` gained `namespace`
  (a node's exchanges keep their keys apart) and `inherit` (a node's second
  exchange takes the first one's token and job scope, which rank 0 otherwise
  makes new at every start); a round report gained an optional `extra`
  metadata key, which an older node never reads.

- **`ravex export --to deepspeed` (GPU-145).** A checkpoint leaves Ravex as a
  DeepSpeed universal checkpoint, which DeepSpeed resumes at ZeRO stage 1, 2
  or 3 and any data-parallel size with `"checkpoint": {"load_universal":
  true}`. Weights always; Adam's moments when the parameter names are known
  (a sharded group in `gather` layout, or an optimizer built from
  `model.named_parameters()`), and otherwise left out with a note. Checked
  against DeepSpeed 0.19.7 by `integration/frameworks/check_deepspeed_export.py`:
  weights and moments equal by name after DeepSpeed resumes and saves again,
  and the next step identical to the one from DeepSpeed's own converter.

### Fixed

- **A node out of a run that has ended finishes, it does not fail
  (GPU-186).** A node that left to rejoin and finds every member gone now ends
  its training as finished, through an internal `RunOver` - a `BaseException`, so a
  script's own `except Exception` does not swallow it - instead of raising the
  round's error. On four rented machines that one node made the whole run look
  failed.
- **A node says at the start which peers it cannot reach (GPU-186).** Once
  the run's nodes have met, each opens a connection to every peer's exchange
  and warns about any that does not answer, naming the address. Two pods in
  one data centre that could not reach each other used to show up only as
  peers that did not answer a round.
- **A node does not wait to join a run that has ended (GPU-186).** A node
  finishing its training now says on the rendezvous that it has left, and a
  node trying to (re)join gives up as soon as every member has - it used to
  wait out `outer_deadline`, fifteen minutes by default, for members that
  would never take it in. Seen on four rented machines, where it kept a node
  billed after the run was over.
- **A DeepSpeed checkpoint saved in bf16 is recognised (GPU-145).** DeepSpeed
  names its optimizer shards `bf16_zero_pp_rank_*` when bf16 is on, and the
  reader identified such a checkpoint as nothing at all - so neither
  `convert_foreign` nor `ravex export` would take it. Checked against
  `zero_to_fp32` at stages 1, 2 and 3, with two parameter groups and with
  stage 3 cut into sub-groups.
- **A DeepSpeed checkpoint reads back as the whole model (GPU-145).** The
  ZeRO reader returned the parameters the optimizer steps and nothing else:
  no buffers (BatchNorm's running statistics), no frozen parameters (a LoRA's
  base weights), and no tied ones - GPT-2's `lm_head.weight`, the first real
  model tried, came back missing. All three are now added as `zero_to_fp32`
  adds them, and checked bit for bit against it on GPT-2 medium at stages 1,
  2 and 3.

## 0.5.0 — 2026-09-30

### Added

- **`@ravex.save_dtype`: precision declared on the module (GPU-137).** On a
  class, `@ravex.save_dtype("fp8")`; on an instance,
  `ravex.save_dtype(model.experts, "fp8")`. It covers the module's weights and
  buffers, sharded or not, and renaming the attribute changes nothing. The
  deepest annotation wins, and an instance beats its class. Against the
  configuration: a `save_dtype` glob that names tensors beats an annotation,
  and an annotation beats a component name, `*` or a bare value. An annotation
  that ends up covering nothing is logged. See "On the module" in
  `docs/configuration.md`.

- **A multi-node run logs the model's metrics, not each node's (GPU-135).**
  With `outer_loop: true`, what the script logs is averaged over the round:
  each node sends the mean of every name with its round report, and the
  lowest-numbered member of the round writes one point per name, weighted by
  the steps behind each node, on the model's step axis (every step of every
  node). With it, `outer/round`, `outer/nodes`, `outer/steps` and
  `outer/seconds`, so a platform can say where a run is without reading the
  rendezvous store. The model's series is a segment of its own under rank
  `-1`, and the reader cuts it only by its own kind. `OuterLoop.model_steps`
  is kept in the checkpoint and handed to a node that joins. Histograms are
  not averaged and are dropped with a warning; system metrics stay per
  machine. **The round report format gained a metadata key**: an older node
  ignores it, and a newer one reads a report without it as a node that logged
  nothing.
  The state handed to a joining node carries the model's step count too, so
  a joiner and the members it joins have to be on the same version.

- **`preemption_notice`: the emergency save is not tried when it cannot land
  (GPU-132).** On SIGTERM the preempted rank now logs what the last
  checkpoint cost it, skew included. With `preemption_notice` set to the
  provider's seconds from SIGTERM to SIGKILL, and that cost above it, the
  coordinated save is not announced: the rank flushes the last periodic
  checkpoint and exits without joining the round, and the others time out of
  it on the short-timeout group. Unset by default, and then the save is
  attempted as before. Across two continents under synchronous FSDP the save
  took 95 s against ten of notice; that shape is documented as out of scope
  for the emergency path.

- **`outer_save_dtype: fp4_block` and `fp8_block`: the outer delta quantized
  with one scale per block (GPU-139).** A power-of-two scale per 32 elements
  (fp4, MXFP4) or 128 (fp8) instead of one per tensor. Ravex quantizes, and
  Moonclip stores the codes without casting them again. fp4 puts 3.6 bits per
  element on the wire, 7.6x under uncast and 3.2x under bf16, and costs
  nothing measurable in loss: three seeds of 256 rounds, within ±0.016 nat of
  fp32. Plain torch, so every node can produce it. **A new report format**: a
  node on an older version cannot read a block-quantized report, so every node
  of a run needs this version before the run sets it. With it,
  `outer_error_feedback`, off by default, which did not help at this size.
  The quantization runs on the GPU when there is one (0.06 s for 64M
  elements from host to host on an RTX 4090, against 1.9 s on the CPU), with
  optional TileLang kernels that write the same bytes as the torch path.

### Changed

- **A `save_dtype` glob is no longer shadowed by a component written before
  it (GPU-137).** Rules that name tensors — any glob but the bare `*` — now go
  ahead of `model`, `optimizer` and the rest. `{model: bf16, "*expert*": fp8}`
  used to store the experts in bf16, because `model` matched them first and
  the second rule never fired; it now stores them in fp8.
  `{model: none, "*": bf16}` means what it meant.

### Fixed

- **"Emergency checkpoint did not complete" on ranks that were not supposed
  to write.** Under `sharded_checkpoints: gather` only rank 0 writes, and the
  others reported a successful coordinated save as a failed one. They now say
  "written by another rank". Seen in a two-process SIGTERM test in Docker.

### Security

- **The job token no longer crosses the wire, and can stay off the store
  (GPU-134).** The round exchange and the replication ring used to open every
  connection by sending the token itself, to whatever address the dialled
  rank had advertised on the rendezvous store. Anybody who could write that
  store - which is anybody who reaches a `ravex rendezvous` port - could
  advertise a listener, wait for a member to dial, and from then on answer as
  a member: its delta went into the average. Both handshakes now send a nonce
  and an HMAC of the token bound to both ranks (and, in the exchange, to the
  round and the kind of request), and answer with a different HMAC over the
  same. `RAVEX_JOB_TOKEN`, when set, is the token and is never written to the
  store; without it rank 0 still makes one and leaves it there, which is only
  right on a private network. The keys a job leaves on the store are scoped by
  a separate incarnation rank 0 makes at every start, since a token handed in
  is the same across restarts. **The wire format changed**: nodes on this
  version and on an older one do not recognise each other.
- **`ravex rendezvous` closes behind `RAVEX_JOB_TOKEN` (GPU-134).** With the
  token in its environment the server keeps torch's `TCPStore` on loopback
  and puts a gate on the public port: it speaks first with a nonce, lets a
  connection through only when it answers with an HMAC of the token, and then
  relays bytes to the store. A node holding the token reaches it through a
  forwarder on its own loopback that does the handshake, so nothing above
  `rendezvous.connect` changes. A stranger never reaches the store - no
  number, no key read or written - where before it could take a place in the
  membership and write the keys the rounds agree on. One token per server;
  jobs sharing one share it. Without the token the server is open, as before,
  and says so when it starts.

### Added

- **A fork from a parent in a bucket (GPU-159).** `fork_from` also takes the
  `store_uri` a run reports when its store is remote - `s3://bucket/prefix` -
  so a fork can start on a machine that never held the parent: a rented node
  is gone once it stops, and its store lives on only in the bucket. The
  parent's store is reached with this run's own storage settings (endpoint,
  region, credentials), copied into a directory beside this run's store,
  read as a local parent is, and deleted once the step is in memory; nothing
  is pushed back. Moonclip only, since it is what writes to a bucket. The
  whole store comes down, not just the step - fine for the runs the platform
  forks today, and the thing to change when a store is too large for it. **Not
  pinned:** a pin lives beside the manifest of the machine that trains the
  parent, and the copy is not that machine's, so the log says retention there
  may take the step before this run writes a checkpoint of its own.

### Fixed

- **`ravex ship` no longer renames a store in a bucket after its local copy
  (GPU-159).** The command sent the backend the store's local path as its
  address, so shipping a finished run from the machine that trained it -
  what the platform's agent does after every job - replaced the
  `s3://bucket/prefix` the run had reported with a directory that goes away
  with the machine, and a resume or a fork elsewhere was sent there. Without
  an address given, the one in the store's `run.json` is used.

## 0.4.0 — 2026-09-25

### Added

- **`resume_step`: come back at the step you name (GPU-148).** For going back
  to a point a run has passed — the last checkpoint before the loss went bad —
  and the machinery a fork will start from. A step the store does not hold
  **stops the run** instead of falling back to the newest: the number was
  typed, and the reason to type it is that the newest is not wanted, so a
  fallback would resume the very history the request was leaving behind. The
  error lists the steps the store does hold, because after retention a number
  remembered from a log is often just past the edge of what survives.

- **Forks: `fork_from` and `fork_step` (GPU-149).** A new run that starts
  from step N of another, in a store of its own: the first start, with that
  store empty, loads step N from the parent's store read-only and continues
  from there; `run.json` records `parent: {run, step}`, which is what lets a
  dashboard draw the child's line out of the parent's. From its first
  checkpoint on the fork resumes from its own store like any run. Also as
  `RAVEX_FORK_FROM` / `RAVEX_FORK_STEP`; without a step, the parent's newest.
  A step the parent does not hold stops the run and lists the ones it has.
  **The parent gives the weights and the optimizer's state, the child's
  script gives the hyperparameters** — learning rate, weight decay, and with
  a scheduler the child's own schedule evaluated at the fork step — because
  changing them from a point of another run is what a fork is for. With
  Moonclip the parent's step is pinned so retention cannot take it; with
  `torch_save` there is nothing to pin with and the log says so. Not yet with
  `sharded_checkpoints: per_rank`. The parent may keep training while a fork
  starts from it; with Moonclip the pin survives the parent's own saves.

- **`ravex.metrics.read` follows a fork back to its parent.** A fork's series
  begin with the parent's points up to the fork step - through the parent's
  own parents - and the answer says where the line changes hands
  (`history["parent"]`), which is where a chart draws the branch.
  `inherited=False` reads the run's own points only. A parent store that has
  moved is skipped with a warning.

- **`keep_hyperparameters` (`RAVEX_KEEP_HYPERPARAMETERS`).** A resume that
  keeps the script's hyperparameters — learning rate, weight decay, the shape
  of the schedule (a cosine's `T_max` included) — over the checkpoint's, while
  the weights, the optimizer's state and how far along the schedule the run
  is still come from the checkpoint. For a run restarted with parameters
  somebody changed, which is what the platform's "save" does; without it the
  new learning rate was read from the command line and then silently replaced
  by the old one. Forks do the same, always.

- **`RAVEX_OVERRIDE`**: settings chosen for one run, as JSON, applied last —
  over the decorator's arguments too, which otherwise win over every
  `RAVEX_*` variable. For whoever launches a run and changes, say,
  `checkpoint_every` on purpose; an unknown name raises.

- **A restore asked for by name fails loudly when the checkpoint does not
  fit.** With `fork_from` or `keep_hyperparameters`, a model the checkpoint has
  no state for — a different shape, usually because a parameter that changes
  the model was changed — stops the run with an error instead of training
  from scratch under the old run's history. An ordinary resume still falls
  back with a warning, as before.

- **`backend.known_steps()`**: every step a store holds, oldest first. It is
  what the error above lists, and what a dashboard draws as the points a run
  can be resumed or forked from.

- **A run can report to the platform while it trains (GPU-156).** With
  `metrics_endpoint` (and optionally `metrics_token`, sent as a bearer token
  and never written to `run.json`), the run document, its status, every
  metrics chunk and the list of checkpoints are posted to that backend from a
  thread of their own. The training loop never waits for the network. The
  chunks already on disk are the queue: a `.shipped` ledger beside them says
  which ones the backend confirmed, so a backend that was down gets the
  backlog when it answers, and chunks a dead process left unsent go first the
  next time a run opens the store. Without an endpoint nothing changes.

- **`ravex ship --storage STORE --endpoint URL`**: sends a backend what a
  store's runs never got to send, run document and final status included, and
  exits non-zero if some of it still did not arrive. For the case the item
  above leaves open: a run that *ends* while its backend is down keeps its
  chunks for "the next execution on this store", and a finished run never gets
  one — in the platform's first end-to-end test that left the backend with a
  run stuck at `running` and four fifths of its points missing. Closing still
  does not wait out a backend that is down; whoever outlives the run calls
  this until it succeeds, and a repeat sends nothing twice.

### Fixed

- **A run that raised is no longer recorded as `finished`.** `status.json`
  now says `failed`, or `interrupted` for Ctrl-C and a stop sent by whoever
  launched the run.
- On Windows, `status.json` could fail to update while something was reading
  it; the write now waits out the reader.

## 0.3.0 — 2026-09-22

### Added

- **`ravex.log_metrics`: a run records its metrics into its own store
  (GPU-147).** Scalars and histograms, called directly or as a decorator on a
  function that returns them, at Ravex's step or at one given explicitly.
  Nothing on the training thread waits for the GPU: device tensors are reduced
  where they live and read back by a writer thread. Ravex also records the
  learning rate, the time per step, the checkpoint duration, and GPU, CPU and
  RAM per machine without being asked. `ravex.metrics.read(path)` returns the
  run's history as one timeline across resumes, dropping what an execution
  logged after the checkpoint the next one resumed from. New options:
  `metrics`, `metrics_every`, `system_metrics_every`.

- **A run is a document in its own store (GPU-148).** `run.json` says what the
  run is - its id, the name a person gave it, when it started, the
  configuration it started with, credentials removed - and is written once,
  when the store is born, so a resume cannot change the id everything else
  quotes. `status.json` says where it got to - running, finished or failed,
  and at which step - and is overwritten at every checkpoint and at exit.
  `ravex.runs.describe(path)` reads both, `ravex.runs.discover(root)` lists the
  runs under a directory, and `ravex.runs.looks_alive` answers the question a
  dashboard actually asks, knowing that a killed process never gets to write
  that it stopped. New option: `name`.

- **Metrics reach the bucket while the run goes on (GPU-152).** A segment is
  written as chunks, one every `metrics_chunk_every` seconds (default 15), each
  a file written once; with `storage.type: s3` every chunk is queued on
  Moonclip's sync thread through its new `sync_prefix` as soon as it lands.
  `ravex.metrics.resolve(chunks)` resolves chunks fetched any other way, a
  bucket listing say, into the same timeline, and `ravex.metrics` loads without
  the Rust core. Uploading needs Moonclip 0.1.2.

### Fixed

- **A node that dies right after its round no longer strands the others
  (found on two continents, 2026-09-21).** The node that proposes a round's
  set now names itself only once every peer it names has taken its report.
  Before, on a RunPod pair (EU + US), node 0 decided round 3 over both nodes,
  applied it and died before node 1 had fetched its report. Nobody alive held
  that report, so node 1 could neither average the decided set nor rejoin,
  because the only other member was the dead one, and the run ended. Now the
  proposer waits for that delivery, within the round's budget, and stops
  waiting as soon as someone else has decided. If the delivery does not
  happen it leaves itself out, which costs one contribution for one round.
  Measured on the same pair, the whole decision including that wait takes
  0.1-0.4 s per round.

- **Nodes no longer end up holding two models when they disagree on who
  was in a round (GPU-140).** Every node used to close the outer round over
  the reports it had managed to fetch. That gives one model only while every
  node fetches the same set, and it takes little for them not to: a node
  killed after serving one peer and before the next, or a link that is slow
  in one direction between two nodes that are both alive. One node averaged
  {A, B}, the other {B}. From then on they applied the same pseudo-gradients
  to different parameters, both losses kept falling, and nothing raised.

  The round's set is now **decided on the rendezvous store**: the first node
  to finish gathering proposes what it holds, with an atomic `compare_set`,
  and every node applies exactly that set. A node with extra reports leaves
  them out. A node missing one gets it relayed by a node that holds it (the
  proposer always does). A node that cannot get it stops with
  `RoundSplitError` instead of averaging something else; relaunched, it
  rejoins as a new node. The cost is one store round trip per round, a few
  bytes. Nodes also stay up long enough to relay a report before they leave.
  A failed publish (a full disk, for instance) no longer makes a node skip
  the outer step its peers took.

- **A node that cannot stay on the run's model rejoins it instead of
  stopping (GPU-142).** A round now ends in one of two ways for every node:
  it applies exactly the set the store decided, or it leaves. Failures
  before the decision (computing the delta, serving a join, refreshing the
  peer set, the gather) no longer skip the outer step the others take: the
  node offers nothing and applies the others' average. When a node cannot
  apply the decided round, and it runs under `ravex rendezvous`, it declares
  its number gone, takes a new one and comes back in through the join. It
  gets the outer parameters and momentum every member holds, and the training
  script only sees a pause. Under torchrun, where a rank cannot change, it
  stops as before and torchrun restarts it. A number that declared itself
  gone no longer blocks joins while they wait for acknowledgements, and is
  no longer asked for reports. Decisions older than 64 rounds are removed
  from the store.

- **`audit_log` with `keep_last: 1` on the Moonclip backend records a
  fingerprint for every checkpoint (GPU-136).** An entry is written once the
  next save returns, and that next save's retention is what removes the
  snapshot. With `keep_last: 1` it always did, so every entry but the last
  had `fingerprint: null`, with no warning. The previous step is now
  fingerprinted at the start of each save, before Moonclip is handed the new
  one. It costs `describe()`: 0.7 ms for 300 tensors and 4 ms for 2000 on
  1.1 GiB, against 65-115 ms for the save. It is reported as its own
  `fingerprint` phase, and the wait for the previous writer it now absorbs
  stays under `backpressure`. Runs without the audit log do none of this.

- **`keep_last: 1` on the Moonclip backend kept the first checkpoint instead
  of the last (GPU-141).** The bug was in Moonclip's retention and is fixed in
  Moonclip; it needs the next Moonclip release. Until then, keep `keep_last`
  at 2 or more with the default backend.

- The two-machine kit and the elastic probe no longer call names ravex
  removed (`ravex._replication`, `ravex.activate`), and a test reads the kit
  to keep it that way (GPU-130).

## 0.2.0 — 2026-09-20

### Added

- **Nodes that start on their own: `ravex rendezvous` and `outer_rendezvous`
  (GPU-129).**

  The outer loop took its store — peer addresses, the job token, who is in the
  run — from `init_process_group`. So it needed torchrun, every node present at
  the start, and a store living inside node 0's torchrun agent. Two
  consequences had not been written down anywhere. The exchange reads peer
  addresses from that store on every fetch, so losing node 0's machine stopped
  every round, not only node 0's contribution; the two-machine session of
  2026-09-10 killed node 1 and never saw it. And the join of GPU-121 was
  reachable from its tests and from nothing a user could launch: a process
  started later has no rank for torchrun to give it.

  `ravex rendezvous --port 29400` now holds the store in a process of its own.
  It is torch's `TCPStore`, so everything built on the store is unchanged. A
  node given `outer_rendezvous: host:port` (or `RAVEX_RENDEZVOUS`) is plain
  `python train.py`, with no process group. It takes a number from a counter
  on the server that never hands one out twice. The first `outer_min_nodes`
  wait for each other and start the run with a seed round, as ranks did; every
  later number joins the run in progress. A node that crashes and comes back
  is a new node. `outer_job` keeps several runs apart on one server.

  Two things changed underneath. A member used to look for join announcements
  among a fixed sixteen ranks past the starting ones, which capped the joins a
  run could take over its whole life, restarts included, and cost one store
  round trip per rank at every boundary; with a rendezvous it looks exactly as
  far as the counter. And a node now picks the address it advertises by asking
  the routing table toward the rendezvous server first — on a RunPod pair that
  is the private interface, where the route toward a public address leaves by
  a bridge no other pod can reach.

  Tested as it has to be: separate processes with no `RANK` and no
  `MASTER_ADDR`; a third that arrives after the start and ends holding the same
  model, bit for bit; and node 0 exiting mid-run while the other two keep
  closing rounds.

  Not done, and said here first. The server has **no authentication** — whoever
  reaches its port can read the job token — so it belongs on a private network.
  It is still a single point, moved off a rented GPU, and restarting it loses
  the job's state. A run that has lost one of its starting nodes still cannot
  take a new one, because the lost node never acknowledges. And a machine that
  disappears **between publishing a round and the last peer fetching it**
  leaves the survivors having averaged different sets of contributions, which
  is two models a fixed distance apart for the rest of the run, silently — the
  same failure `adopt_outer_state` prevents, through a door the protocol does
  not close yet (GPU-140). A node that stops on its own waits for its peers to
  take its last round before it shuts its listener, so an announced preemption
  — SIGTERM, which is how a spot instance goes — is covered; a kernel panic or
  a cut cable is not. And a node is one process: FSDP inside a box under the
  outer loop is not part of this.

- **An audit trail of checkpoints: `audit_log: true` (GPU-93).**

  The question GPU-93 was opened on — *which checkpoint produced the model
  deployed six months ago, under which configuration* — had no answer: a
  checkpoint recorded its step and nothing that identified its content. With
  the option on, every durable checkpoint appends one line to `audit.jsonl` in
  its store: the step, when, a content fingerprint and its kind, a SHA-256 of
  the resolved configuration with credentials removed, the checkpoint's
  metadata, and the SHA-256 of the previous entry. `ravex audit
  verify|list|find` reads it.

  **The two backends fingerprint differently, and the entry says which.**
  `torch_save` hashes the `.pt` file — SHA-256 over every byte. Moonclip
  already hashes every tensor's raw bytes to decide what to skip, so its
  fingerprint is a SHA-256 over those per-tensor hashes with their names,
  dtypes and shapes, asked of Moonclip's `describe()` instead of a second
  pass over gigabytes,
  and **exactly as strong as xxHash3-128**, which is certain against
  corruption and is not proof against a collision crafted on purpose. The
  issue asked for "SHA256 of checkpoint"; recording a SHA-256 that is only as
  strong as the hash underneath it without saying so would have been the kind
  of compliance claim that fails the first person who checks it.

  **The chain is tamper-evident, and says what it cannot do.** An edited,
  removed or reordered line breaks the chain where it happens, and `verify`
  names the line. A file rewritten from scratch with a consistent chain
  verifies too, so `verify` prints the last `entry_sha256` to keep outside the
  store. GPG signing, also in the issue, is not built: a key on the training
  machine protects nothing from whoever controls that machine, and signing the
  file is one command for whoever holds a key that matters.

  **An entry is written when its checkpoint is durable, not when it is handed
  off.** Both backends wait for the previous write at the start of the next
  save, so a step's entry is written once the next save returns, or at
  shutdown after the backend closes; the hashing runs on its own thread. And
  `torch_save` hashes on its writer thread *before pruning*, because with
  `keep_last: 1` the file is gone the moment the next one lands.

  **Found by the first whole-run test, on Windows: reading Moonclip's manifest
  file cost checkpoints.** The first version read `manifest.json` directly,
  and Moonclip persists it by renaming a new version over it — from its writer,
  and from its merger when nothing is being saved. On Windows a rename over a
  file someone holds open fails, even when it was opened sharing delete, which
  was tried and measured: Moonclip reported *Access denied* and lost the
  checkpoint it was writing, five runs in five. So the hashes are asked of
  Moonclip itself through `describe()`, which waits for its own writer, and
  nothing in Ravex opens a Moonclip file. `describe()` reports `hash_raw` from
  Moonclip 0.1.1; with an older one the fingerprint is recorded as `null`, the
  kind as `unavailable`, and the log says why, once. The Moonclip test checks
  that every checkpoint is still in the store afterwards, not only that the
  entries look right. The collision itself is a Moonclip bug — any reader, an
  antivirus included, can trigger it — and is tracked on Moonclip's side.

  Not recorded: the loss, which Ravex never sees, and a dataset hash, which
  only the training script can compute. `restore exact state by hash` from the
  issue is `ravex audit find` for the step, and the ordinary resume from it.

- **A Ravex checkpoint can leave as a torch distributed checkpoint (GPU-90).**

  ```bash
  ravex export --storage ./checkpoints --out ./exported-dcp
  ```

  GPU-90 read other frameworks' checkpoints — DeepSpeed ZeRO and DCP, which is
  also what Megatron-core writes — and stopped there, so the issue's own
  example, *start in FSDP, resume in Megatron*, was covered in one direction.
  A Ravex store is a format only Ravex reads. This writes one checkpoint of it
  out as DCP, with `dcp.save(..., no_dist=True)`: one process, a directory, no
  process group.

  **How exact each half is depends on what was checkpointed, and the command
  prints which case it was.** A sharded model in `gather` layout exports
  exactly: weights and moments both keyed by parameter name, collected through
  `get_state_dict`, which is the form an FSDP or Megatron loader expects. A
  plain model exports its weights exactly and its optimizer *keyed by
  position*, because `optimizer.state_dict()` recorded it that way — and Ravex
  does not invent names for it, since assuming the optimizer lists
  `model.parameters()` in order would be right most of the time and put
  moments on the wrong parameters the rest, with every shape plausible. The
  DCP reader already recognises that case on the way back in and says so. A
  `per_rank` checkpoint is refused: one rank's store is one shard, meaningful
  only at the topology that wrote it.

  `--step` picks a checkpoint other than the latest, `--model` one model when
  there are several (the error lists them), and an output directory that
  already holds something is refused rather than written into — DCP would
  overwrite the metadata and leave the earlier export's files beside it.

  **The test goes all the way round**: train, export, and resume a fresh run
  from the export with `convert_foreign`, on the weights that were trained.
  Both backends' stores export; `tests/test_interop_export.py`.

- **A resumed Lightning run keeps its step budget and its epoch (GPU-71).**

  The same failure as GPU-70 below, in the other framework that owns its loop.
  `fit_loop` holds the epoch and batch progress that `current_epoch`,
  `global_step`, `max_epochs` and `max_steps` are read from, a fresh
  `Trainer` starts it at zero, and Ravex restoring everything else underneath
  did not change that. Measured on 2026-09-14 on Lightning 2.6.6: a 20-step run
  killed at step 10, with a checkpoint at step 8, trained 20 more steps on
  resume. With the loop restored it trains 12 and ends at epoch 5.

  `LightningAdapter` saves `fit_loop.state_dict()` and hands it back through
  `load_state_dict()` — the pair Lightning's own checkpoint connector writes
  under `"loops"` — so no loop counter is read by name, which is what the issue
  asked for: an adapter reading loop attributes that a minor release renames is
  worse than none. Declared range: Lightning 2.x under either import name,
  measured on 2.6.6; the framework CI job installs the newest release.

  **Where the restore lands is not luck.** Ravex resumes on a DataLoader's
  first `iter()`, and `fit_loop.run()` calls `setup_data()` — which iterates
  the loader once to build its fetcher — *before* `reset()`. So the loop state
  is loaded where Lightning's own resume loads it, and the `restarting` flag it
  sets is read by the `reset()` right after.

  The trainer is found through the `LightningModule` Ravex already tracks,
  which exposes it as `.trainer`, looking a few levels down for a strategy's
  wrapper. And Ravex warns once when a `ModelCheckpoint` callback is active,
  since that writes the model and the optimizer a second time.

  **Detection changed order.** `detect_framework()` asked about transformers
  before Lightning, so a Lightning run fine-tuning a model from the hub — which
  imports both — was detected as HuggingFace, found no `Trainer`, and would
  have resumed with Lightning's budget starting over. Lightning now wins:
  nothing imports Lightning on transformers' behalf, so the reverse mistake is
  not available. The `framework` recorded in such a run's checkpoint metadata
  changes from `huggingface` to `lightning` accordingly.

- **A resumed HuggingFace `Trainer` run keeps its step budget (GPU-70).**

  `Trainer.train()` builds a fresh `TrainerState` before the first batch and
  stops when `state.global_step` reaches `state.max_steps`. Ravex restored the
  model, the optimizer and the dataset position underneath it, and left that
  counter at zero — so a resumed run trained **its whole budget again** from
  the checkpoint. Measured on 2026-09-14: a 20-step run killed at step 10, with
  a checkpoint at step 8, trained 20 more steps on resume. 28 in total, a clean
  exit code, nothing in the log. The existing framework test asserted only that
  the total stayed under budget *plus* the crash point, which is exactly the
  room this needed to hide in.

  `HuggingFaceAdapter` is the first adapter to use the GPU-69 seam. It saves
  the parts of `TrainerState` that are the run's progress — `global_step`,
  `epoch`, `log_history`, `best_metric`, `best_global_step`,
  `best_model_checkpoint`, `total_flos`, `num_input_tokens_seen` — and puts
  them back at resume. With them the same run trains 12 and stops at 20.
  `max_steps`, `num_train_epochs` and the cadences are deliberately *not*
  restored: `Trainer` computes them from the arguments of the run doing the
  resuming, and overwriting them would make a changed `TrainingArguments`
  silently not apply.

  **Finding the `Trainer`** was the open question on the issue, because Ravex
  hooks PyTorch and holds no reference to one. It is found from the class: an
  instance of a Python class refers to its type, so asking the garbage
  collector who refers to `Trainer` and its subclasses returns the live
  instances. 18 ms against a 392-thousand-object heap with a 124M model in it,
  paid once per run. That also covers a `Trainer` built before the decorated
  function was called, which a patch on `Trainer.__init__` would have missed.
  With several, the one training a model Ravex tracks is chosen; if that still
  leaves more than one, nothing is saved and the log says so, because restoring
  one run's counter into another's loop is worse than restoring none. If
  `transformers.trainer` was never imported there is nothing to look for —
  that is a plain loop over a model from the hub.

  **What does not come back: `state.epoch`.** It is restored, and `Trainer`
  overwrites it at the next step from a variable local to its own loop that
  started at zero. After a resume it counts this process's epochs: the run
  stops at the right step, and logs and epoch-based evaluation see a number
  that is too small. Nothing outside `Trainer` can reach that variable.

  **The warning the module docstring promised now exists.** A `Trainer` with
  `save_strategy` other than `"no"` writes the model and the optimizer a second
  time for no extra safety; it is said once, when the `Trainer` is found.

  `integration/test_frameworks.py` gains a test with Ravex's `max_steps` off —
  the ordinary case, since nobody sets it when `num_train_epochs` already says
  how long to train — that SIGKILLs the run and requires the resume to train
  exactly what was left.

- **The preemption channel stops asking every rank every step, and announces a
  step instead (GPU-111).**

  The SIGTERM detection channel asked its question with a collective: an
  `all_reduce(MAX)` of one int32 on the isolated short-timeout group, once per
  `emergency_check_every` steps, which is every step by default. The agreement
  that produces is perfect — it is the same collective on every rank — and it
  is paid on every step of every run, including the overwhelming majority that
  are never preempted at all.

  **The measurement came first, and it reversed the premise this issue was
  opened on.** `bench/agreement_cost.py`, gloo on loopback:

  | ranks | `signal` (per-step) | `gather` on the store | `gather` collective | `store-check` |
  | -- | -- | -- | -- | -- |
  | 2 | 458 µs | 332 | 634 | 48 |
  | 4 | 376 µs | 982 | 1416 | 83 |
  | 8 | 773 µs | 3305 | 3097 | 162 |

  `signal` was already the *cheapest* arm of its family, not the most
  expensive: porting it to a store **gather** the way `all_ranks_agree` went
  would have been a 4x regression at 8 ranks, growing with the rank count. So
  what justifies the change is not the mean. It is the straggler: with 5 ms of
  skew on one rank, every other rank pays 5.8 ms for the collective and 92 µs
  for a store check, because a gather waits for the slowest on any medium and
  the absence of a key does not wait for anyone.

  **The alarm is a step number, not a bool.** A preempted rank writes one key
  saying *everybody saves at step R*, rounded up to a multiple of the cadence
  so it lands on a step the others look at. Ranks that read it three steps
  apart still act at the same one — which is the property the collective gave
  for free and is the only thing an asynchronous road has to earn back. An
  ordinary step is now a `check` on a key that is not there.

  **The collective did not go away, it moved to the one step where it is worth
  its cost.** At R it is what proves every rank arrived. A rank that never read
  the alarm never posts it, the others run out of `emergency_timeout` — seconds
  — and nobody saves. Without that proof a rank that missed the alarm would
  leave the others inside a *sharded* collective on the main process group,
  whose timeout is thirty minutes of billed and idle GPUs. A rank that reads
  the alarm after R has missed it and does not reschedule: a second announced
  round is a second disagreement.

  `tests/test_emergency_checkpoint.py` runs four ranks with one of them 5 ms
  late on every step, because a straggler is the normal case on this project's
  hardware. They agree on the same save step; the collective is posted **once**
  over twenty steps instead of twenty times; and a run nobody preempts posts
  **none**. The same plan with `emergency_transport: collectives` posts twenty,
  which is what says those counts are measuring the protocol and not the
  harness.

  `emergency_transport` (`auto`, `store`, `collectives`) is the knob, and the
  road back is kept for a job that would rather pay per step than have its
  preemption path depend on a key-value store.

  **The limit, named rather than discovered later.** The announced step is a
  step number, so it means the same thing on every rank only where a collective
  every step keeps the counters together — DDP and FSDP, which is also the only
  shape where this channel is on. A probe with no collective between steps, the
  shape `outer_loop: true` exists to produce, had one rank read the alarm five
  steps after the announced round. That topology has a larger problem than its
  transport and it is GPU-125.

- **A node can join a run that is already going (GPU-121, under GPU-113).**

  The other half of GPU-113's point 4. The death was proved; the arrival had
  never been made to happen, and the two are not symmetric. A departure is safe
  to notice late — the node that went away is missing from *everybody's* list of
  reports at once. An arrival noticed by one node and not another is two nodes
  applying different averages to the same parameters for the rest of the run,
  with the loss falling on both and nothing raising.

  So membership is now **a pure function of the round number**, in
  `ravex._dist.membership`. A joiner writes one key holding the round it will
  first contribute to; every member reads those keys at every boundary and
  computes the peer set for round R as "the base ranks, plus every joiner whose
  round is at most R". Two members reading the store at completely different
  moments still get the same set for the same round, which a plain lookup does
  not give. `_build_outer_loop` computed `range(world)` once, where a joiner
  could appear nowhere.

  **No source is elected**, which is what makes rank 0 being dead a non-event:
  every member writes its outer parameters down at the boundary while a join is
  pending, and the joiner takes them from whichever answers first. A member
  that is gone is a connection that fails and the next name in the list.

  **The state carries the outer momentum**, not only the parameters — the same
  defect GPU-110 found with Adam's moments, one floor up. A node arriving with
  an empty buffer applies a different update to the same gradient from its very
  first round. Found by `torch.equal` failing on the joiner, by far more than a
  last-place difference.

  **An acknowledgement is what turns the last race into a wasted deadline.** A
  joiner publishes nothing until every base member has recorded that it accepted
  the announcement; short of that it stays silent, every member closes the round
  without it, and they all close the *same* round. A known limit falls out of
  that and is named rather than worked around: a run that has already lost a
  member cannot take a new one, because the lost member never acknowledges.

  The wire greeting gains a `kind` field, so a node can serve two different
  things without a round number having to mean two things.

- **Ravex performs the elastic rebuild itself (GPU-110, under GPU-107).**

  `ravex._dist.elastic` stopped at the group and rendezvous layer, and said in
  its own docstring why: ravex is only ever handed an already-constructed
  model, so it had no factory to rebuild one from. `@ravex.train_loop` wraps
  the function the model is born inside, which *is* that factory, and the half
  that was missing is now `regroup()`.

  It captures the full model **and optimizer** state through the same
  `gather_sharded_state` the `sharded_checkpoints: gather` path already uses —
  one way to unshard state, not two — tears the group down, brings it up at the
  new world size, and loads the state into a freshly built model under the new
  mesh. The Adam moments travelling with the weights are what make it a
  continuation and not a restart from a good place, and the test now fails if
  they come back empty.

  A rank that is **joining** passes no model and needs nothing shipped to it
  out of band: the state reaches it in the broadcast that happens once the new
  group is up, which is why the order is capture, destroy, init, share,
  rebuild. `tests/test_dist_elastic_remesh.py` covers a real 2 → 3 change and
  no longer carries the `multiprocessing.Queue` it used to need.

  Two mistakes that are silent in torch now raise `RegroupError` instead:
  capturing after `destroy_process_group()` (which returns wrong bytes and
  surfaces much later as `narrow unexpectedly changed concrete size`), and
  broadcasting from a source that holds nothing (which would put every rank
  back on random weights with nothing failing).

  `elastic=True` on the decorator still raises: what is missing is no longer
  the rebuild but re-entry — your loop holds `model` and `optimizer` in its own
  locals, and a regroup returns new objects ravex cannot assign into your
  frame. The message it raises says so.

### Fixed

- **The first checkpoint of an audited run had no fingerprint of its own, and
  with `keep_last: 1` could end up with none at all (GPU-93).**

  The `torch_save` writer hashes each file between the rename and the prune,
  on purpose: the prune may delete the *previous* file, and with `keep_last: 1`
  the audit trail would otherwise go looking for a checkpoint that is no longer
  there. But it only did so once the cache it writes into existed, and that was
  created when the first audit entry was recorded — after the first save had
  already been written. So the first checkpoint of every audited run was never
  hashed by the writer.

  Its entry then fell back to hashing the file off disk, which is a race
  against the very next write's prune: won on an idle machine, which is why
  this went unseen, and lost on a loaded CI runner, where the entry was written
  as `fingerprint: null` with `fingerprint_kind: "unavailable"`. A compliance
  record that cannot say what was written is the one thing this feature exists
  to prevent.

  The cache is now armed from `audit_log` when the backend is built, before any
  save. A run with the audit trail off still hashes nothing.

- **A peer that is behind is waited for until the round's deadline, not for 30
  seconds (GPU-120, under GPU-113).**

  Found on two RunPod boxes, EU and US, on 2026-09-15 — the first real round
  between continents. The American node spent 56 s in its first round; the
  European one waited exactly 30 s for that report, closed round 1 without it
  (*"closed without rank(s) 1"*), and the American node then found the European
  report published and averaged it in. From that round the two held two
  different models a fixed distance apart, and every later round closed "over 2
  node(s)" as if nothing had happened.

  The cause is `_recv_exactly`. The greeting's answer is held back until the
  peer has the round, so that call is where a node ahead waits for one behind
  — and every `recv` had a 30-second ceiling that *raised*, which `fetch` read
  as "no report". A slice running out now means only "look at the deadline and
  read again", and the limit is `outer_deadline` again: the number a user sets
  for exactly this question. The slice is a module constant, `RECV_SLICE`, so a
  test can shorten it — the new one sets it to 0.2 s against a peer one second
  late, and without the fix it fails with the message seen on the boxes.

  Still true, and not fixed here: a deadline that falls between A's report
  reaching B and B's not reaching A produces the same asymmetry. It can now
  only happen at `outer_deadline`, not at 30 s.

- **An elastic regroup crashed on an image without NumPy, after the transfer
  had already been paid for (GPU-126).**

  `_all_gather_object` exists because `dist.all_gather_object` decodes what it
  moved with `tensor.numpy().tobytes()`, so where that conversion is
  unavailable every object collective raises *"Numpy is not available"* —
  after the wire work is done, which makes it a crash rather than something a
  caller could fall back from. Ravex depends on PyYAML and nothing else and
  torch itself does not require NumPy, so that install is a configuration this
  project has to keep working.

  `broadcast_object_list` decodes exactly the same way, and
  `elastic.share_captured` went on calling it directly — the one raw object
  collective left in the package. The line it fails on is the worst one it
  could be: the broadcast that hands every rank the captured state **after an
  elastic regroup**. The bytes had crossed and what came back was an exception
  instead of a model. Found by the CI job that installs no NumPy on purpose.

  `collectives._broadcast_object` replaces it, on the pattern of its sibling:
  torch's road where NumPy is reachable, and otherwise the same two broadcasts
  in the same order and with the same dtypes — a `long` holding the payload's
  length, then the payload as `uint8`, plain pickle because that is what
  `_object_to_tensor` writes.

  **Wire compatibility is load-bearing, not tidiness.** NumPy is a property of
  the process, not of the job, so one job can hold a rank on torch's road and a
  rank on this one. `TestTheObjectBroadcastOnTwoRanks` runs both mixed
  directions — torch encoding against the replacement's decoder, and the
  reverse, which is the half the gather's own tests never covered.

- **The preemption channel was wider than the thing it protects, and made
  independent nodes wait for each other (GPU-125, under GPU-113).**

  `emergency_group` was a `new_group()` with no `ranks=` — one group over
  every rank of the job — and the detection round is posted on it once per
  step. What that group has to cover is the save it coordinates, and the save
  is collective on the **model's** group: `get_state_dict` is handed no
  `process_group`, so what it posts is what FSDP built. The ranks that must
  enter it together are the ranks holding shards of the same model.

  On a job whose sharding stays on a machine, every rank on every *other*
  machine was in a per-step collective it had no stake in. That is a tax
  anywhere, and on the configuration GPU-113 describes — a 1B model with FSDP
  inside each node and the outer loop between them — it is not a tax but a
  contradiction: `outer_inner_steps: 500` means each node trains alone for 500
  steps, and this channel made them wait for each other 500 times. Both of its
  own predicates were satisfied there (`has_sharded_models()` is a question
  about FSDP and knows nothing about the outer loop), so nothing had to be
  misconfigured to reach it.

  The channel is now one group **per machine** when the sharding stays on a
  machine, and one group over the job when the sharding crosses one — where
  the wide group was never the defect and is still the right answer.

  **Which ranks share a machine is settled with a gather on the training
  group, not on the store**, and the reason is the one this release's other
  change is built around from the opposite direction: `new_group` is
  collective, so a rank that reached a different verdict from its peers would
  not disagree with them, it would hang them. A store round answers `None` to
  whoever runs out of deadline first, and two ranks can come out of one
  holding different partitions. It is posted once, immediately before a
  `new_group` that is collective anyway.

  The test runs two simulated machines and has one of them walk away, which is
  what a node doing its own inner steps looks like from the other. Confined to
  a machine, the detection round completes in milliseconds; the same scenario
  on one group over the job waits out the group's whole timeout — kept as a
  negative control, because without it the first assertion proves nothing.

- **A loop with no `DataLoader` never closed an outer round, and said nothing
  about it (GPU-123).**

  A round that is over is flagged inside the `optimizer.step()` hook and closed
  at the next batch boundary — deliberately, because closing it in the hook
  would write the averaged parameters into the model underneath an optimizer
  that has not finished its step, after however many minutes of network it took
  to fetch them. That boundary comes from the `DataLoader` iterator Ravex
  wraps.

  A training loop over tensors that are already batched has no such iterator,
  so the flag went up on the first completed round and stayed up: no round ever
  closed, no delta was ever exchanged, and every node trained its own model for
  the whole run. There was no warning, no error, and not one `Outer round` line
  in the log — the run looked exactly like a healthy one. The checkpoint path
  has had a fallback for this case since it existed; the round never did.

  Two changes. `ravex.batch_boundary()` is now public: a loop without a
  dataloader calls it at the top of each iteration and hands over the moment
  explicitly. And when nothing does, the runtime says which call is missing —
  once, naming what the silence costs — a couple of optimizer steps after the
  first round comes due.

  A loop that hands the boundary over gets its **checkpoints** there too,
  instead of through the mid-step fallback and its learning rate one
  `scheduler.step()` stale.

  `tests/test_outer_train_loop.py` had been calling the internal hook by hand
  since it was written, with a comment saying why — which is the shape of this
  defect exactly: the test compensated for something a user cannot.

- **The outer loop runs on a GPU (GPU-124).** It never had.

  With the model on CUDA, `outer_loop: true` raised before the seed round —
  *"tensor '0.weight' is on device 'cuda'; move it to CPU first — Moonclip
  reads host memory directly"* — and Ravex, having said correctly that this is
  "not a degraded mode, it is a different run", carried on training locally.
  Two boxes, two models, no failure.

  `OuterLoop` already took a `device`, and `snapshot` already documented why it
  exists; `_build_outer_loop` simply never passed one, so the outer state was
  born wherever the model was. It is now on the host always — not a preference:
  a report *is* a moonclip snapshot, so an outer state in VRAM cannot be
  published at all. Two fewer copies of the parameters in VRAM come with it,
  which is what that docstring was already promising.

  Every test and bench here is on CPU, where `device=None` and `device="cpu"`
  are the same thing, which is why nothing caught it. Proven on two rented
  Blackwell boxes on 2026-09-10: four rounds closed over two machines with the
  model on CUDA, 0.78–0.85 s of network each — indistinguishable from the same
  run on CPU, so the host-device transfer costs nothing measurable.

- **A round is over the same parameters, not the same parameter *order*
  (GPU-122).** On any model bigger than a toy, every outer round was abandoned.

  `combine` compared `list(delta)` against `list(delta)`, so two contributions
  covering exactly the same parameters were rejected for disagreeing about
  their order — and they normally do. A node's own delta is built by
  `pseudo_gradient` in `named_parameters()` order and never round-trips;
  a peer's has been written to a moonclip store and read back, and arrives in
  the store's order. On the two-layer model every test and every loopback run
  used, the two coincide. On a 48-layer one they do not, and then the check
  raised every round, `_close_outer_round` caught it, `abandon_round` advanced
  the counter, and **every node trained alone for the rest of the run** — loss
  falling, nothing failing, one warning per round the only sign.

  The check still earns its place, so it now asks the question it meant to ask:
  membership of the set, with the offending parameter names in the message
  rather than only the node's.

  Found by the two-machine bench being written for GPU-120, before any machine
  was rented.

### Changed

- **The Moonclip floor is `moonclip>=0.1.1`.**

  This release uses two things that version is the first to have: `describe()`
  reporting `hash_raw`, which is what the audit trail fingerprints a checkpoint
  with, and a manifest persist that on Windows no longer costs the checkpoint
  being written (GPU-128). Below the floor the audit trail records `null` where
  the fingerprint belongs, so the requirement is declared rather than left to
  be discovered one checkpoint at a time.

- **One report directory per round, and the publish lock is gone (GPU-119).**

  A publish used to wait for a peer's in-flight fetch. One store held every
  round, moonclip renames its manifest into place, and on Windows a rename onto
  a file another handle holds fails — so writing round N+1 while serving round
  N had to be serialised. The lock was correct; what it cost had been argued
  from loopback, where a fetch lasts milliseconds.

  Measured, it cost more than the issue that filed it thought — because that
  number was taken at two nodes, and `_serve` held the lock across the whole
  send, so **two peers fetching from one node were serialised against each
  other**. That cannot show at two nodes, where there is only ever one fetcher.
  Three nodes, 7 MB/s, 200 ms round trip:

  | arm | publish, was | of which lock | publish, is | lock, is |
  | --- | --- | --- | --- | --- |
  | both at 7 MB/s | 2.49 s | **2.40 s** | 0.13 s | **0.00 s** |
  | one node slower | 1.07 s | 0.98 s | 0.10 s | 0.00 s |

  Each round now goes into its own directory, marked complete by a file written
  last. What is served is never what is being written, so a send takes no lock
  at all; retention deletes whole directories and skips whatever is on a socket
  right now, which is the one race a lock still had to cover. Publish and
  network together went from 7.66 s to 5.20 s per round at three nodes. A
  two-node round does not change — there the link is the bound either way, and
  the seconds the lock hid show up as an honest wait on the peer instead.

  It costs nothing on the wire: the single store kept three rounds and the
  transport's skip list is what held the transfer to the newest one, so a
  directory per round sends the same single snapshot with nothing to negotiate.
  Measured at 7.4 MB per round either way, plus 3 ms for the extra manager.

  `publish_wait_seconds` stays in the round report and now measures whatever a
  publish spent *not* writing — near zero, and a sentinel for the day something
  serialises a publish against a reader again.

- **The outer average is assembled in a canonical order (GPU-121).**

  `combine` sorted nothing, so each node summed "mine first, then the peers that
  answered" — a different order on every node for the same set. Floating-point
  addition is not associative, so the averages differed in the last places, and
  the difference is *applied to the parameters* rather than cancelling: it
  accumulates round after round. The invariant the whole outer loop rests on
  could therefore only be checked with a tolerance somebody had to guess.
  Sorting by node name costs nothing at these lengths and makes "every node
  holds one model" provable with `torch.equal`.

- **`agree_on_step` asks the store, not the collectives (GPU-111).**

  The second of the two gathers in that family to move, after
  `all_ranks_agree`. Same question, same answer, and the same difference in the
  same direction: a rank that never votes ends the call with its number in the
  log, where the collective ended it by timing out the whole group.

  Silence collapses the answer to `NOTHING_TO_RESUME` rather than to the
  minimum of whoever replied — a rank left out of that minimum would restore a
  different moment in training than the others, which is the one outcome this
  function exists to prevent. It is the same vote a rank with an empty store
  already casts, so it lands in a branch `_resume.py` already had.

  Not here for the microseconds: this one is asked once per resume.

## 0.1.0 — 2026-09-07

### Added

- **A round says where its seconds went, and `bench/round_link_cost.py`
  measures them on a link that is slow on purpose (GPU-117, under GPU-113).**

  Everything the outer loop is built out of had only ever run on loopback,
  where the network is free: every round printed `took 0.0s`, so the number the
  whole architecture is chosen around had never been observed. The round report
  now carries `delta_seconds`, `publish_seconds`, `publish_wait_seconds`,
  `gather_seconds`, `gather_wait_seconds` and `apply_seconds`, and the runtime
  logs the split rather than a total. The two waits are what a total cannot
  tell apart: a round that took minutes is a link to pay for, a peer to stop
  waiting for, or a lock to stop holding.

  The bench puts a fixed-rate, fixed-latency TCP relay in front of each node's
  listener — no `tc`, no privileges, runnable anywhere — and walks the bands.
  At 7 MB/s and 200 ms of round trip, on a 15.8 MB report:

  - **The transport gets 76% of the link.** 2.26 s of bytes, 2.97 s of round,
    the rest decode and store. Extrapolated, a 1B model's bf16 delta is about
    **375 s per round**, against the 429 s per *step* GPU-113 computed for
    synchronous training. The premise holds and the saving really is H.
  - **The rendezvous is not the problem.** A node twice as slow costs its peer
    0.08–0.19 s of extra waiting, not the 0.3 s their compute differs by: the
    slow node also starts earlier, so a constant speed difference is absorbed
    within a round. Under every arm there is a 0.31 s floor, which is the dial
    and the round trip, and it does not grow with the link.
  - **The publish lock is the problem**, and the comment claiming it was close
    to free was written from loopback timings. With both nodes on one link it
    is never contended. Throttle one node only and its publish blocks
    **2.2–2.3 s** waiting for a peer's fetch to drain, against a round whose
    own transfer is 0.30 s. Recorded on `DeltaExchange._io_lock`, and filed.
  - **The deadline bounds a slow transfer, not just an absent peer**, which is
    a case it had never been shown. Cut at 0.85 s of a 1 s deadline having
    moved 3 of 15.8 MB, both nodes closed the round over themselves alone and
    carried on; the next round came back to two nodes and re-sent the abandoned
    snapshot as well as the new one. A cut fetch costs a resend, not a run.

- **`bench/outer_convergence.py`: what H and `save_dtype` cost the loss
  (GPU-118, under GPU-113).**

  `bench/outer_loop.py` answers "does the mechanism work" on a four-feature
  regression, which converges whatever you do to it and so cannot tell H=20
  from H=500. This is the same outer loop on a byte-level transformer over this
  repository's own prose, with contiguous shards so the nodes really do see
  different data, at equal tokens seen, against single-node baselines. The
  quantization arms go through moonclip rather than through `.to(bfloat16)`,
  so what is measured is what crosses the wire, per-tensor float8 scales
  included; there is an error-feedback arm because quantization error is not
  independent between rounds.

  Held-out loss, 2 nodes, 2048 local steps each, against 1.55 for one node
  given the same wall clock and 1.38 for one node given the same *tokens*:

  | H | none | bf16 | fp8 | fp8+ef |
  | --- | --- | --- | --- | --- |
  | 1 | 2.69 | — | — | — |
  | 8 | 1.51 | 1.51 | 1.52 | 1.49 |
  | 64 | **1.45** | 1.45 | **1.44** | 1.44 |
  | 512 | 1.78 | 1.78 | 1.78 | 1.78 |

  - **The cast costs nothing measurable, at any H.** Every dtype column is
    within ±0.005 of `none` — less than the spread between neighbouring arms —
    and fp8 lands marginally *ahead* at H=64, which is how you know it is
    noise. So the 2.56x of bf16 and the 4.84x of fp8 are available. The
    specific worry does not show either: quantization error is not independent
    between rounds, and at H=8 there are 256 rounds to accumulate over with the
    column still flat. **Error feedback is not needed at these sizes.**
  - **H has an optimum with both sides real**, but the H axis and the
    round-count axis are the same axis at equal tokens seen — H=512 is four
    exchanges in the whole run, so what degraded is *few rounds*, not large H.
    The ceiling this can honestly report is on rounds.
  - **H=1 is the worst arm, not the safest.** An outer step per inner step
    compounds a Nesterov buffer at `outer_lr=0.7` two thousand times and
    overwrites the inner optimizer each time. There is no small-H limit where
    this degrades gracefully into ordinary data parallelism, which is the
    natural assumption and is false.

- **`outer_loop`: training across the internet, reached from `@ravex.train_loop`
  (GPU-116, under GPU-113).**

  The outer loop and its transport were only reachable from a test. Now
  `outer_loop: true` — in `ravex.yaml`, the environment, or the decorator —
  wires them into the runtime, and a training function that mentions neither
  rounds nor deltas nor peers trains with its peers. Proved on two processes
  under a real rendezvous, ending with bit-identical models. Documented in
  `docs/configuration.md`.

  **It never turns itself on.** The rest of Ravex activates by itself because
  the worst it does is write a checkpoint; this changes what the run *trains*.
  An inherited config switching it on quietly would be a run doing something
  other than what its own code says.

  A round is flagged inside `optimizer.step()` and closed at the batch
  boundary, the same discipline `checkpoint_every` already follows and for a
  stronger version of the same reason: closing one where it is noticed would
  write outer parameters into a model mid-step, after spending minutes of
  network inside the optimizer.

  **Two defects the wiring exposed, both silent, both found by two processes
  disagreeing about a model.**

  *The outer parameters have to be adopted, not snapshotted.* A round applies
  the same averaged pseudo-gradient to whatever outer state each node holds, so
  a difference in the *starting* state is never touched again — it is a
  constant added to one node's model for the whole run, while the loss falls
  and every round closes over everybody. It arose because the loop is built at
  the first step that has a model, which is after that step moved the weights
  with each node's own data: measured at 0.044 per parameter sum, unchanged by
  any round after. There is now a seed round in which one node's parameters are
  taken as the truth and the others adopt them — the same call a node joining a
  run in progress needs.

  *A failed round has to advance the round number anyway.* A node whose
  exchange failed stayed on its number while the peers moved on, so from then
  on it asked for rounds they had retired while they asked for one it never
  reached: both running, both logging closed rounds, permanently invisible to
  each other. One failed publish was enough. A round is defined by the local
  training that filled it, not by whether the network agreed about it.

  That failed publish was itself real: on Windows, serving a peer while writing
  the next round raced moonclip's manifest rename and returned "access denied".
  Writing and serving this node's store now exclude each other.

- **The round exchange: everyone's delta collected with a deadline instead of a
  collective (GPU-115, under GPU-113).**

  What makes "a node dies and the training does not stop" true rather than
  arranged. Every node serves its own round report and pulls everyone else's,
  each fetch on its own socket with its own deadline. A collective — on any
  medium — needs every participant to arrive and turns one absent node into a
  group-wide failure; here an absent node is one connection that does not
  answer, the other fetches are untouched, and the round closes with whoever
  replied. Proved on real sockets, with a process that stops mid-run and
  survivors that keep converging and stay bit-identical to each other.

  **A report is a moonclip snapshot**, moved by the same Rust framing the
  replication ring uses, manifest and skip list included — measured: after the
  first round only the new snapshot crosses the link, not the accumulated
  store. The first version of this shipped a hand-rolled wire format, which was
  a second way to write tensors down next to the one the project already owns.
  What using the real one actually buys was not what was expected: **zstd on a
  float delta is 1.08x and worth nothing**, while `save_dtype` is 2.56x at bf16
  and 4.84x at fp8 — GPU-113's quantised round already built, as a constructor
  argument.

  **A deadline needs `SO_RCVTIMEO`, not `settimeout`.** `settimeout` makes the
  descriptor non-blocking with the timeout enforced in Python, and the
  descriptor is then handed to Rust, where the first read returns "would block"
  — measured at 0.00s having moved nothing, against 1.50s for a 1.5s kernel
  bound. `RingLink` answers this with `settimeout(None)`, which means **the
  replication transport has no deadline at all** once bytes start moving. That
  was tolerable there and is not here.

  Two defects the tests found, both silent. A node that finished its last round
  and shut its listener **took its report with it**: the peer still fetching it
  closed that round with one contributor fewer, and the two models ended the
  run different in the fifth decimal — so leaving is now an event the protocol
  carries, bounded by a linger. And a node advertising its own hostname cost
  **16.1 seconds** per dial on a box with virtual interfaces, which for a round
  with a deadline is the round; the address is now resolved by the routing
  table, or configured through `RAVEX_EXCHANGE_ADDRESS` — required whenever the
  nodes are not on one network, because behind NAT nothing a process can ask
  its own kernel returns the address a peer dials.

- **An outer loop: many local steps, then one exchange of parameter deltas
  (GPU-114, under GPU-113).**

  The first piece of training *over the internet* rather than inside a
  datacenter. The link between two rented boxes on different continents
  carries 7 MB/s, measured and reproduced nine days apart, and on that link an
  all-reduce of a one-billion-parameter model's gradients costs **429 seconds
  per step**. Synchronous data parallelism is not slow there, it is out of the
  question.

  So each node trains locally for H steps with its own optimizer, and then the
  nodes exchange the *difference* between the parameters they started the
  round with and the ones they hold now. That difference is signed to point
  the way a gradient points, and an outer optimizer — Nesterov, momentum 0.9 —
  takes one step on the average of everybody's. The bytes per round are
  unchanged; they are paid once per H steps instead of every step.

  `ravex._dist.outer` imports no `torch.distributed` at all: it takes a list of
  contributions and says what to do about them, so every rule in it is provable
  in one process. Who collects them, with what deadline, and what to do about
  a node that never answered, is the transport's business and is not written
  yet.

  **Two things it buys immediately, and both are properties of one line.** A
  node that dies during a round is simply not in the list, and the round closes
  over the rest — there is no collective to hang in. A node that runs five
  times slower reports fewer steps rather than holding anyone back, because the
  round can close on the clock instead of on a count.

  **How contributions are averaged was decided by measurement, and the first
  measurement was blind.** A delta is already proportional to the work behind
  it, so weighting *again* by step count counts a fast node twice. On a bench
  where every node draws from the same distribution, that argument is
  untestable — over-weighting a node biases the average toward data that says
  what everyone else's says — and `step_weighted` duly came out slightly
  *ahead* of the plain mean. Give each node its own target and the order
  reverses: `step_weighted` is **45% worse** (2.92 against 2.01), and worse
  than ignoring heterogeneity entirely. The default is the plain mean, all
  three modes stay selectable, and `bench/outer_loop.py --skew-data` is the arm
  that can tell them apart.

  The outer momentum is what separates this from parameter averaging, and it
  pays: 0.0143 against 0.0466 without it, on the same run.

- **Coordinated emergency checkpoint on SIGTERM, for sharded models split
  across more than one machine (GPU-92).**

  A preempted spot instance gets SIGTERM ~10s before it is killed. For a
  plain-replicated (DDP) job that was already enough: rank 0 holds the whole
  state and writes it without needing anything from anyone. For
  `sharded_checkpoints: per_rank`, it was not — extracting even one rank's own
  shard goes through PyTorch's own `get_state_dict`, which is collective even
  when nothing is gathered across ranks, so a lone preempted rank could not
  produce a checkpoint by itself. Until now the SIGTERM handler simply skipped
  the final checkpoint for every sharded job, unconditionally.

  This adds a minimal coordination channel: the rank that catches SIGTERM
  raises a flag; every rank checks for it at the same cadence
  (`emergency_check_every`, default every step); if any rank has it set, every
  rank enters the same collective save together, on the process group they
  were already going to use. Detection runs on its own short-timeout group,
  isolated from the one carrying gradient synchronization, so a stuck
  detection round fails in seconds rather than however long the training
  job's own process group is configured to wait. See
  `ravex._dist.collectives.emergency_group` / `emergency_signalled`, and
  `RavexRuntime._check_emergency_signal`.

  **Read this before relying on it.** The local handoff alone — no network,
  just copying state off the GPU and handing it to the backend — has been
  measured at 10.6s on 8× RTX 5060 Ti, against a SIGTERM budget of roughly
  10s. That number alone consumes essentially the whole budget before this
  channel's own cost. **This is a best-effort attempt that will often not
  complete, not a guarantee that spot training under FSDP is now reliable.**
  It exists because a save that sometimes lands is worth more than one that
  never does, not because the numbers were made to work.

  The channel is deliberately narrow — it says "save now" and nothing else;
  no rank ever waits for a new node or tears down its process group because
  of it. It is the minimal building block GPU-94 (elastic torchrun) will
  need to generalize for broader multi-rank coordination; it is not a
  substitute for that work; do not duplicate this pattern there.

  New checkpoints written this way carry `emergency: true` in their metadata,
  for recovery analysis — nothing reads it back to make a resume decision.

  Config: `emergency_coordination`, `emergency_check_every`,
  `emergency_timeout`. See
  [Emergency checkpoint on preemption](docs/configuration.md#emergency-checkpoint-on-preemption-sharded-models).

- **The framework adapter seam is connected to the runtime (GPU-69).**

  `FrameworkAdapter` has declared three methods since the adapters were written
  — `should_intercept_step`, `collect_extra_state`, `restore_extra_state` — and
  nothing called any of them. `get_adapter()` had no caller anywhere in the
  package; the only thing the runtime ever did with a detected framework was
  write its name into the checkpoint's metadata. Three signatures and an
  intention.

  They have call points now. `should_intercept_step` is asked once, at
  activation, and its answer is a bool the step hook reads — `on_step` is the
  hottest path Ravex has and a dispatch through an adapter does not belong in
  it. `collect_extra_state` runs inside `checkpoint()`, right after the state
  is collected, and what it returns is written under `extra` — its own key,
  because `models`, `sharded` and `rng` have formats this project's readers
  understand and a framework's own bookkeeping is opaque to everything except
  the adapter that produced it. `restore_extra_state` runs on the way out of a
  resume, once the model, the optimizer, the schedulers and the dataset
  position are back.

  Asking at activation is worth something the autoloader could not have given.
  Detection reads `sys.modules`, and the decorator (GPU-108, above) runs when
  the training function is called — with transformers, or Lightning, or
  DeepSpeed already imported by the script above it. The `.pth` asked the same
  question at interpreter startup, before the script had imported anything, and
  the honest answer then was always "vanilla".

  **The failure modes are the design.** Collection runs on the training thread
  inside the same window as the sharded collective, so an adapter that raises
  there would have taken the weights with it — and on a sharded run it would
  have taken them on one rank while the other seven wrote theirs, which is
  worse than losing the checkpoint. Every one of the three is wrapped: the
  exception is logged, the framework's contribution is treated as absent, and
  the checkpoint, the resume or the run carries on. A `should_intercept_step`
  that cannot answer counts steps, because the alternative is a run that trains
  for hours, writes nothing, and looks fine until it is preempted.

  Reading back: a checkpoint with no `extra` resumes exactly as it always did,
  and one carrying state written under a different framework is skipped with a
  warning that names both — handing Lightning's loop counters to a HuggingFace
  adapter is a crash at best, and ignoring them silently is a resume that lost
  half its state without saying so.

  **No adapter overrides any of the three yet**, and that is what this entry
  is: wiring, with `tests/test_adapter_seam.py` holding it to the contract
  above. `Trainer.state` and Lightning's loop counters are the behaviour it was
  built for and they come next. What has *not* been decided is DeepSpeed:
  `detect_framework()` recognizes it, `_ADAPTERS` has no entry for it, and ZeRO
  state does not pass through the optimizer hooks Ravex installs at all — a
  gap to close or a limit to declare, but not one this seam settles.

### Fixed

- **A training function that returned wrote a final checkpoint with no weights
  and no optimizer, and it became the newest one (GPU-127).**

  ```
  step 8  models: ['model_fa854b7d494c'] optimizers: ['optim_387fc24fb62f']
  step 10 models: []                     optimizers: []
  ```

  Ten steps of a plain loop, `checkpoint_every=4`, and the function returns.
  The periodic checkpoint at step 8 was whole. The final one at step 10 was
  empty, and the log said `Checkpoint at step 10 handed off`. The next run
  resumed from it: step 10, initial weights, one warning about a model that
  "keeps its initial weights". Under a `max_steps` budget the run then
  considers the training done and never trains again.

  **Why.** The registry holds every model, optimizer, scheduler, scaler and
  dataloader weakly, and has to: `nn.Module.__init__` is patched, so every
  module ever built is noted, and a model the script throws away must not
  stay alive because Ravex once saw it. Since GPU-108 the final checkpoint is
  written by the decorator's `finally` — and a function that *returned* has
  released its locals before that line runs. Nothing was alive to save. A
  SIGKILL never saw this (it resumes from the last periodic checkpoint), and
  neither did an exception escaping the function (the traceback keeps the
  frame alive). The ordinary ending did.

  **The fix is a bounded exception to the weak registry, not the end of it.**
  At the first step and at every checkpoint the runtime pins exactly what is
  alive at that moment, replacing the previous pin, and lets go at shutdown
  after the final checkpoint. A model discarded mid-run is released at the
  next checkpoint; nothing outlives the run, and a test holds that. A run
  shorter than one cadence is pinned from its first step, so it still saves on
  the way out. And if a final checkpoint would still find nothing alive it is
  not written: the last periodic one stays the one a resume uses, and the log
  says so.

  Found while writing GPU-70, whose in-process test resumed from the empty
  checkpoint and looked like an adapter that restored nothing.

- **With `outer_save_dtype` set, no two nodes took the same outer step
  (GPU-118).**

  A cast report is what the *peers* read, and a node was averaging the delta it
  had computed instead — so every node combined a different set from the same
  round. That is not a rounding detail: an outer step applies the same averaged
  pseudo-gradient to whatever outer parameters a node holds, so a difference
  between them is never touched again by anything. The nodes part by a
  quantization error per round, forever, and from the outside the run looks
  healthy — the loss falls and every round closes over everybody. It is the
  same failure the seed round of GPU-116 exists to prevent, arriving through
  another door.

  `DeltaExchange.as_published` now reads back what was written whenever
  `save_dtype` is set, so a node averages its own report in the form its peers
  will see. Without a cast it is the identity and costs nothing. Two nodes over
  real sockets at `save_dtype="bf16"` now end four rounds bit-identical; the
  test fails without the fix.

  **The same mistake was a floor lower, in the seed round**, and turning the
  default on is what surfaced it: the peers adopt what came down the wire,
  which under a cast is not what the source wrote, so the one node that did not
  go through the wire started a quantization away from everyone else — from the
  first instant, never touched again. That is the exact failure
  `adopt_outer_state` exists to prevent, reintroduced by the setting that
  shrinks the round. The source now adopts its own published state too. Found
  by the end-to-end test, which is the only place it could be found: nothing
  raises, and the run trains.

  What the defect was worth, measured (`bench/outer_convergence.py`, H=64,
  fp8): loss 1.4100 against 1.4104 with the fix — indistinguishable, and both
  perfectly healthy models. The spread between the two nodes' parameters:
  **3.4e-02** against **0**. Nothing about the loss, the round reports or the
  models themselves says the nodes have stopped training one model; only the
  invariant does, which is why the tests use `torch.equal` and not `allclose`.

- **A replication round over the collectives crashed on an install without
  NumPy.**

  `RuntimeError: Numpy is not available`, from `exchange_stores` — twice: once
  reading a peer's manifest, once handing each received chunk to the store
  writer. Torch does not require NumPy and Ravex depends on PyYAML and nothing
  else, so an image with neither is a configuration to keep working, and CI's
  is one. Both raised *after* the bytes had already crossed the wire, which
  makes it a crash rather than something a caller can fall back from — the same
  reason `_all_gather_object` replaced torch's object collectives.

  The fix is not a NumPy-free spelling of the same conversion but the absence
  of a conversion: `_wire_buffer` receives into a `bytearray` and hands the
  same allocation to torch as a tensor and to the writer as a buffer. No
  NumPy, and no copy either — where `bytes(tensor.tolist())`, which is what
  `collectives` had to use, builds a Python list per megabyte. A test runs both
  roads with `tensor.numpy()` taken away and asserts they still leave the same
  replica; it fails without the fix, with CI's error.

- **Every transformer got a warning about a buffer that cannot drift.**

  `float_buffers` reported all floating-point buffers, and a causal attention
  mask is one — registered non-persistently, identical on every node by
  construction, and named in a warning about parameters drifting apart. Only
  buffers a checkpoint carries are reported now, which is the module's own way
  of separating state from derived state. A warning that cries wolf on the
  usual case is worse than no warning at all.

- **`@ravex.train_loop(storage={"path": ...})` crashed several frames from the
  mistake.**

  `storage` is the one option whose value is a *section* rather than a scalar,
  and the decorator applied every override with a bare `setattr` — so the dict
  replaced the `StorageConfig` dataclass and the failure surfaced later as
  `AttributeError: 'dict' object has no attribute 'path'` from inside
  `_normalize`, naming neither the option nor the decorator. A mapping is the
  obvious thing to reach for, because it is exactly how `ravex.yaml` spells
  that section.

  Both ways in now go through one function, `RavexConfig.apply_storage`, which
  accepts a mapping or a `StorageConfig` and leaves untouched keys at their
  defaults. The two callers differ in one way, and it is the distinction the
  rest of the module already makes: a config *file* must never stop a training
  run, so a bad section there is recorded in `problems` and the defaults stand;
  a decorator keyword is someone typing at the call site and raises, exactly as
  an unknown top-level option already did.

  Two smaller things fell out. An unknown key inside the section — `pth` for
  `path` — was silently dropped by the YAML path and is now reported with the
  valid names. And the field list is the dataclass's own rather than `hasattr`,
  because `hasattr` accepts `is_remote`, which is a property with no setter:
  `storage: {is_remote: true}` in a config file used to raise `AttributeError`
  from somewhere with nothing to do with configuration.

### Changed

- **`outer_save_dtype` is measured now, and still off (GPU-118).**

  It was `null` because nobody had looked at what a cast costs the loss.
  Somebody has: nothing measurable, within ±0.005 at every H tried, and on the
  link this exists for it takes **a fifth off every round** — 15.8 MB to
  11.7 MB on the wire, 3.28 s to 2.61 s of network. So the reason it still
  ships off is no longer "unmeasured". It is that turning it on is what
  surfaced the seed-round defect below, and that the evidence is one 0.48M
  model on one box, where a release changing what a run puts on the wire wants
  a two-machine run behind it. Set it and take the fifth; `bf16` is the smaller
  bet of the two that measured free.

  What did change: an unusable value now lands in `problems` at load rather
  than inside the `except` that gives up on the outer loop mid-run, and
  `none`, `off` and the empty string all turn it off — `compression` accepts
  the same three, and an option that understands only one of them is how a
  setting gets left on by accident.

- **`all_ranks_agree` asks the rendezvous store instead of the collectives
  (GPU-111).**

  It keeps a resume all-or-nothing — one rank quietly starting from scratch
  while the others restore is a job that stops making progress without failing
  — and it did that by pickling a Python bool across two collectives to move
  one bit. Now every rank writes its answer under a key and reads the others'
  with one `wait` and one `multi_get`. Same question, same answer, and
  `ravex/_dist/agreement.py` is the one primitive underneath: an all-gather of
  a *scalar*, not an `all_reduce`, because none of the things Ravex needs its
  ranks to agree about is a tensor.

  **The difference that matters is not the microseconds.** A collective waits
  for a missing rank and then fails the whole group; here the question has a
  deadline, and running out of it *is* the answer — a rank that never said it
  succeeded did not — and the log names which rank went silent, which a group
  timeout never could.

  **The microseconds, measured, and bounded.** `bench/agreement_cost.py` at 4
  ranks on loopback: 1544 µs over the collectives against 849 µs here. That is
  1.8x, not the twenty a bare store lookup (70–98 µs) would suggest, and the
  gap between those two numbers is worth keeping straight: **a gather cannot
  escape waiting for the slowest rank on any medium**. With 5 ms of skew on one
  rank both roads pay it, 5.9 ms here against 6.9 ms there. What the store
  changes for a gather is the cost of the mechanism, not the cost of waiting.

  **The first implementation was slower than what it replaced**, and it is
  recorded here because the bench is the only reason anyone found out. Polling
  `check` on a ladder of sleeps and then reading each answer with its own `get`
  measured **1592 µs** — worse than the 1088 µs collective — because a rank
  arriving 100 µs late still costs a whole sleep, and four answers were four
  round trips. `store.wait` blocks on the server and wakes on the write;
  `multi_get` reads them together. Three round trips and no sleeping. The
  polling road survives as the fallback for a store without those methods, with
  the number attached to it so nobody mistakes it for the fast one.

  `agreement_transport` (`auto` by default, or `store` / `collectives`) is the
  knob. The collective road is kept for a reason that is not performance: a
  store round decides on its own when a rank goes quiet, and a job that would
  rather fail together than proceed without one rank wants the old behaviour.

  Only this one function moved. `agree_on_step` is next and is the same shape;
  `gather_visible_stores` and `agree_on_run_id` carry structures rather than
  scalars, and they stay where they are until someone decides how a
  peer-written blob should be parsed — that is a security question, not an
  encoding one. `emergency_signalled`, the one that runs every step, is a
  different design and not a port: see GPU-111.

- **Both ends of a replication socket now prove they belong to the job
  (GPU-112).**

  The listening port GPU-109 opened on every rank is a surface the process
  group never had: gloo and NCCL only ever speak to a member, and membership is
  the launcher's to decide. Here anything that can reach the port can knock,
  and a knock is not harmless — `StoreWriter` removes the completion marker
  before the first byte lands, so a connection that arrives and then says
  nothing is enough to stop a *good* replica from being read as one.

  Rank 0 now generates a token and leaves it on the rendezvous store; a rank
  dialling its successor presents it, and the listener answers with a digest of
  the token bound to the rank that asked. Not a new trust boundary — whoever
  can read that store is already inside the job. What it buys is that a
  stranger who merely reaches the port is refused before any writer exists, and
  that a rank never pushes a checkpoint into a port that cannot answer for
  itself. A refusal costs that connection and nothing else: the listener keeps
  waiting for the peer it expects, so a port scan cannot deny a rank its ring.

  **What it is not**, said here because the alternative is someone assuming
  otherwise: a shared secret in the clear on a connection nobody has encrypted.
  It identifies, it does not protect. Against an attacker who can read the
  traffic between two ranks or take over an established connection it does
  nothing, and on a network where that is the threat
  `replication_transport: collectives` is the answer — which is one of the
  reasons that road stays supported.

  **And a rank now advertises an address rather than its name.** Publishing
  `socket.gethostname()` was the obvious thing and the wrong one: measured on a
  Windows box with a Hyper-V interface, `create_connection` to this machine's
  own name took **10.06 s**, because the name resolves to several addresses and
  the first ones are on virtual interfaces that swallow the attempt until it
  times out. By address it is instant. A GPU box with docker, WSL or a VPN has
  exactly that shape, and there the cost is not a slow ring — it is a peer that
  gives up before the right address is ever tried. What gets published is the
  local address the routing table would use to reach the rendezvous, asked with
  a UDP socket that sends nothing, with the hostname kept as the fallback. The
  dial itself is capped at ten seconds rather than the link's whole budget, so
  an address nothing can reach costs one attempt and then the collective road.

- **The replica transport is Rust, and the pre-staging path does not come back
  through Python at all (GPU-109).**

  `store_files`, the manifest encodings, `encoded_size`, `encode_store` and
  `StoreWriter` moved from `ravex/_dist/replication.py` into `src/transport.rs`;
  `ravex/_dist/elastic.py`'s `prestage_send` / `prestage_receive` are now two
  lines each, handing their socket's descriptor to the core. The names, the
  signatures and the module they are imported from are unchanged, and
  `tests/test_dist_replication.py` — 69 tests written against the Python — was
  not touched, which is what makes it the oracle for the Rust rather than a
  description of it.

  **The wire format did not change and could not.** A replica written by one
  version is read back by another, and `exchange_stores` still moves its bytes
  over torch collectives through this same framing: little-endian, a `<I` count,
  then `<HQ` plus the name plus a `<B` skip flag per entry, then the bodies of
  everything not skipped.

  **This was measured before it was written, and the first measurement said
  don't.** GPU-84 had found the transfer stuck at 529 MB/s against a 1462 MB/s
  wire and collapsing to 113 MB/s as the chunk grew — a ceiling that was ours,
  not the network's, and the case for rewriting it. That script was a throwaway
  in a session scratchpad, so the first thing done here was to rebuild it as
  `bench/transport_ceiling.py` and run it: 989 MB/s at a 4 MiB chunk, 735 at
  64 MiB. Most of GPU-84's collapse had already been paid off by two earlier
  copy removals, and what was left was not the wire — the real path ran at 81%
  of the *encoding* arm while the wire itself was 4.6x faster than either.

  So the honest reading was that a Rust socket would attack the half that was
  already fast, and that is written down in GPU-109. It was overruled and the
  port was done anyway. What the same bench says afterwards, 2 GiB in 8 files on
  one box over loopback:

  | arm | 4 MiB | 16 MiB | 64 MiB |
  | --- | --- | --- | --- |
  | `exchange_stores` (torch collectives, Rust framing) | 701 MB/s | 780 | 809 |
  | `prestage_*` (Rust end to end) | 1063 MB/s | 1419 | **1611** |

  Twice the throughput at a 64 MiB chunk, and **rising** with chunk size where
  the old path fell. Two things did it: a cursor over the pending buffer instead
  of `del pending[:take]`, which was a memmove of the tail at every file
  boundary, and a reader thread bounded three chunks ahead so the disk and the
  socket stop taking turns. Neither is a Rust trick — both are things the Python
  could have done — but they are what the rewrite was for, and the number is the
  number.

  **`exchange_stores` has both roads now, and the runtime picks one.** A
  `RingLink` holds one connection to the ring successor and one from the
  predecessor, opened once and reused for every round after — the shape the
  protocol already had, since `prestage_send` leaves the connection open
  precisely so a coarse first pass can be followed by smaller deltas.
  Addressing is the rendezvous store rather than a new mechanism: a rank
  advertises its listener under a key and reads its successor's, exactly as
  `elastic.announce_join` / `pending_join` already do for a joiner that belongs
  to no group yet. A store is not a collective — no group, no device, no
  agreement about who is present.

  `replication_transport` is the knob: `auto` (the default), `sockets`, or
  `collectives`. The collective road is not deprecated and should not be. It
  needs no rank to have an address another rank can reach, so on a cluster
  where they cannot open connections to each other it is the one that works,
  and `auto` falls back to it on its own — once, with the reason, rather than
  retrying a hostname that will not resolve on the next round either.

  `tests/test_dist_replication_sockets.py` is what makes the second road a road
  and not a fork: two ranks, both roads, the same store in the same run, and
  the assertion is that the receiving directory is identical down to the file
  list and the completion marker — because everything downstream reads a
  replica without knowing which way it arrived. It also covers the reverse
  direction, which only the socket road has to think about. The recovery round
  pushes a copy *back* against the ring, and on two ranks the successor and the
  predecessor are the same peer, so the direction is passed in rather than
  inferred from rank numbers. Getting it backwards is both ends pushing into
  each other and neither reading, which is a hang rather than an error.

  **What this does not say.** One box, one platform, page cache warm, loopback.
  Between two rented machines the link was measured at 12 MB/s (GPU-96), which
  is two orders of magnitude below any of these numbers: on a real network none
  of this is what limits a replication round. The gain is real where the link is
  fast — one machine, several ranks — and irrelevant where it is not.

  `exchange_stores` itself still moves its bytes over torch collectives. Giving
  it a socket means answering how ranks find each other outside a process group,
  which is a design question and not a port.

- **Ravex has one way in, and it is `@ravex.train_loop` (GPU-108). This breaks
  the public API.**

  ```python
  import ravex

  @ravex.train_loop(preemption_handler=True)
  def train():
      model = build_model()
      optimizer = torch.optim.Adam(model.parameters())
      for batch in loader:
          ...

  train()
  ```

  Through 0.0.5 there was a second way in, and it was the one the README led
  with: installing the package put `ravex_autoload.pth` in site-packages,
  Python executed it in **every** interpreter on the machine, and any process
  that had a `ravex.yaml` above its working directory got checkpointing
  attached without a line of its own saying so. The argument for it was a real
  one — a platform could enable checkpointing for code it does not own — and it
  is what has been removed.

  The decorator is not that same idea written out longhand. It buys something
  import-time activation could not: Ravex knows where the loop begins and where
  it ends, and it holds the function **before the model exists**. The
  autoloader attached to an interpreter, not to a loop, and by the time it saw
  anything the model was already built. Rebuilding a model under a new device
  mesh is what an elastic regroup is, and that needs a callable which predates
  the model — `ravex/_dist/elastic.py` stops at the rendezvous layer for
  exactly this reason. The decorator is the prerequisite it was missing
  (GPU-110). `elastic=True` is accepted as a keyword today and raises with that
  explanation rather than being quietly ignored.

  **Inside the wrapped function nothing changes.** The patches on module
  construction, `Optimizer.step` and dataloader iteration are still what find
  the model, the optimizer, the scheduler, the AMP scaler and the dataset
  position; the zero-boilerplate half of Ravex is the half worth keeping. What
  changed is when they go in — on entry to the decorated call rather than at
  import — and that they come out again on exit, in a `finally`, so the loop is
  unpatched whether it returns or raises and a second call starts clean instead
  of finding the previous run's runtime. Step counting still advances on
  `optimizer.step()`, which is why gradient accumulation still needs no special
  case. Nesting two decorated functions raises rather than letting two runtimes
  count the same steps.

  **Porting existing code.** A `ravex.activate()` call becomes the decorator
  around the training function. Code that relied on the autoloader has to name
  Ravex now: import it, and decorate the entry point. `ravex enable` and
  `ravex disable` are gone with the file they wrote, and `ravex status` no
  longer reports whether the autoloader is armed, because nothing is armed —
  a run is checkpointed if its entry point is decorated and not otherwise,
  which is a fact you read in the source instead of interrogating the
  environment for. `ravex.deactivate()` survives for the two callers that
  still want the exit half by hand: the test suite, and a notebook stopping
  early on a live interpreter.

  One constraint disappeared with the `.pth`, and it had shaped the code:
  `ravex/__init__.py` did not import `typing`, because the autoloader paid that
  import in every interpreter on the machine — measured at 9.8 ms against the
  module's own 0.4 ms, on `python -c` as much as on a training run. Nothing of
  Ravex runs at import time any more, so the import is back and the comment
  that forbade it is gone rather than left standing as an orphaned optimization
  the next reader would take for a rule.

- **A reshard no longer reads every old checkpoint twice (GPU-101).**

  Resuming onto a different number of ranks is two passes over the old stores:
  one to measure how long each old shard is, one to cut out the slices the
  plan asked for. Two passes is not the waste — it is what holds the memory
  bound, since knowing where a shard starts needs every length before it, and
  a single pass would mean every old snapshot resident at once.

  The waste was that the *measuring* pass loaded them. It only ever wanted
  lengths, and there was no way to ask a store for a shape: `load_step` was
  the only reader, and it materializes every tensor. So a reshard from N ranks
  read N complete checkpoints it needed and N it discarded — tens of gigabytes
  on a real model, and between machines it would have been that over the
  network, which would also have undone the `ceil(N/M)+1` bound the reshard is
  built to hold.

  `CheckpointBackend.describe_step` is the question that was missing: the same
  tree, with each tensor replaced by its shape and dtype and everything that
  was never a tensor — placements included — left as it is. On Moonclip that
  is two small reads of one template entry and no tensors at all.

  Nothing depends on it being available. A backend that cannot describe itself
  returns `None` and gets loaded, which is exactly what happened before; the
  `torch_save` backend does precisely that, having one pickle and no way to
  read a shape out of it short of unpickling the lot. Needs Moonclip >= 0.1.0
  for the fast path.

- **The reshard planner is Rust, and Ravex is no longer a pure Python package
  (GPU-105).**

  `ravex._dist.reshard` — the arithmetic that lines a per-rank checkpoint up
  with a different number of ranks — is now a crate in `src/`, reached through
  PyO3 and built into the wheel by maturin. Same shape as Moonclip: a Rust
  engine with a thin Python surface.

  **The import path did not change.** `from ravex._dist.reshard import
  plan_reshard` works as it always did; that module is now twenty lines of
  re-export over `ravex._core`. Every function takes what it took, returns what
  it returned and raises what it raised, down to the wording of the messages.
  That was the condition of the port rather than a courtesy:
  `tests/test_dist_reshard.py` and `tests/test_dist_reshard_locality.py` were
  written against the Python implementation and were **not touched**, so 408
  tests written for the old code are what the new code is held to. A port whose
  tests had to be edited to pass would have proved nothing.

  `reshard.py` went first because it was the one module with no excuse: no
  torch, no process group, no I/O, and a suite that already covered every
  `N -> M` pair in a range rather than the one pair a GPU box happens to have.
  The planner's own tests now run twice — once in `cargo test`, with no
  interpreter and no torch, and once through pytest as before.

  **What this costs, stated plainly, because it is the whole decision.** Until
  now `pip install ravex` worked everywhere, and only the Moonclip backend was
  tied to Linux x86_64. That constraint has moved onto Ravex itself: wheels are
  built per interpreter for Linux x86_64, and anywhere else pip falls back to
  the source distribution, which needs a Rust toolchain to build. The
  alternative was an optional core with the Python kept as a fallback — two
  implementations of the same arithmetic, drifting quietly, with the exhaustive
  test suite proving only whichever one happened to be loaded. One
  implementation and a narrower install was judged the better trade; if it turns
  out to be the wrong one, the Python is in the history and the boundary is a
  single module.

  Not ported, and not for want of trying: `_patches.py`, `_registry.py` and
  `_runtime.py` live on introspecting live Python objects, and moving them would
  mean crossing the PyO3 boundary on every `optimizer.step()`. `_bootstrap.py`
  stayed pure Python for a different reason — it ran in **every** interpreter on
  the machine once the `.pth` was installed, and a compiled extension loaded
  there is the opposite of what that file was for — and GPU-108 has since
  deleted it, later in this same unreleased cycle. `ravex/__init__.py` still
  imports nothing from the core: it reaches for `ravex._core` inside the
  functions that need it, so importing Ravex costs what it did.

- **The build backend is maturin, and `setup.py` is gone.**

  `ravex_autoload.pth` moved from a custom `build_py` command to a
  `[tool.maturin] include` entry, and then out of the package altogether:
  GPU-108 removed the autoloader later in this same unreleased cycle, so no
  wheel this release publishes contains it, and the release workflow no longer
  asserts anything at the root of the archive.

  The trap that made the custom command necessary is worth keeping written
  down anyway, because it is what will catch whoever puts a `.pth` back:
  `data_files` looks like the answer and installs the file one directory
  *above* site-packages, where it arrives, looks installed, and is never run. A
  wheel built that way is not obviously broken — Ravex simply never activates,
  and there is nothing to see. This paragraph is where `pyproject.toml` sends
  the reader who wonders what used to be in that `include` list.

  The version number is now written twice — `Cargo.toml`, which is what maturin
  builds the wheel from, and `ravex/__init__.py`, which is what `ravex status`
  prints — because maturin has no equivalent of setuptools' `dynamic = {attr}`.
  `tests/test_version_is_single.py` fails if the two ever disagree, and the
  release workflow checks both against the tag.

### Removed

- **The autoloader, and everything that existed to manage it (GPU-108).** Gone:
  `ravex_autoload.pth`, `ravex/_bootstrap.py`, `tests/test_bootstrap.py`, the
  `ravex enable` and `ravex disable` subcommands, the autoloader line in
  `ravex status`, the `[tool.maturin] include` entry that shipped the file, and
  the wheel-layout check in `release.yml` that asserted it at the root of the
  archive. See the entry above for what replaces it and why.

- **`ravex.activate()` (GPU-108).** It was the second of the two ways in, and
  with the decorator it would have become a third form of the same thing. The
  point of this release is that there is one. What it did is now the entry half
  of `train_loop`, as `ravex._activate` — underscored, because the way in is
  the decorator and only the decorator also guarantees the exit.

## 0.0.5 — 2026-08-30

### Added

- **`save_dtype`: what precision each part of a checkpoint is stored at.**

  ```yaml
  save_dtype:
    optimizer: bf16
  ```

  Keys are component names — `model`, `optimizer`, `scheduler`, `scaler`,
  `dataloader` — or raw Moonclip globs for anything they do not cover. **The
  first matching rule wins**, in the order written, so an exception is
  expressed by putting it first: `{model: none, "*": bf16}`. A bare value
  applies to everything. `RAVEX_SAVE_DTYPE=model:none,optimizer:bf16` from the
  environment, ordered left to right.

  It is the largest saving available on a run that checkpoints often. On a
  1.5B model under FSDP2, per rank: the weights are a third of the state and
  delta well, −70%; `exp_avg` and `exp_avg_sq` are the other two thirds and
  delta essentially not at all, −1.1% and −4.0%. With β₁ = 0.9 a tenth of each
  moment is replaced by fresh gradient every step, which moves nearly every
  mantissa bit, so the XOR between two steps is noise. **85% of the bytes
  written are the part that does not compress** — and it is also the part that
  tolerates the least precision, since `exp_avg_sq` reaches Adam through
  `sqrt(v)`, which halves the relative error. `{optimizer: bf16}` halves 85%
  of the volume and leaves the model exactly as it was.

  **Components rather than patterns, and the reason is not tidiness.** An
  optimizer is written in two places: under `ravex/optimizers/…` when it is
  not sharded, and under `ravex/sharded/<key>/optimizer/…` when it is, because
  sharded state has its own collection path. A pattern written by hand as
  `ravex/optimizers/*` is right on one GPU and casts **nothing** on the
  sharded run the setting was chosen for — no error, no warning, a
  full-precision checkpoint. Naming the component expands to both. Raw
  patterns still work and pass through untouched, and there is a test that
  documents the trap rather than pretending it is unreachable.

  **Off by default, and it stays off across an upgrade.** It changes the
  numbers a resumed run gets back, and a library that did that to an in-flight
  run because someone bumped a version would be wrong to. What it does instead
  is log one line per run naming the setting when it is unset — at `INFO`, not
  as a warning, because nothing is wrong; the setting is simply worth a great
  deal and is invisible otherwise.

  Values are checked when the config loads rather than when the checkpoint
  manager is built. Moonclip refuses a bad dtype too, but it does so at
  construction, which under Ravex is mid-run and inside the `except` that
  falls back to `torch.save` — so a typo would have cost the run its Moonclip
  checkpointing and said one line about it. A bad rule is now dropped, that
  component is stored unchanged, and the reason lands in the startup problem
  report with everything else. One bad rule does not take the correctly
  spelled ones with it.

  Needs Moonclip 0.0.9, which is already the floor.

  And it says so rather than crashing into it. Moonclip before 0.0.9
  declares `save_dtype` as a string, so the mapping form reaches it as a
  `TypeError` — which `get_backend` catches along with everything else,
  so one configuration line would have cost the run its Moonclip
  checkpointing entirely, reported as "Moonclip backend unavailable". That
  is the exact failure the 0.0.8 post-mortem named: a version requirement
  wearing compatibility as a disguise. The version is now checked in the
  open, and what degrades is the option rather than the backend —
  checkpointing continues, at the precision the tensors arrived in, and
  the log line says which Moonclip would be needed.

- **`reshard_on_resume`: a `per_rank` checkpoint can be resumed at a different
  world size.** Each rank rebuilds its own shard out of the old ones — eight
  ranks' shards onto four, or four onto three, where no new shard equals any
  old one and each is stitched from two.

  The offsets are *measured*, never recomputed. The old lengths are the shapes
  of the tensors that were saved; the new ones are the shapes the live model is
  holding, shared in one `all_gather_object` of a few integers. Reproducing
  torch's chunking rule to derive them would have been a second implementation
  of a rule with an uneven-tail case, and it would have drifted from the first
  in silence.

  **Off by default**, and not out of caution about the arithmetic: a resume
  that reshards silently is a resume that silently succeeds when the launcher
  started three ranks where the job wants four. The mismatch is detected and
  logged always; acting on it is the opt-in.

  Refused, loudly and by name, when a precondition does not hold: a 2-D mesh
  (FSDP crossed with tensor parallel) is a cartesian problem rather than an
  interval one and is not attempted, and a reshard whose old shards are not all
  reachable — as stores or as *complete* peer copies — stops rather than
  assemble tensors with a band of uninitialised rows in them. Local storage
  only so far; on remote the mismatch is reported and the run starts clean.

  Two things do not reshard, and are documented rather than left to be found.
  The sampler partitions the epoch by world size, so a resumed run continues
  the model and not the run: the position is rescaled to preserve the total
  data consumed, every sample is still seen once per epoch, and the order is
  not the one the original run would have taken. And there were N per-rank RNG
  states where there are now M ranks, with no correct mapping between them, so
  they are not restored and the log says so.

  Peak memory is one old snapshot plus this rank's new shards. The old stores
  are read twice — once to measure, once to cut out the slices the plan asked
  for — because a single pass would mean holding every old snapshot at once,
  which is the whole checkpoint per rank. The global tensor is never
  materialised anywhere.

### Changed

- **A diagnostic, `RAVEX_ASSUME_NO_NUMPY`.** Not a setting: it has no place
  in `ravex.yaml` and does nothing useful in a real run — it exists to make
  something measurable that is otherwise unreachable. See
  [Diagnostics](docs/configuration.md#diagnostics).

  It forces the NumPy-free object-gather path, which no ordinary image
  reaches because they all ship NumPy — without it that code would have
  shipped having never run on a network. It is *meant* to be set on one
  machine and not the other: a rank with NumPy and a rank without is what
  two rented boxes from different images look like.

- **The checkpoint handoff always reports `skew` apart from `drain`, on a
  sharded run with more than one rank.** A barrier now runs before the
  accelerator drain unconditionally in that case, timed apart, separating a
  rank waiting for its own device from a rank waiting for a peer.

  This was `RAVEX_SPLIT_DRAIN`, an opt-in diagnostic added earlier in this
  same release. It has been promoted to the normal path rather than kept
  behind a flag, because what it measured on two machines settled the
  question it was written to ask: `skew 34.6 s / drain 0.000 s` on one rank
  and `skew 103.8 s / drain 0.000 s` on the other — all of what used to be
  called `drain`, and excluded from the reported cost on the theory that it
  was queued compute, was in fact a rank waiting on a peer that was late
  because *it* was checkpointing. See GPU-98.

  `drain` keeps its exclusion — genuine queued device work still is not a
  cost of checkpointing. `skew` does not: it is counted like every other
  phase, which means the cadence warning (`checkpoint_every=... is costing
  N% of wall time`) can now fire on a run where it previously stayed quiet,
  because time that was always being spent is no longer hidden under a name
  that excluded it. That is the point of the change, not a side effect of
  it.

  The guard is `sharded and get_world_size() > 1`, computed identically on
  every rank — the same condition the save's own verdict collective already
  carries. A replicated (non-sharded) job never reaches the barrier, for the
  same reason it never reached the diagnostic's version of it: the non-main
  ranks are gone by then, and a barrier only rank 0 entered is a hang until
  NCCL gives up. `RAVEX_SPLIT_DRAIN` is no longer read; setting it does
  nothing.
- **Python 3.9 and 3.10 are no longer supported.** The floor is 3.11, and the
  CI matrix runs 3.11 through 3.14.

  The list is [the Python devguide's](https://devguide.python.org/versions/)
  rather than a judgement of our own about who is still out there. 3.9 reached
  end-of-life on 31 October 2025, ten months before this release. 3.10 is
  still in security-only maintenance, but it reaches end-of-life in **October
  2026** — two months from now — so stopping there would have meant doing this
  again almost immediately. 3.11 runs to October 2027.

  Dropping 3.9 also removes a real cost rather than a nominal one. On 3.9 a
  clean `pip install torch` cannot `import torch.distributed.checkpoint` at
  all: `torch.distributed.elastic.rendezvous.registry` does `from
  importlib_metadata import entry_points` under a `sys.version_info < (3, 10)`
  guard, and the wheel's metadata declares only filelock, fsspec, jinja2,
  networkx, sympy and typing-extensions. Verified against the CPU wheel on
  `python:3.9-bookworm`: the import fails, and installing that one backport
  fixes it. The sharded-resume tests died there and on no other interpreter.
  Every line of it is gated on being below 3.10, so raising the floor deletes
  the problem instead of carrying a workaround for it.

  3.15 is **not** in the matrix, and was for exactly one day. It went in as a
  release candidate marked `continue-on-error`, on the theory that a prerelease
  is worth watching early and never worth holding a tag for. The theory did not
  survive contact: torch on 3.15.0rc1 segfaults in its own C++ —
  `TensorImpl::incref_pyobject`, reached through `torch.save` — and takes the
  whole pytest process down on the *first* test. So there was no partial signal
  to watch: 246 collected, nothing run. What was left was a permanently red
  square, which is the thing a real red hides behind on the day someone checks
  the matrix before tagging. It comes back when torch survives 3.15.

- **Shard placements are stored as data, not as `str(placement)`.** What went
  into a checkpoint was torch's own short repr — `S(0)`, `R`, `P(sum)` — and
  the only way back from it is a parser for a string nobody promised to keep.
  Resharding has to ask which dimension a tensor was split along, so the answer
  is now written down as an answer. The mesh shape is recorded alongside.

  Checkpoints written before this are still read: both the short form and the
  long `Shard(dim=0)` one are parsed back. Nothing about resuming an existing
  checkpoint at the same world size changes.

- **The Moonclip backend now builds `MoonclipManager` rather than
  `CheckpointManager`.** Ravex owns the topology and hands Moonclip a value;
  it no longer relies on a convenience layer that worked one out.

  `CheckpointManager` read `RANK`/`WORLD_SIZE` from the environment whenever
  it was not told. Under `torchrun` it would then believe it was one rank of
  eight and reject the single-rank save API outright — and this backend caught
  that in the `except` around its own construction and fell back to
  `torch.save`, with one log line to say so. A distributed run lost Moonclip
  checkpointing and kept training. The pinning that avoided it has been in
  place since the failure was found, and a test has guarded it since; what
  changes now is that there is nothing left to pin against.

  `MoonclipManager` is the explicit layer underneath, it never guessed, and it
  already accepts every option this backend passes. Nothing changes about
  where checkpoints land or what is in them.

  Requires Moonclip **0.0.9**, and the floor moves accordingly — not for the
  manager, which has always been there, but for `unflatten_state_dict` below.
  A version requirement stated in `pyproject.toml`, rather than a method call
  wrapped in a guard that answers "nothing here" when the method is missing.

- Loading goes through Moonclip's `unflatten_state_dict`, new in 0.0.9 and the
  public inverse of the `flatten_state_dict` this backend already used to
  write. `CheckpointManager.load` rebuilt the state tree *and* called
  `load_state_dict` on live objects; this backend has no live objects at that
  point and wanted only the first half. Until 0.0.9 the first half had no
  public name, so taking it meant taking the second as well.

- **The checkpoint handoff reports `backpressure` apart from `store`.** They
  were one number, and the sum reads like the writer.

  `store` is the shadow copy — the reason the training loop can carry on
  mutating weights while the writer is still working. It is memory bandwidth,
  it scales with the model, and it comes down by making the state smaller.
  `backpressure` is the wait for the *previous* checkpoint's writer: Moonclip
  allows one save in flight, so a writer that has not drained stops the next
  save before any of its work starts. It scales with the cadence and with the
  storage, and it comes down by checkpointing less often or writing somewhere
  faster.

  Added together they name neither. Watching the combined figure grow is what
  produced a hypothesis about a writer in deficit, several A/B runs, and an
  issue filed against the writer — while the phase was a 2 GiB `memcpy` for
  the whole of it. On a 1.5B model at cadence 2 the wait was 4-12% of what the
  single number showed.

  Now, on a run whose writer is genuinely behind, the log line says which:

  ```
  step 2: flatten 0.001s, store 0.101s, backpressure 1.655s
  ```

  where before it said `store 1.756s` and left the reader to guess. Needs
  Moonclip 0.0.9, whose `last_queue_wait()` is where the number comes from —
  it existed before, but only as a line `MOONCLIP_PROFILE=1` printed to
  stderr, which is not somewhere a program can read it. The cadence alarm
  counts the new phase like every other one: it is wall time the training loop
  pays, and it was already in the total.

### Fixed

- **Torch without NumPy broke every collective on the resume path.** Ravex
  depends on PyYAML alone, and torch does not require NumPy either, so an
  install with neither is a supported way to run this. But
  `dist.all_gather_object` decodes what it gathered with
  `tensor.numpy().tobytes()`, so on that install every agreement between ranks
  raised `RuntimeError: Numpy is not available` — not at import and not at
  startup, but at the first collective of a resume, after the wire work had
  already happened and with nothing left for the caller to fall back to.

  The five object collectives — the step every rank holds, the stores each
  machine can see, the run id, the shared-storage probe and the all-or-nothing
  resume flag — now go through one wrapper. Where the conversion works it is
  still torch's own call. Where it does not, the wrapper posts the same two
  `all_gather` calls in the same order and with the same shapes and dtypes,
  and decodes with `bytes(tensor.tolist())`. Matching torch on the wire is the
  point of that care: a job whose ranks disagree about NumPy still meets,
  which is checked with two gloo ranks, one of each.

  The probe is `tensor.numpy()` itself, asked once, rather than `import
  numpy` — torch initialises NumPy on its own, and a version it was not built
  against imports perfectly well and then fails the conversion.

  Found by CI rather than by a user: the unit job installs torch and pytest
  and nothing else, which is exactly this configuration.

- **A store recovered over the network stayed marked as a copy.** A rank that
  came up without its own store and took one back from a peer was left holding
  `.ravex-replica-ok` in its own store directory. Promoting a copy off this
  machine's own disk removed it; the two roads home ended differently.

  The cause is that `StoreWriter` writes the marker into whatever directory it
  filled, which is right — from where it stands it is always building a copy,
  and while the bytes are arriving the absence of that file is the only thing
  separating a half-built store from a whole one. What was missing is the
  other end of the same act: `promote_copy` removes it deliberately once the
  store is whole, and the network path did not.

  No known consequence today — `replica_is_complete()` is asked about replica
  paths, not about a rank's own store, so nothing read the file where it
  should not have been. It is worth correcting because the claim goes false
  immediately: it says a copy is complete about a directory that is, from the
  next save onward, a live store being rewritten. True for one instant and
  left where a later reader would believe it.

  Found on the first pair of real machines this project has run on (two RunPod
  pods, 2026-08-21). Nothing compared the two paths, which is why a divergence
  this small reached rented hardware; a test now holds them side by side.

- **A shard rebuilt on an older torch could come back with a global shape
  nobody asked for.** `DTensor.from_local` is given `shape=`/`stride=` so
  uneven shards survive; a torch whose signature predates those arguments
  raises `TypeError`, and Ravex fell back to calling it without them. That
  fallback infers the global shape as local × mesh size — correct when the
  tensor divides evenly across the mesh, and wrong by exactly the remainder
  when it does not. A 10-row tensor over 4 ranks came back claiming 12.

  Nothing failed at the point of the mistake. Every shard was individually
  valid, `set_state_dict` accepted them, and the first symptom would have been
  somewhere else entirely — which is the same shape as GPU-59 and GPU-79, and
  the reason this is worth a release note rather than a line in a diff.

  The fallback is now taken only after checking that the shape it would infer
  is the shape that is actually there, and refuses with both numbers when it
  is not. Even splits are unaffected, which is most of them. Every rank
  reaches the same verdict — with an uneven split the ranks holding a full
  chunk infer too much and the short one too little, so none of them agrees —
  so no rank is left inside a collective while another raises.

### Removed

- **Four compatibility guards against Moonclip builds the floor already
  excludes.** GPU-88 asks for this sweep before every tag, and names the shape
  to look for: *every guard around a backend call is a version requirement in
  disguise*. Each one below was dated against the release that introduced what
  it guarded, and every one of them was unreachable.

  - `restore_from_remote` was wrapped in `except AttributeError` returning
    `False`. This is the exact case GPU-88 was written about. The method has
    existed since Moonclip 0.0.8 and the floor has said `>=0.0.8` since — the
    guard simply outlived it. It never crashed; it answered *"nothing to
    restore"*, which is indistinguishable from an empty bucket. A rank whose
    disk had been replaced would have started from scratch with its own data
    sitting in the remote, and taken every other rank back with it, because a
    resume is agreed at the oldest step everyone holds.
  - `flatten_state_dict(as_tensors=)` was feature-detected, with the byte path
    as a fallback and a log line saying checkpoints would block the training
    loop about five times longer. The parameter shipped in 0.0.4.
  - `keep_base_in_memory` was feature-detected, warning that the base would be
    retained anyway when a run had explicitly asked otherwise. It shipped in
    0.0.4 too.
  - `_accepts`, the introspection helper the last two used, with nothing left
    to ask.

  None of the removed branches had a test. That is not a coincidence: a branch
  that only runs against a build the packaging forbids cannot be exercised
  without installing one.

  One guard of that shape survives, because it is not dead: the
  `except TypeError` around `DTensor.from_local(shape=, stride=)`. Torch is
  not a declared dependency — Ravex attaches to whatever build is already
  installed — so there is no floor to date it against. What it *did* do
  silently is fixed below.

## 0.0.4 — 2026-08-21

Jobs spanning more than one machine. Everything below exists because of one
question asked on 2026-08-18 — two boxes of eight GPUs, does this work? — and
the answer turned out to be "partly, and it does not tell you which part".

On 2026-08-21 the question was finally put to two machines that were actually
two machines, on a network that could actually fail. The replication holds:
a box that arrived with an empty disk took its store back from its peer and
resumed where the run had stopped, and a copy caught half way was refused
rather than trusted. What that day changed in this release is the last two
entries below — both are things a single machine could not have shown, because
on loopback the number they hide is zero.

### Changed

- **The handoff breakdown names the replication, and the cadence observation
  counts it.** `Checkpoint at step N handed off in 186.362s (drain 34.898s,
  collect 0.228s, flatten 0.001s, store 0.030s)` — a line that declares 186
  seconds and explains 35. The missing 151 were the copy going to the other
  machine: timed inside the handoff, named by nothing, and therefore invisible
  to the observation that exists to say *"checkpointing is eating your wall
  time"*. That observation sums the phases this line names, so it computed
  0.26s against a 291s interval, called it 0.09%, and stayed silent while the
  run spent 64% of its wall time stopped.

  Over loopback the copy costs milliseconds, which is why a missing phase hid
  a number that was always zero. It took two machines with 100 Mbps between
  them — measured at 7 MB/s each way — for it to become the whole handoff.
  Now there is a `replicate` entry, the phases add up to the total, and the
  same situation reports **42% of wall time** and says so. `drain` is still
  excluded, and for the reason it always was: it is the training loop's own
  queued work coming due, not a cost of checkpointing. Replication is not that
  — without it the time would not exist at all.

- **A copy caught mid-transfer is now named rather than called absent.** Losing
  a machine while a replica is in flight left the survivor saying *"No store
  anywhere for rank(s) 1 - starting from scratch. Either the run that wrote
  these had fewer ranks, or the machines holding the last ones are gone"*.
  Neither was true: the machine printing it was powered on with 680 MB of that
  rank's store on its own disk, disqualified because `StoreWriter` removes the
  completeness marker before the first byte lands and the transfer never
  finished. The refusal is correct — a torn copy is not a checkpoint — but the
  explanation sent the reader looking for hardware that was fine.

  The machine holding the copy now says so. It is the only one that can tell
  the two apart, and the others go on reporting what they see. Not a rare
  corner on a slow link: measured at 0.5s resolution on the same pair, a
  ~670 MB store takes 102s to copy against a 244s cycle, so the copy is
  unusable **42% of the time** and losing a machine during a transfer is close
  to a coin toss.

- **Peer replication now moves a store at the speed of the wire.** Copying a
  checkpoint to another machine was running at about a third of what the same
  link carried with nothing else in the way: 529 MB/s against 1462 MB/s on a
  rented box, and the same shape on a laptop. It was not the network and not
  the disk — reading and framing the store ran at 3411 MB/s on its own. It was
  four copies of every chunk, two on each side, all of them holding the GIL.

  Two of them are gone. The sending side hands `isend` a tensor over the
  chunk's own memory instead of a `bytearray` duplicate — safe because
  `fixed_chunks` yields fresh immutable `bytes`, which is the only thing the
  copy was protecting against. The receiving side writes straight from the
  tensor's memory when nothing is half-parsed, instead of `tobytes()` into a
  `_pending` buffer, slicing a piece out, and memmoving the tail. Headers and
  file boundaries still take the buffered path, which is where the ragged
  cases always lived.

  Measured on the same machine, alternating arms: **355 MB/s → 527 MB/s, a 48%
  improvement**, which puts the transfer at the wire's own rate. A threaded
  version that also overlapped disk with network was tried and added only six
  points on top — not worth concurrency in a recovery path, so it was dropped.
  The bytes on the wire did not change: a patched peer and an unpatched one
  still understand each other.

- **`pip install ravex` now installs the autoloader.** The one-line
  `ravex_autoload.pth` ships in the wheel, so checkpointing works on a project
  with a `ravex.yaml` without anyone running `ravex enable` first. The README
  used to promise the opposite — *"installing the package changes nothing on
  its own"* — and that sentence is gone.

  What replaces it is a weaker promise that is worth more, because it is about
  what the file *does* rather than about its absence: **Ravex is inert until a
  project asks for it.** The line runs in every interpreter in the
  environment, imports only `os` and `sys`, looks for a `ravex.yaml` at or
  above the working directory, and — finding none, and no `RAVEX_ENABLED` —
  installs nothing at all and returns. It never imports torch to decide. When
  it does arm, it arms a hook that waits for `import torch` and loads the
  runtime only then, removing itself once it has fired.

  Measured with `-X importtime`: **1.8 ms**, down from 11.6 ms once `typing`
  was taken off the path (see below). Verified on a real wheel rather than on
  the configuration — the file lands in `site-packages`, not in the
  `.data/` directory that `data_files` would have put it in and that pip
  installs one level above where a `.pth` is ever executed. It is recorded in
  `RECORD`, so `pip uninstall ravex` takes it away again: an orphaned `.pth`
  importing a module that no longer exists is the classic way this scheme
  breaks, and it is not a risk here.

  `ravex enable` still exists, for putting the file back after
  `ravex disable`. `ravex disable` now says that a later
  `pip install --upgrade` will restore it.

- **`ravex/__init__.py` no longer imports `typing`.** It was 9.8 ms of the
  11.6 ms the autoloader cost — 85% — for three names used only in
  annotations, which the `from __future__ import annotations` already at the
  top of the file turns into strings that are never resolved. The annotations
  now use builtins. Visible in the public typed surface: `status()` returns
  `dict[str, object | None]` rather than `Dict[str, Optional[Any]]`, and
  `object` is stricter than `Any` for a consumer.

- **The Moonclip floor is `>=0.0.8`.** Ravex calls `restore_from_remote()`,
  which the engine grew in 0.0.8, and the backend catches the `AttributeError`
  an older one raises. That is the right thing for a method that may not be
  there, and it is also why the pin has to move: on 0.0.7 the call does not
  fail, it answers "nothing to restore" — so a rank whose disk was replaced
  starts from scratch with its own data sitting in the bucket, and takes every
  other rank with it. The code path cannot tell an empty remote from an engine
  that has no way to read one; the version requirement can. The same release
  is also the first that can put an object over 5 GiB into S3 at all, which
  `sharded_checkpoints: gather` reaches on its own.

### Added

- **The storage topology is announced at activation.** With
  `sharded_checkpoints: per_rank` and local storage, each machine writes only
  its own ranks' shards to its own disk, so no machine holds a whole
  checkpoint. It then resumes only if every machine is handed the same ranks
  again — which no launcher promises — and not at all if a machine is lost.
  The behaviour was safe and silent: the run simply started over, with no
  indication that a checkpoint existed and had not been used. Ravex now says
  which of three situations you are in, at activation rather than at the first
  failed resume.
- **Shared storage is probed, not guessed.** A local disk and an NFS mount are
  the same `type: local` pointing at a directory that exists, so the question
  is asked instead: every rank drops a uniquely named marker and looks for
  everyone else's, with `all_gather_object` as the synchronisation. A directory
  that cannot be written to answers "not shared", which is the safe reading.
- **`replicate_every`** — copies of each rank's store to a peer on another
  machine, every N checkpoints, for jobs with neither a bucket nor a shared
  filesystem. The peer is `(rank + local_world_size) % world_size`, which only
  lands on a different machine when the ranks are spread evenly, so an uneven
  layout is reported as *not* replicating rather than assumed to work. The
  exchange is point-to-point `isend`/`irecv`, never a collective — an
  all-gather would leave every rank holding `world_size` copies. All-or-nothing
  with a collective verdict: three copies of four landing is not a restore
  point and is not recorded as one. Replicas live under `replica/`, outside the
  `rank_*` names discovery scans, and count only once a completion marker is
  written last. Default 10; `0` turns it off. **The guarantee, stated exactly:
  the loss of any one machine is survivable, at a cost of at most one
  replication interval of progress.**
- **A replaced machine gets its store back.** A rank that comes up with nothing
  pulls its store from the peer that has been holding a copy, or — with a
  bucket configured — from the remote. Without this the copies existed and
  nobody read them, which protects the bytes and not the run.
- **Run identity and owner records.** Each per-rank store carries a
  `.ravex-owner` naming the run that wrote it and the machine it was written
  on. Two training histories on one disk used to be indistinguishable: on
  2026-08-19 a run restarted with a different placement wrote a second history
  beside the first, and a later restart resumed the accidental one while the
  original sat one directory away. It is also what turns "rank 2's store is not
  here" into "rank 2's store was written on node0, which is not running rank 2
  now".

- **A run is told when its cadence is expensive.** Once, and as a statement of
  what happened rather than a prediction: what fraction of wall time went into
  checkpoint handoff between the last two checkpoints. Measured on 8x RTX 5060
  Ti with a 1.5B model, `checkpoint_every=2` spends a third of wall time on
  handoff and nothing breaks — the writer keeps up, the run is simply slower
  than its author probably meant. So it does not claim the cadence is
  unsustainable and it does not quietly raise it; both would be guesses about
  a machine the process cannot see, while the ratio is a fact it can. The
  `drain` phase is left out, being the training loop's own queued GPU work
  coming due rather than a cost of checkpointing.

### Fixed

- **Replication never worked on a GPU job, and said it did.** Moving a store
  between machines means moving bytes, and bytes live on the host — but the
  transfer went out on the **default** process group, which on a multi-GPU job
  is NCCL. NCCL is a GPU collective library and refuses host tensors outright.

  Measured on 8x RTX 5060 Ti on 2026-08-21: every replication round failed
  with `No backend type associated with device type cpu`, **not one copy was
  ever made**, and the announcement at activation went on promising that
  losing a machine would cost at most one interval. The failure was reported —
  a warning per round — but the promise was louder and came first.

  Bytes now travel on a **gloo** subgroup, opened once at activation and
  reused. On a job that is already gloo the default group carries host tensors
  perfectly well and no second group is made. Where neither is possible,
  replication is declared **off at activation**, in the same message that
  would otherwise have promised it — because a run that is not protected
  should be told once, at the start, rather than a warning at a time into a
  log nobody is reading.

  Verified on the same hardware after the change: six rounds out of six, and
  both disks holding the peer's copy where before they held nothing.

  Nothing on CPU was affected, which is exactly why nothing caught it: the
  four-scenario container bench runs on gloo, where the same code is correct.
  The backend was the one variable it could not vary.

- **A bucket was a backup you could not resume from, and the documentation
  said otherwise.** Moonclip's remote support was push-only, so the step to
  resume from was read from the *local* manifest. On a six-node bench a node
  whose disk had been replaced started from scratch with its own data sitting
  in the bucket, and took every other rank with it, since a resume is agreed at
  the oldest step everyone holds. Fixed in Moonclip; Ravex now fills an empty
  store from the remote before deciding where to resume. The runtime warning
  that used to recommend S3 for a problem S3 did not solve was corrected in the
  same pass.
- **One rank disabling itself no longer hangs the other seven.** A failed
  checkpoint called `_disable`, which is per process: a full disk on one node
  of eight turned that rank off while the rest stayed on. At the next
  checkpoint the seven entered `collect_state` — a collective — and the eighth
  returned at the first line and ran ahead into the next forward. The seven
  then waited for a participant that never came, and NCCL takes half an hour to
  say so, with all eight GPUs allocated and billing throughout. Not a fast
  error, an expensive hang. The verdict is now taken once, by everyone, and
  everyone acts on it. A backend that is merely unavailable is reported rather
  than latching the runtime off.

- **After a reshuffle every copy was present and none was used.** The ring
  addresses a peer **by rank**, but a copy travels **with the disk** it was
  written to. Move the nodes round by one position and each rank comes up
  sitting on the copy of its own store — complete, and unreachable, because
  the peer that used to hold it is now elsewhere holding somebody else's. Six
  intact copies bought nothing, and the run started from scratch with the
  bytes under its feet. A rank without a store now looks for a copy of itself
  on its own disk first: a local file copy, no pairing and nothing on the
  wire. It is promoted only when the history it belongs to is unambiguous —
  named by the stores that survived, or, when none did, agreed among the
  copies themselves. A copy from an older run is refused, because resuming
  half the shards from one training history and half from another is a wrong
  model and a silent one.

### Testing

- **Two scripts for the replication transfer**, in `integration/scripts/`, both
  running two gloo processes with no GPU and no rented machine — the path was
  measured at 529 MB/s over loopback and 562 MB/s over real TCP between
  containers, so whatever binds it can be studied on a laptop.

  `measure_replication_transfer.py` times the transfer against the two bounds
  it has to be read against: the wire carrying the same volume with no file
  touched, and the disk delivering the store with nothing sent. When the
  transfer sits far below both, its `phases` arm says which step is spending
  the time. That is how the 48% came off.

  `verify_replication_transfer.py` sends a deliberately awkward store — a
  zero-length file, a one-byte file, a file exactly one chunk long, another one
  byte past the boundary, nested directories — and compares the arrival with
  the source by hash. The unit tests drive `StoreWriter` in one process; this
  is the only thing that exercises `exchange_stores` between two of them.

- **A multi-machine bench**, `integration/multinode/`. One container per rank,
  because the question is which ranks can see which directory and ranks on one
  machine all see the same one — `torchrun --nproc_per_node=6` makes six
  processes, not six machines. Four scenarios: shared storage, split storage,
  a machine replaced with an empty disk, and the nodes coming back in a
  different order. It prints what each disk holds before the resume, so a run
  can tell "the data was gone" from "the data was there and nobody looked".

  It is the first end-to-end exercise of both the shared-storage path and the
  peer replication, and it earned its keep on its first honest run by finding
  the reshuffle defect fixed above — which no unit test could have found,
  because every piece involved was correct on its own.

  Worth knowing if you extend it: `--init` is load-bearing. A round ends with
  the training script sending itself SIGKILL, and the kernel discards a
  SIGKILL aimed at PID 1 from inside its own namespace when PID 1 has no
  handler. Without an init process the script runs to completion and the bench
  reports six happy nodes having proved nothing.

### Documentation

- **The multi-machine story is written down.** It had never been: `multi-node`,
  `nnodes` and `NFS` appeared nowhere in `docs/`, the README or the sources,
  and a runtime warning is not a substitute for a page you can read before
  starting a job. See *More than one machine* in
  [docs/how-it-works.md](docs/how-it-works.md) and
  [docs/configuration.md](docs/configuration.md).
- **Keeping the checkpoints after a run ends is the user's**, stated as such,
  together with where to look: a sharded model has no checkpoint at exit, so
  the newest thing worth copying off is the last periodic one.

## 0.0.3 — 2026-08-18

**No changes to the library.** `git diff v0.0.2..v0.0.3 -- ravex/` is empty: the
package you install is byte-for-byte the 0.0.2 one. This release exists to carry
the packaging fix below and to put the release pipeline through a real
publication for the first time, which is a thing worth knowing about a version
before you wonder what it changed.

### Fixed

- **The source archive contains the changelog again.** Setuptools takes the
  readme and the licences from `pyproject.toml` but has no field for a changelog,
  so `ravex-0.0.2.tar.gz` shipped without one — the sdist being exactly the copy
  a distribution packager or an auditor reads, and the one that survives if the
  repository does not. A line of `MANIFEST.in` fixes it; this is the first
  release built with it, and the archive was checked rather than assumed.

### Infrastructure

Not shipped, but this is the release where CI started meaning something. Every
job had been failing: `--index-url` for the CPU torch wheels *replaces* PyPI
instead of adding to it, so pip could not find the build backends torch's own
dependencies need and the six interpreter jobs died in six seconds each. The
integration job hit the ten-minute runner limit to the second, and now runs in
under five with the framework tests split into a job of their own. One unit test
asserted Windows path semantics on a POSIX interpreter and had never run
anywhere it could fail.

## 0.0.2 — 2026-08-17

First release on PyPI: `pip install ravex`, or `pip install "ravex[moonclip]"` on
Linux for the delta-tracking engine. Alpha, and the limits below are the part
worth reading before you rely on it.

### What it does

Transparent checkpoint and resume for PyTorch training: no change to your script,
not one import. A killed run, restarted with the same command, continues with the
same weights, optimizer moments, LR schedule, AMP loss scale, RNG state and
position in the dataset. The test suite asserts the strong form — a run killed at
step 20 and resumed produces losses bit-identical, step by step, to the run that
was never interrupted.

Verified: plain loops, gradient accumulation, LR schedulers, AMP, `num_workers >
0`, DDP over NCCL, FSDP1 and FSDP2, and a killed `torchrun` job resuming on every
rank. The CUDA paths were last exercised on 8× RTX 5060 Ti with torch 2.12/cu130.

### Added

- **Per-rank sharded checkpoints** (`sharded_checkpoints: per_rank`). Every rank
  writes its own shard into its own store instead of gathering the whole state on
  rank 0. On a 1.48B model with Adam, collecting the state went from 15.6 s to
  1.5 s, and peak host memory from 18.1 GiB on rank 0 to 6.1 GiB on every rank
  alike. The default stays `gather`, because per-rank shards only resume at the
  world size that wrote them and losing that is not something you should acquire
  by upgrading.
- **The per-checkpoint log line reports where its time went**, not just the total:
  `handed off in <total> (collect …, flatten …, store …)`, or `copy`/`queue` on the
  `torch_save` backend. A handoff is time the training loop stands still, and the
  total alone never says which phase to look at — the last investigation of a slow
  one cost four experiments that each ruled out the wrong suspect.

### Fixed

- **The `torchrun` launcher no longer starts a runtime.** It imports torch to
  parse its own arguments, so it came through the autoloader like everything else:
  a run with eight ranks announced nine runtimes, the extra one being a process
  that never trains. Harmless in practice — it holds no model, so it never
  reached the storage backend — but harmless by construction rather than by
  design.
- **The version was declared in two places** and diverged at the first bump: the
  CLI announced 0.1.0 while the package was 0.2.0. `ravex/__init__.py` is the only
  source now, and the release refuses to publish a tag that disagrees with it.

### Known limits

These are choices, not defects, and each one costs something specific.

- **No final checkpoint at exit for a sharded model.** Shutdown is exactly where
  ranks stop being in lockstep, and a collective nobody else joins does not raise
  — it hangs. Losing the last few steps is a bounded cost; a hang on rented
  hardware is not. Set `checkpoint_every` accordingly.
- **`IterableDataset` position is not replayed.** There is no index sampler, so
  the position in the stream cannot be reproduced. Everything else is restored.
- **With HuggingFace `Trainer` or Lightning, state restoration is exact but replay
  is not.** Both iterate the dataloader on their own schedule and consume the
  global RNG around the loop, so a resumed run continues correctly from the
  checkpointed state and then sees a different shuffle. Plain loops, DDP and FSDP
  are bit-exact with randomness on; this is a framework-interaction limit.
- **Your loop's bounds are still yours.** A resumed script runs its own
  `for epoch in range(N)` from the top and has no idea 3000 steps already
  happened. Set `max_steps` and Ravex ends the run at the right step however many
  times the process restarted.
- **`auto_wrap_policy` is not optional for FSDP1** at real sizes: without it the
  model is one flat unit and every rank materialises it whole in the forward pass.
  A 1.5B model OOMs on eight 16 GiB cards.
