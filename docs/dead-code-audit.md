# Dead code: what the tools can prove (GPU-568)

GPU-568 asks for half the codebase to go. This audit answers the narrower
question that has to come first: which symbols nothing calls, and which lines
the unit suite never runs. The answer is not half, and the difference matters:
most code the unit suite never executes is the distributed half, which has
tests of its own in `tests/distributed` and cannot run on this Windows host.

## What was measured

The commit is `0ea7f38` (`git rev-parse --short HEAD`, 2026-12-01). The working
tree was dirty while this ran, with uncommitted GPU-568 edits to the package
and four new `tests/unit/test_properties_*.py` files (the tree changed again
during the audit, which is exactly why it is not the baseline), so every
Vulture and reference figure below was taken from a clean `git archive` export
of `HEAD`, not from the moving tree. The `.coverage` file
is the one already in the repository: its own timestamp is
`2026-12-02T22:39:26`, it was written by the unit suite from that dirty tree,
and its per-file numbers in Table 3 therefore describe that tree. The
difference is the uncommitted work, not a different package.

Commands, all run with the repository's venv:

- `.venv/Scripts/python.exe -m vulture ravex --min-confidence 60`
- `.venv/Scripts/python.exe -m vulture ravex --min-confidence 40`
- `.venv/Scripts/python.exe -m coverage report --sort=cover`
- `.venv/Scripts/python.exe -m coverage json -o <tempfile>`

Both Vulture runs printed the same 28 findings. There is no 40%-confidence
finding; the 60% list is the whole list, which is why Tables 1 and 2 together
account for all of it. Reference checking was one whole-word grep per name
across every text file in the repository (`ravex/`, `tests/`, `bench/`,
`integration/`, `examples/`, `docs/`, `README.md`, `CHANGELOG.md`,
`pyproject.toml`), plus an explicit look for the dynamic forms: `getattr` with
a string, `importlib`/`__import__`, string keys in dictionaries, `__all__`,
CLI subcommands, and documentation mentions.

Two limits are worth stating because they bound every conclusion. Vulture's
package-wide pass is name-based: a method whose name is also used on another
class is not flagged, so Table 1 is a lower bound on unreferenced methods, not
an upper bound on dead code. Coverage measures `tests/unit` only; a line it
misses may be exercised by `tests/distributed` or `integration/`, neither of
which ran and neither of which can produce a verdict on Windows.

## Table 1 - flagged and truly unreferenced

`LOC` is the physical length of the definition; for an attribute it is the
assignment line, and for `_pinned` the three assignments.

| Symbol | Definition | LOC | Evidence it is unreferenced | Verdict |
|---|---|---|---|---|
| `__dir__` | `ravex/__init__.py:65` | 5 | The only hit is the definition; no test calls `dir(ravex)`, and it is not in `__all__` (it returns `__all__`). | Keep: Python calls a module's `__dir__` for `dir()` and editor completion; removing it re-exposes the imports it hides (GPU-308). |
| `PROVENANCE_NAMES` | `ravex/_dist/identity.py:42` | 6 | One hit, the definition. No `__all__`, no doc or changelog mention, no string-key or `getattr` lookup. | **Delete (GPU-568).** No caller, private module, and the integer codes it names stay because `local_run_id()` returns them. |
| `_pinned` | `ravex/_registry.py:136`, `:204-210`, `:213` | 9 | Three writes, zero reads. | Keep: the tuple is the strong reference that keeps the last checkpoint's objects alive until `release_pins()`; being unread is the mechanism, not an accident (`_registry.py:185-202`). |
| `_hosting` | `ravex/_runtime.py:283`, `:2601` | 2 | Two writes, zero reads. | Keep this pass: the only handle to the elected rendezvous server (`Popen`, `start_new_session=True`); dropping it changes nothing observable, but a shutdown path may want it. |
| `__cause__` | `ravex/_runtime.py:2858` | 1 | One write, zero reads. | Keep: exception chaining, read by `traceback`, not by Ravex. |
| `_last_lr` | `ravex/_runtime.py:3546` | 1 | One write, zero reads in the repository. | Keep: torch's `_LRScheduler.get_last_lr()` reads it. |
| `frame`, `signum` | `ravex/_runtime.py:4622` | 1 | Handler parameters, never used in the body. | Keep: `signal.signal` calls the handler with exactly these two arguments. |
| `total_size` | `ravex/_sampler.py:426` | 1 | One write, zero reads in the repository. | Keep: torch's `DistributedSampler.__iter__` reads `self.total_size` for its padding and slicing. |

## Table 2 - flagged but alive

None of these is in `ravex/__init__.py`'s `__all__`. They are internal helpers
whose callers are tests (and, for `DEFAULT_MIN_ROUNDS`, a benchmark); the
reference given is the one that would have to disappear before the symbol
became a candidate.

| Symbol | Definition | Kept by |
|---|---|---|
| `reset_rounds` | `ravex/_dist/agreement.py:122` | `tests/unit/test_dist_agreement.py:33` |
| `announce_join` | `ravex/_dist/elastic.py:150` | `tests/distributed/test_dist_elastic_membership_nodes.py:59` |
| `pending_join` | `ravex/_dist/elastic.py:162` | `tests/distributed/test_dist_elastic_membership_nodes.py:46` |
| `topology_decision` | `ravex/_dist/elastic.py:176` | `tests/unit/test_dist_elastic_membership.py:60` |
| `regroup` | `ravex/_dist/elastic.py:391` | `tests/distributed/test_dist_elastic_remesh_nodes.py:75` |
| `DEFAULT_MIN_ROUNDS` | `ravex/_dist/outer.py:134` | `bench/round_steps_auto.py:125` (import), `:247` (use) |
| `wire_bits` | `ravex/_dist/quant.py:84` | `tests/unit/test_dist_quant.py:92` |
| `roundtrip` | `ravex/_dist/quant.py:225` | `tests/unit/test_dist_quant.py:29` |
| `machine_of` | `ravex/_dist/replication.py:81` | `tests/unit/test_dist_replication.py:74` |
| `sources_needed` | `ravex/_dist/reshard.py:250` | `tests/unit/test_dist_reshard.py:120` |
| `crossing_bytes` | `ravex/_dist/reshard.py:368` | `tests/unit/test_dist_reshard_locality.py:217` |
| `contiguous_homes` | `ravex/_dist/reshard.py:395` | `tests/unit/test_dist_reshard_locality.py:35` |
| `most_sources_held` | `ravex/_dist/reshard.py:437` | `tests/unit/test_dist_reshard_locality.py:242` |
| `missing_from` | `ravex/_interop/dcp.py:189` | `tests/unit/test_interop_dcp.py:94` |
| `understood` | `ravex/_interop/foreign.py:84` | `tests/unit/test_interop_foreign.py:205` |
| `confirm_stage` | `ravex/_interop/foreign.py:246` | `tests/unit/test_interop_foreign.py:234`; `integration/frameworks/check_zero_convert.py:60` |

## Table 3 - what the unit suite never executes

From `coverage report --sort=cover`, re-sorted by missed statements. `Dist.`
says which `tests/distributed` or `integration/` file is the one named for the
subject; `none` means the unit suite is the only suite that mentions it.

| File | Missed stmts | Missed branches | Dist. |
|---|---:|---:|---|
| `ravex/_runtime.py` | 1361 | 770 | `test_outer_train_loop_nodes.py`, `test_emergency_checkpoint_nodes.py`, `test_sigterm_process.py`; `integration/` |
| `ravex/_dist/exchange.py` | 561 | 250 | `test_dist_exchange_nodes.py`, `test_dist_round_nodes.py`, `test_dist_regions_nodes.py` |
| `ravex/_dist/replication.py` | 231 | 120 | `test_dist_replication_ring_nodes.py`, `test_dist_replication_sockets.py` |
| `ravex/_dist/rendezvous.py` | 190 | 110 | `test_outer_rendezvous_nodes.py`, `test_dist_elastic_rendezvous_nodes.py` |
| `ravex/_dist/collectives.py` | 177 | 204 | `test_dist_multinode_nodes.py`, `test_emergency_checkpoint_nodes.py` |
| `ravex/_dist/membership.py` | 166 | 156 | `test_dist_join_nodes.py`, `test_dist_elastic_membership_nodes.py` |
| `ravex/_registry.py` | 115 | 182 | none |
| `ravex/_dist/quant_tilelang.py` | 67 | 18 | none; `tests/unit/test_dist_quant_kernel.py` skips without CUDA and TileLang |
| `ravex/_sampler.py` | 61 | 64 | none (`integration/scripts/train_hf.py` uses it, but is a script) |
| `ravex/_backends.py` | 61 | 132 | none |
| `ravex/_cli.py` | 59 | 48 | none |
| `ravex/_resume.py` | 51 | 186 | `integration/test_process_restart.py`, `test_fsdp.py`, `test_cuda.py` |
| `ravex/_patches.py` | 46 | 70 | `test_dist_multinode_nodes.py` |
| `ravex/_dist/elastic.py` | 43 | 20 | `test_dist_elastic_grow_end_to_end.py`, `_membership_nodes.py`, `_prestage.py`, `_remesh_nodes.py` |
| `ravex/_import.py` | 43 | 88 | none |
| `ravex/_ship.py` | 40 | 80 | none |
| `ravex/_contamination.py` | 32 | 40 | none |
| `ravex/_dist/report.py` | 31 | 76 | none |
| `ravex/_interop/convert.py` | 27 | 64 | none (`integration/frameworks/check_zero_convert.py` is a script) |
| `ravex/__init__.py` | 22 | 80 | none |
| `ravex/_dist/transport.py` | 21 | 98 | none |
| `ravex/_dist/agreement.py` | 19 | 24 | `test_dist_agreement_nodes.py` |
| `ravex/_dist/ddp_buckets.py` | 18 | 14 | `test_ddp_buckets_nodes.py` |
| `ravex/_interop/zero.py` | 18 | 140 | none (`integration/frameworks/` drives it) |
| `ravex/metrics.py` | 17 | 102 | none |
| `ravex/_interop/dcp.py` | 16 | 14 | none |
| `ravex/_memory.py` | 16 | 8 | none |
| `ravex/_dist/outer.py` | 16 | 116 | `test_outer_train_loop_nodes.py` |
| `ravex/_pretraining.py` | 16 | 112 | none |
| `ravex/_config.py` | 15 | 354 | none |
| `ravex/_rank_rng.py` | 9 | 10 | none |
| `ravex/_dist/identity.py` | 8 | 12 | none |
| `ravex/_frameworks.py` | 8 | 66 | none |
| `ravex/_runs.py` | 6 | 18 | none |
| `ravex/_audit.py` | 5 | 34 | none |
| `ravex/_dist/quant.py` | 5 | 14 | none |
| `ravex/_safe_load.py` | 4 | 4 | none |
| `ravex/_interop/foreign.py` | 4 | 42 | `integration/frameworks/` |
| `ravex/runs.py` | 4 | 12 | none |
| `ravex/_interop/export.py` | 2 | 50 | none |
| `ravex/_goodput.py` | 2 | 10 | none |
| `ravex/_interop/resume.py` | 1 | 32 | none |
| `ravex/_precision.py` | 1 | 44 | none |

The suite never enters 68 functions at all (1,867 physical lines). They are
concentrated in the outer/elastic/emergency/signal paths of `_runtime.py` (45
functions) and in `_dist/replication.py` (the `RingLink` handshake and
`_exchange_over_collectives`, 189 lines), which is exactly what the Linux
distributed suite exists for. The ones with no test named for them are
`_nvml_sampler.sample` (needs NVML), the TileLang `program.quant` /
`fast_log2_ceil` / `fast_pow2` (the kernel test skips without CUDA and
TileLang), and `_dist/quant_tilelang`'s compile path. None of them is in Table
1: the package-wide pass does not flag any of them, so each name is used
somewhere in `ravex/`; they are untested, not obviously uncalled.

## The arithmetic

- 12,070 statements in `ravex/`, the `.coverage` TOTAL. 3,686 of them
  (30.5%) never ran under `tests/unit`.
- 28 Vulture findings, 25 distinct symbols. 16 are alive by an in-repo call
  site (Table 2); 9 have no reference at all (Table 1).
- Of those 9, eight are kept for a reason the linter cannot see: a module
  protocol hook, a retention tuple, an exception cause, a torch scheduler
  attribute, two signal-handler parameters, and a torch sampler attribute.
- **Genuine deletion candidate: one symbol, `PROVENANCE_NAMES`, 6 physical
  lines and one statement.** That is 1/12,070 = 0.008% of the statements, or
  6/26,218 = 0.023% of the package's physical lines. Even counting the 2-line
  `_hosting` as well, it is 8 lines, still about 0.03%.
- The honest headline is therefore not "half the codebase". It is that 73% of
  the unit suite's blind spot is the six modules that carry the distributed
  paths (2,686 of 3,686 missed statements), which have their own Linux tests,
  and the only thing nothing references is one mapping from provenance codes
  to names that no log line ever printed. Deleting more than that (the
  TileLang kernels, the emergency path, the interop readers) would not be a
  dead-code cleanup; it would be dropping a feature, and needs its own GPU
  issue.
