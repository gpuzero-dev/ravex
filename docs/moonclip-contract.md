# Ravex ↔ Moonclip Contract

This document defines the runtime contract between Ravex (`ravex/_backends.py`)
and Moonclip. It exists so both repositories can evolve independently without
forcing a `MOONCLIP_FLOOR` bump for every additive feature.

## Versioning

| Constant | Current value | Purpose |
| --- | --- | --- |
| `MOONCLIP_FLOOR` | `(0, 5, 0)` | Hard minimum version enforced at activation and backend construction (`MoonclipTooOld`). Matches `ravex[moonclip]` in `pyproject.toml`. |
| `MOONCLIP_PROTOCOL_VERSION` | `1` | Incompatible wire/API protocol generation. Optional `moonclip.PROTOCOL_VERSION` (int) overrides the inferred default. |

Bumping `MOONCLIP_FLOOR` is reserved for security fixes, incompatible store
format changes, or breaking changes to the required API below. New optional
features MUST be exposed as negotiated capabilities in `MoonclipCapabilities`.

## Required API (core)

When Moonclip is installed and meets `MOONCLIP_FLOOR`, Ravex requires:

Module symbols:
- `MoonclipManager`
- `flatten_state_dict(state, prefix, ...)`
- `unflatten_state_dict(raw)`

`MoonclipManager` methods:
- `save_tensors(step=..., tensors=..., metadata=..., ...)`
- `list_snapshots()`
- `load_latest()`
- `load(snapshot_id)`
- `flush()`

Missing core symbols or a version below `MOONCLIP_FLOOR` raise
`MoonclipTooOld` or report missing items in `MoonclipCapabilities.missing_required()`.
Ravex does **not** silently fall back to `torch_save` when Moonclip is installed
but too old, or when `storage` is remote.

## Optional Negotiated Capabilities (`MoonclipCapabilities`)

`probe_moonclip_capabilities(moonclip)` inspects the module and
`MoonclipManager` once (never raising on optional attributes). For compiled
PyO3/Rust callables whose `inspect.signature` is opaque (`ValueError`/`TypeError`),
keyword-argument probes default to `meets_floor` so native extensions are not
silently downgraded.

| Capability | Detection | Behavior when absent |
| --- | --- | --- |
| `window_cadence` | `MoonclipManager.wants` and `.cadence` | Disables `saves_every_step`; saves on `checkpoint_every` cadence |
| `save_full_flag` | `save_tensors` accepts `full` | Calls `save_tensors` without `full=` |
| `describe_metadata` | `moonclip.describe_state_dict` and `MoonclipManager.load_tensors` | `describe_step()` returns `None` (reshard falls back to `load_step()`) |
| `pin` | `MoonclipManager.pin` | `pin()` returns `False` |
| `remote_steps` | `MoonclipManager.remote_steps` | `known_checkpoints()` skips remote-step filtering |
| `remote_restore` | `MoonclipManager.restore_from_remote` | `restore_from_remote()` returns `False` |
| `sync_prefix` | `MoonclipManager.sync_prefix` | Telemetry does not use prefix upload |
| `describe_snapshot` | `MoonclipManager.describe` | `fingerprint()` returns `(None, "unavailable")` |
| `merge_now` | `MoonclipManager.merge_now` | `consolidate()` flushes without forcing a merge |
| `keep_every` | `MoonclipManager.compact`, of the same release | `keep_every` is not passed, with a warning: no checkpoint is kept for good |
| `device_staging` | `flatten_state_dict` accepts `as_tensors` | `prefers_device_tensors = False`; flattens without `as_tensors=True` |

Run `ravex status` to inspect the negotiated capability summary in the
`moonclip_cap` line.

## Wire & Safety Invariants

1. **Plain-data-only restore**: `unflatten_state_dict` must construct plain
   Python/tensor data only (no arbitrary pickle code execution from untrusted
   checkpoint bytes).
2. **Synchronous shadow copy**: `save_tensors` with `as_tensors=True` must
   complete its host shadow copy before returning so the next training step
   cannot mutate live parameter memory while the background writer reads it.
3. **Backpressure observability**: `last_queue_wait()` separates writer
   backpressure from shadow-copy time in checkpoint phase timings.
4. **Remote credentials via environment**: Ravex never passes cloud secret keys
   to `MoonclipManager`; Moonclip resolves credentials from environment
   variables or host instance profiles/roles.
5. **No direct `manifest.json` reads for fingerprints**: Audit fingerprints
   always go through `MoonclipManager.describe()` so they synchronize with the
   writer (avoiding Windows rename failures).

## Adding Future Features

1. Add the symbol/kwarg in Moonclip (no `MOONCLIP_FLOOR` bump needed unless
   unsafe or format-breaking).
2. Add a field to `MoonclipCapabilities`, probe it in
   `probe_moonclip_capabilities()`, and guard the call site in
   `MoonclipBackend`.
3. Add a unit test in `tests/unit/test_moonclip_contract.py` verifying both the
   present and absent capability paths.
