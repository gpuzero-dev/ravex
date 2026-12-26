"""Unit tests for automatic in-run OOM recovery (GPU-591)."""

from __future__ import annotations

import json
import threading
import time
import types
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import ravex
from ravex._backends import TorchSaveBackend
from ravex._config import RavexConfig
from ravex._oom import (
    OOMLadderState,
    OOMRecoveryController,
    RUNG_ORDER,
    _PeerOOM,
    batch_size_of,
    configure_cuda_allocator,
    is_oom_error,
    parse_oom_shortfall_bytes,
    split_batch,
)
from ravex._runtime import RavexRuntime, reset_runtime


def _rel_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    denom = max(float(a.abs().max().item()), float(b.abs().max().item()), 1e-12)
    return float((a - b).abs().max().item()) / denom


def _make_block_model(dtype: torch.dtype = torch.float64) -> nn.Module:
    class Block(nn.Module):
        def __init__(self, width: int) -> None:
            super().__init__()
            self.lin = nn.Linear(width, width, dtype=dtype)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + torch.tanh(self.lin(x))

    class Net(nn.Module):
        def __init__(self, width: int = 8) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([Block(width) for _ in range(3)])
            self.head = nn.Linear(width, 2, dtype=dtype)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for block in self.blocks:
                x = block(x)
            return self.head(x)

    return Net()


def _make_simple_model(dtype: torch.dtype = torch.float64) -> nn.Module:
    return nn.Linear(8, 2, dtype=dtype)


def _make_dataset(n: int = 32, dtype: torch.dtype = torch.float64) -> TensorDataset:
    gen = torch.Generator().manual_seed(123)
    x = torch.randn(n, 8, generator=gen, dtype=dtype)
    y = torch.randn(n, 2, generator=gen, dtype=dtype)
    return TensorDataset(x, y)


def _read_status(store_dir: Path) -> dict:
    return json.loads((store_dir / "status.json").read_text(encoding="utf-8"))


def _snapshot_params(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: p.detach().clone() for name, p in model.named_parameters()}


class _FakeStore:
    """Thread-safe minimal key-value store matching PyTorch's Store API."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._data: dict[str, bytes] = {}
        self._cv = threading.Condition(self._lock)

    def set(self, key: str, value: bytes) -> None:
        with self._cv:
            self._data[key] = bytes(value)
            self._cv.notify_all()

    def get(self, key: str) -> bytes:
        with self._lock:
            return self._data[key]

    def multi_get(self, keys: list[str]) -> list[bytes]:
        with self._lock:
            return [self._data[k] for k in keys]

    def check(self, keys: list[str]) -> bool:
        with self._lock:
            return all(k in self._data for k in keys)

    def wait(self, keys: list[str], timeout) -> None:
        deadline = threading.Event()
        seconds = timeout.total_seconds()
        import time

        end = time.monotonic() + seconds
        with self._cv:
            while not all(k in self._data for k in keys):
                rem = end - time.monotonic()
                if rem <= 0:
                    raise TimeoutError("wait timed out")
                self._cv.wait(timeout=rem)
        del deadline

    def delete_key(self, key: str) -> bool:
        with self._lock:
            return self._data.pop(key, None) is not None


def _run_as_ranks(*threads: threading.Thread) -> None:
    """Run the threads as the ranks they are named after.

    Patched once, around all of them: ``patch`` swaps a module global, so one
    in each thread gives both the rank of whichever patched last, and each then
    waits for an answer nobody posts.
    """

    def context() -> tuple[bool, int, int]:
        return True, int(threading.current_thread().name), len(threads)

    with patch("ravex._oom._distributed_context", context):
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)


@pytest.fixture(autouse=True)
def _clean_runtime():
    yield
    reset_runtime()


def test_config_oom_env_and_validation(monkeypatch):
    monkeypatch.setenv("RAVEX_OOM_RECOVERY", "0")
    monkeypatch.setenv("RAVEX_SPLIT_ON_OOM", "true")
    monkeypatch.setenv("RAVEX_OOM_MEMORY_MARGIN", "0.25")
    cfg = RavexConfig.load()
    assert cfg.oom_recovery is False
    assert cfg.split_on_oom is True
    assert cfg.oom_memory_margin == pytest.approx(0.25)

    monkeypatch.setenv("RAVEX_OOM_MEMORY_MARGIN", "1.5")
    bad = RavexConfig.load()
    assert bad.oom_memory_margin == pytest.approx(0.10)
    assert any("oom_memory_margin" in p for p in bad.problems)


def test_is_oom_error_and_shortfall_parser():
    oom_cls = getattr(torch, "OutOfMemoryError", RuntimeError)
    assert is_oom_error(oom_cls("CUDA out of memory. Tried to allocate 512.00 MiB"))
    assert is_oom_error(RuntimeError("CUDA error: out of memory"))
    assert is_oom_error(_PeerOOM("peer"))
    assert not is_oom_error(ValueError("bad input"))
    assert parse_oom_shortfall_bytes("Tried to allocate 2.00 GiB") == 2 * 1024**3
    assert parse_oom_shortfall_bytes("Tried to allocate 512 MiB") == 512 * 1024**2
    assert parse_oom_shortfall_bytes("no size here") == 0


def test_batch_size_and_split_batch():
    x = torch.arange(16).view(4, 4)
    y = torch.arange(4)
    assert batch_size_of((x, y)) == 4
    assert batch_size_of({"x": x, "y": y}) == 4

    pieces = split_batch((x, y), 2)
    assert pieces is not None and len(pieces) == 2
    assert torch.equal(pieces[0][0], x[:2])
    assert torch.equal(pieces[1][1], y[2:])

    assert split_batch((x, y), 8) is None
    assert split_batch((x[:3], y[:3]), 2) is None
    assert split_batch(torch.tensor([1, 2, 3]), 2) is None


def test_backward_oom_enables_activation_checkpointing_bit_identical(tmp_path):
    ds = _make_dataset(24)

    def run_once(store_dir: Path, inject_once: bool) -> tuple[dict[str, torch.Tensor], int]:
        state = {"fired": False, "params": {}, "steps": 0}

        @ravex.train_loop(
            backend="torch_save",
            storage={"path": str(store_dir)},
            checkpoint_every=2,
            max_steps=6,
            resume=False,
            announce=False,
            metrics=False,
            oom_recovery=True,
        )
        def train():
            torch.manual_seed(7)
            model = _make_block_model()
            opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
            loader = DataLoader(ds, batch_size=4, shuffle=False)
            for x, y in loader:
                opt.zero_grad()
                loss = F.mse_loss(model(x), y)
                if inject_once and not state["fired"] and ravex.step() == 2:
                    state["fired"] = True
                    raise torch.OutOfMemoryError(
                        "CUDA out of memory. Tried to allocate 128.00 MiB"
                    )
                loss.backward()
                opt.step()
            state["params"] = _snapshot_params(model)
            state["steps"] = ravex.step()

        train()
        return state["params"], state["steps"]

    baseline_params, baseline_steps = run_once(tmp_path / "base", inject_once=False)
    rec_store = tmp_path / "rec"
    rec_params, rec_steps = run_once(rec_store, inject_once=True)

    assert rec_steps == baseline_steps == 6
    for name in baseline_params:
        assert _rel_diff(baseline_params[name], rec_params[name]) < 1e-12
    status = _read_status(rec_store)
    assert status["state"] == "finished"
    assert status["oom_rungs"] == ["activation_checkpointing"]


@pytest.mark.parametrize("oom_at", [8, 9, 11])
def test_oom_while_accumulating_repeats_the_whole_cycle(tmp_path, oom_at):
    """The gradients of the batches before the OOM are dropped with it, so
    those batches have to come back too, at the start of a cycle."""
    ds = _make_dataset(48)

    def run_once(store_dir: Path, inject: bool) -> dict[str, torch.Tensor]:
        state = {"fired": False, "drawn": 0, "params": {}}

        @ravex.train_loop(
            backend="torch_save",
            storage={"path": str(store_dir)},
            checkpoint_every=100,
            max_steps=6,
            resume=False,
            announce=False,
            metrics=False,
        )
        def train():
            torch.manual_seed(7)
            model = _make_block_model()
            opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
            for i, (x, y) in enumerate(DataLoader(ds, batch_size=2, shuffle=False)):
                drawn, state["drawn"] = state["drawn"], state["drawn"] + 1
                if inject and drawn == oom_at and not state["fired"]:
                    state["fired"] = True
                    raise torch.OutOfMemoryError("CUDA out of memory.")
                # Dropout, so that a wrong RNG shows in the weights as well.
                out = F.dropout(model(x), 0.5)
                (F.mse_loss(out, y) / 4).backward()
                if (i + 1) % 4 == 0:
                    opt.step()
                    opt.zero_grad()
            state["params"] = _snapshot_params(model)

        train()
        assert state["fired"] == inject
        return state["params"]

    baseline = run_once(tmp_path / "base", inject=False)
    recovered = run_once(tmp_path / "rec", inject=True)
    for name in baseline:
        assert _rel_diff(baseline[name], recovered[name]) < 1e-12


def test_optimizer_step_oom_rolls_back_to_disk_checkpoint(tmp_path, monkeypatch):
    ds = _make_dataset(24)

    # The OOM comes right after the first save was handed to the writer thread:
    # a slow write is what makes the recovery look while it is still going.
    write = TorchSaveBackend._write

    def slow_write(self, *args):
        time.sleep(0.3)
        write(self, *args)

    monkeypatch.setattr(TorchSaveBackend, "_write", slow_write)

    def run_once(store_dir: Path, inject_once: bool) -> tuple[dict[str, torch.Tensor], int]:
        state = {"fired": False, "params": {}, "steps": 0}

        @ravex.train_loop(
            backend="torch_save",
            storage={"path": str(store_dir)},
            checkpoint_every=2,
            max_steps=6,
            resume=False,
            announce=False,
            metrics=False,
            oom_recovery=True,
        )
        def train():
            torch.manual_seed(11)
            model = _make_block_model()
            opt = torch.optim.AdamW(model.parameters(), lr=1e-2)

            if inject_once:
                def flaky_hook(_opt, _args, _kwargs):
                    if not state["fired"] and ravex.step() == 2:
                        state["fired"] = True
                        with torch.no_grad():
                            next(model.parameters()).add_(999.0)  # corrupt in-memory weight
                        raise torch.OutOfMemoryError(
                            "CUDA out of memory. Tried to allocate 256.00 MiB"
                        )

                opt.register_step_pre_hook(flaky_hook)

            loader = DataLoader(ds, batch_size=4, shuffle=False)
            for x, y in loader:
                opt.zero_grad()
                loss = F.mse_loss(model(x), y)
                loss.backward()
                opt.step()
            state["params"] = _snapshot_params(model)
            state["steps"] = ravex.step()

        train()
        return state["params"], state["steps"]

    baseline_params, baseline_steps = run_once(tmp_path / "base", inject_once=False)
    rec_store = tmp_path / "rec"
    rec_params, rec_steps = run_once(rec_store, inject_once=True)

    assert rec_steps == baseline_steps == 6
    for name in baseline_params:
        assert _rel_diff(baseline_params[name], rec_params[name]) < 1e-12
    status = _read_status(rec_store)
    assert status["state"] == "finished"
    assert status["oom_rungs"] == ["activation_checkpointing"]


def test_optimizer_step_oom_without_checkpoint_stops_cleanly(tmp_path):
    store = tmp_path / "no_ckpt"
    ds = _make_dataset(16)

    @ravex.train_loop(
        backend="torch_save",
        storage={"path": str(store)},
        checkpoint_every=10,
        max_steps=4,
        resume=False,
        announce=False,
        metrics=False,
        oom_recovery=True,
    )
    def train():
        torch.manual_seed(0)
        model = _make_block_model()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)

        def oom_hook(_opt, _args, _kwargs):
            with torch.no_grad():
                next(model.parameters()).add_(123.0)
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 1.00 GiB")

        opt.register_step_pre_hook(oom_hook)
        loader = DataLoader(ds, batch_size=4, shuffle=False)
        for x, y in loader:
            opt.zero_grad()
            F.mse_loss(model(x), y).backward()
            opt.step()

    with pytest.raises(torch.OutOfMemoryError):
        train()

    status = _read_status(store)
    assert status["state"] == "failed"
    assert status["failure"]["reason"] == "oom_in_optimizer_step_without_checkpoint"
    assert status["failure"]["phase"] == "optimizer_step"


def test_split_on_oom_false_skips_split_and_exhausts_cleanly(tmp_path):
    store = tmp_path / "exhaust"
    ds = _make_dataset(16)
    seen_rungs: list[list[str]] = []

    @ravex.train_loop(
        backend="torch_save",
        storage={"path": str(store)},
        checkpoint_every=2,
        max_steps=4,
        resume=False,
        announce=False,
        metrics=False,
        oom_recovery=True,
        split_on_oom=False,
    )
    def train():
        from ravex._runtime import get_runtime

        rt = get_runtime(create=False)
        assert rt is not None
        seen_rungs.append(rt.oom.active_rungs)
        torch.manual_seed(0)
        model = _make_simple_model()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        loader = DataLoader(ds, batch_size=4, shuffle=False)
        for x, y in loader:
            opt.zero_grad()
            loss = F.mse_loss(model(x), y)
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 64.00 MiB")
            loss.backward()
            opt.step()

    with pytest.raises(torch.OutOfMemoryError):
        train()

    assert seen_rungs == [[], ["optimizer_cpu_offload"]]
    status = _read_status(store)
    assert status["state"] == "failed"
    assert status["failure"]["reason"] == "rungs_exhausted"


def test_split_on_oom_true_exact_on_packed_tokens(tmp_path):
    ds = _make_dataset(24)

    def run_once(store_dir: Path, inject_once: bool) -> tuple[dict[str, torch.Tensor], int, float]:
        state = {"fired": False, "params": {}, "steps": 0, "lr": 0.0}

        @ravex.train_loop(
            backend="torch_save",
            storage={"path": str(store_dir)},
            checkpoint_every=2,
            max_steps=6,
            resume=False,
            announce=False,
            metrics=False,
            oom_recovery=True,
            split_on_oom=True,
        )
        def train():
            torch.manual_seed(21)
            model = _make_simple_model()
            opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
            sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.9)
            loader = DataLoader(ds, batch_size=4, shuffle=False)
            for x, y in loader:
                opt.zero_grad()
                loss = F.mse_loss(model(x), y)
                if inject_once and not state["fired"] and ravex.step() == 2:
                    state["fired"] = True
                    raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 32.00 MiB")
                loss.backward()
                opt.step()
                sched.step()
            state["params"] = _snapshot_params(model)
            state["steps"] = ravex.step()
            state["lr"] = float(opt.param_groups[0]["lr"])

        train()
        return state["params"], state["steps"], state["lr"]

    base_params, base_steps, base_lr = run_once(tmp_path / "base", inject_once=False)
    rec_store = tmp_path / "rec"
    rec_params, rec_steps, rec_lr = run_once(rec_store, inject_once=True)

    assert rec_steps == base_steps == 6
    assert rec_lr == pytest.approx(base_lr, rel=1e-12)
    for name in base_params:
        assert _rel_diff(base_params[name], rec_params[name]) < 1e-12
    status = _read_status(rec_store)
    assert status["state"] == "finished"
    assert status["oom_rungs"] == ["split_2"]


def test_batch_size_one_skips_split_rungs():
    cfg = RavexConfig(oom_recovery=True, split_on_oom=True)
    rt = RavexRuntime(cfg)
    model = _make_simple_model()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    rt.registry.register_model(model)
    rt.registry.register_optimizer(opt)
    ctrl = OOMRecoveryController(rt)
    ctrl._last_batch_size = 1
    mask = ctrl._eligible_mask()
    enabled = [RUNG_ORDER[i] for i in range(len(RUNG_ORDER)) if mask & (1 << i)]
    assert enabled == ["optimizer_cpu_offload"]


def test_configure_cuda_allocator_respects_existing_env(monkeypatch):
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)
    with patch.object(torch.cuda, "is_available", return_value=True):
        assert configure_cuda_allocator() == "expandable_segments:True"
        assert configure_cuda_allocator() is None

    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "max_split_size_mb:64")
    with patch.object(torch.cuda, "is_available", return_value=True):
        assert configure_cuda_allocator() is None


def test_low_headroom_warning_fires_once(capsys):
    cfg = RavexConfig(oom_recovery=True, oom_memory_margin=0.15)
    rt = RavexRuntime(cfg)
    rt.registry.step_count = 1
    props = types.SimpleNamespace(total_memory=1000)
    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "current_device", return_value=0),
        patch.object(torch.cuda, "get_device_properties", return_value=props),
        patch.object(torch.cuda, "max_memory_allocated", return_value=950),
    ):
        rt.oom.check_startup_headroom()
        rt.registry.step_count = 2
        rt.oom.check_startup_headroom()
    err = capsys.readouterr().err
    assert err.count("Low CUDA memory headroom") == 1


def test_two_rank_coordination_via_fake_store():
    store = _FakeStore()
    results: dict[int, tuple[str, str | None, int]] = {}
    errors: list[BaseException] = []

    def worker(rank: int, local_phase: str, shortfall: int) -> None:
        try:
            cfg = RavexConfig(oom_recovery=True, split_on_oom=False)
            rt = RavexRuntime(cfg)
            rt._oom_state = OOMLadderState()
            model = _make_block_model()
            opt = torch.optim.SGD(model.parameters(), lr=0.1)
            rt.registry.register_model(model)
            rt.registry.register_optimizer(opt)
            ctrl = OOMRecoveryController(rt)
            with patch.object(ctrl, "_store", return_value=store):
                results[rank] = ctrl.coordinate_recovery(local_phase, shortfall)
        except BaseException as exc:
            errors.append(exc)

    t0 = threading.Thread(target=worker, name="0", args=(0, "idle", 0))
    t1 = threading.Thread(target=worker, name="1", args=(1, "optimizer_step", 512 * 1024**2))
    _run_as_ranks(t0, t1)

    assert not errors
    assert results[0] == results[1]
    assert results[0][0] == "optimizer_step"
    assert results[0][1] == "activation_checkpointing"
    assert results[0][2] == 512 * 1024**2


def test_two_rank_step_mismatch_forces_disk_rollback():
    store = _FakeStore()
    results: dict[int, tuple[str, str | None, int]] = {}
    errors: list[BaseException] = []

    def worker(rank: int, step_count: int, local_phase: str) -> None:
        try:
            cfg = RavexConfig(oom_recovery=True, split_on_oom=False)
            rt = RavexRuntime(cfg)
            rt._oom_state = OOMLadderState()
            rt.registry.step_count = step_count
            model = _make_block_model()
            opt = torch.optim.SGD(model.parameters(), lr=0.1)
            rt.registry.register_model(model)
            rt.registry.register_optimizer(opt)
            ctrl = OOMRecoveryController(rt)
            with patch.object(ctrl, "_store", return_value=store):
                results[rank] = ctrl.coordinate_recovery(local_phase, 0)
        except BaseException as exc:
            errors.append(exc)

    t0 = threading.Thread(target=worker, name="0", args=(0, 3, "idle"))
    t1 = threading.Thread(target=worker, name="1", args=(1, 2, "backward"))
    _run_as_ranks(t0, t1)

    assert not errors
    assert results[0] == results[1]
    assert results[0][0] == "optimizer_step"
    assert results[0][1] == "activation_checkpointing"
