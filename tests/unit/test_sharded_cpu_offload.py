"""Tests for FSDP per_rank sharded_cpu_offload and backend device preference."""

import torch
import torch.nn as nn

from ravex._backends import CheckpointBackend, MoonclipBackend, TorchSaveBackend
from ravex._config import RavexConfig
from ravex._registry import ObjectRegistry


def test_backend_prefers_device_tensors():
    assert CheckpointBackend.prefers_device_tensors is False
    assert TorchSaveBackend.prefers_device_tensors is False
    assert MoonclipBackend.prefers_device_tensors is True


def test_sharded_cpu_offload_config_and_env(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("RAVEX_CONFIG", raising=False)
    monkeypatch.delenv("RAVEX_SHARDED_CPU_OFFLOAD", raising=False)
    assert RavexConfig.load().sharded_cpu_offload is None

    monkeypatch.setenv("RAVEX_SHARDED_CPU_OFFLOAD", "true")
    cfg = RavexConfig.load()
    assert cfg.sharded_cpu_offload is True
    assert not cfg.problems

    monkeypatch.setenv("RAVEX_SHARDED_CPU_OFFLOAD", "false")
    cfg = RavexConfig.load()
    assert cfg.sharded_cpu_offload is False
    assert not cfg.problems

    monkeypatch.setenv("RAVEX_SHARDED_CPU_OFFLOAD", "auto")
    cfg = RavexConfig.load()
    assert cfg.sharded_cpu_offload is None
    assert not cfg.problems

    monkeypatch.setenv("RAVEX_SHARDED_CPU_OFFLOAD", "bogus")
    cfg = RavexConfig.load()
    assert cfg.problems


def test_collect_state_forwards_sharded_cpu_offload(monkeypatch):
    import ravex._registry as reg_mod

    seen = {}

    def fake_local(model, optimizers, cpu_offload=True):
        seen["cpu_offload"] = cpu_offload
        return {"w": torch.zeros(1)}, {}

    registry = ObjectRegistry()
    model = nn.Linear(2, 2)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    monkeypatch.setattr(registry, "sharded_groups", lambda: [("g0", model, [opt])])
    monkeypatch.setattr(registry, "sharded_layout", lambda requested: "per_rank")
    monkeypatch.setattr(registry, "keyed_models", lambda: [])
    monkeypatch.setattr(registry, "keyed_optimizers", lambda: [])
    monkeypatch.setattr(reg_mod, "local_sharded_state", fake_local)

    registry.collect_state(track_rng=False, sharded_layout="per_rank", sharded_cpu_offload=False)
    assert seen["cpu_offload"] is False

    registry.collect_state(track_rng=False, sharded_layout="per_rank", sharded_cpu_offload=True)
    assert seen["cpu_offload"] is True
