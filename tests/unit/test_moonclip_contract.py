"""Tests for the Ravex <-> Moonclip capability contract (P2.1)."""

from __future__ import annotations

import builtins
import inspect
import types

import pytest

from ravex._backends import (
    MOONCLIP_FLOOR,
    MOONCLIP_PROTOCOL_VERSION,
    MoonclipBackend,
    MoonclipCapabilities,
    MoonclipTooOld,
    _accepts_kwarg,
    probe_moonclip_capabilities,
)
from ravex._config import RavexConfig, StorageConfig


def _make_fake_moonclip(
    version: str = "0.5.0",
    *,
    protocol_version: int | None = None,
    with_window: bool = True,
    with_full_kwarg: bool = True,
    with_describe_meta: bool = True,
    with_pin: bool = True,
    with_remote_steps: bool = True,
    with_remote_restore: bool = True,
    with_sync_prefix: bool = True,
    with_describe: bool = True,
    with_merge_now: bool = True,
    with_as_tensors: bool = True,
):
    saved_calls: list[dict] = []
    merged: list[int] = []

    class FakeManager:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        if with_full_kwarg:
            def save_tensors(self, step, tensors, metadata, full=False):
                saved_calls.append({"step": step, "tensors": tensors, "metadata": metadata, "full": full})
        else:
            def save_tensors(self, step, tensors, metadata):
                saved_calls.append({"step": step, "tensors": tensors, "metadata": metadata})

        def list_snapshots(self):
            return [{"id": "snap-1", "step": 1, "is_delta": False, "total_compressed": 100}]

        def load_latest(self):
            return "snap-1", {"ravex._metadata": b""}

        def load(self, snapshot_id):
            return {"ravex._metadata": b""}

        def flush(self):
            pass

        def sync_now(self):
            pass

        def last_queue_wait(self):
            return 0.0

    if with_window:
        FakeManager.wants = lambda self, step: True
        FakeManager.cadence = lambda self: 5
    if with_describe_meta:
        FakeManager.load_tensors = lambda self, snap_id, names: {"ravex._metadata": b"meta"}
    if with_pin:
        FakeManager.pin = lambda self, step: True
    if with_remote_steps:
        FakeManager.remote_steps = lambda self: [1]
    if with_remote_restore:
        FakeManager.restore_from_remote = lambda self: True
    if with_sync_prefix:
        FakeManager.sync_prefix = lambda self, *a, **k: None
    if with_describe:
        FakeManager.describe = lambda self, snap_id: {"tensors": [{"name": "w", "shape": [2], "dtype": "f32", "hash_raw": "abc"}]}
    if with_merge_now:
        FakeManager.merge_now = lambda self: merged.append(1)

    mod = types.SimpleNamespace(__version__=version, MoonclipManager=FakeManager)
    if protocol_version is not None:
        mod.PROTOCOL_VERSION = protocol_version
    if with_as_tensors:
        mod.flatten_state_dict = lambda state, prefix, as_tensors=False: ({"w": b"1"}, {})
    else:
        mod.flatten_state_dict = lambda state, prefix: ({"w": b"1"}, {})
    mod.unflatten_state_dict = lambda raw: {"ravex": {"step": 1}}
    if with_describe_meta:
        mod.describe_state_dict = lambda raw: {"ravex": {"step": 1}}

    mod._saved_calls = saved_calls
    mod._merged = merged
    return mod


def test_probe_returns_none_when_moonclip_missing(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "moonclip":
            raise ImportError("no moonclip")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    assert probe_moonclip_capabilities() is None


def test_probe_detects_below_floor_version():
    mod = _make_fake_moonclip(version="0.4.9")
    caps = probe_moonclip_capabilities(mod)
    assert caps is not None
    assert caps.meets_floor is False
    assert caps.protocol_version == 0
    assert any("0.5.0" in item for item in caps.missing_required())


def test_probe_compliant_module_reports_all_features():
    mod = _make_fake_moonclip(version="0.5.0", protocol_version=MOONCLIP_PROTOCOL_VERSION)
    caps = probe_moonclip_capabilities(mod)
    assert isinstance(caps, MoonclipCapabilities)
    assert caps.meets_floor is True
    assert caps.protocol_version == MOONCLIP_PROTOCOL_VERSION
    assert caps.missing_required() == []
    assert set(caps.feature_names()) == {
        "describe_metadata",
        "describe_snapshot",
        "device_staging",
        "merge_now",
        "pin",
        "remote_restore",
        "remote_steps",
        "save_full_flag",
        "sync_prefix",
        "window_cadence",
    }
    assert "protocol=1" in caps.summary()
    assert "(ok)" in caps.summary()


def test_accepts_kwarg_defaults_for_opaque_signature(monkeypatch):
    def opaque_fn():
        pass

    def raise_value_error(_fn):
        raise ValueError("no signature found for builtin")

    monkeypatch.setattr(inspect, "signature", raise_value_error)
    assert _accepts_kwarg(opaque_fn, "full", default_if_opaque=True) is True
    assert _accepts_kwarg(opaque_fn, "full", default_if_opaque=False) is False


def test_probe_partial_capabilities():
    mod = _make_fake_moonclip(
        version="0.5.0",
        with_window=False,
        with_full_kwarg=False,
        with_describe_meta=False,
        with_pin=False,
        with_remote_steps=False,
        with_remote_restore=False,
        with_sync_prefix=False,
        with_describe=False,
        with_merge_now=False,
        with_as_tensors=False,
    )
    caps = probe_moonclip_capabilities(mod)
    assert caps is not None
    assert caps.meets_floor is True
    assert caps.missing_required() == []
    assert caps.feature_names() == []


def test_backend_degrades_cleanly_without_optional_capabilities(monkeypatch, tmp_path):
    mod = _make_fake_moonclip(
        version="0.5.0",
        with_window=False,
        with_full_kwarg=False,
        with_describe_meta=False,
        with_pin=False,
        with_remote_steps=False,
        with_remote_restore=False,
        with_sync_prefix=False,
        with_describe=False,
        with_merge_now=False,
        with_as_tensors=False,
    )
    monkeypatch.setitem(__import__("sys").modules, "moonclip", mod)
    cfg = RavexConfig(backend="moonclip", storage=StorageConfig(path=str(tmp_path / "ckpt")))
    backend = MoonclipBackend(cfg)

    assert backend.prefers_device_tensors is False
    assert backend.saves_every_step is False
    backend.save(1, {"step": 1}, {"final": "true"})
    assert "full" not in mod._saved_calls[-1]
    assert backend.pin(1) is False
    assert backend.describe_step(1) is None
    assert backend.restore_from_remote() is False
    backend.consolidate()
    assert mod._merged == []
    assert backend.fingerprint(1) == (None, "unavailable")
    assert len(backend.known_checkpoints()) == 1


def test_backend_still_refuses_below_floor(monkeypatch, tmp_path):
    mod = _make_fake_moonclip(version="0.4.1")
    monkeypatch.setitem(__import__("sys").modules, "moonclip", mod)
    cfg = RavexConfig(backend="moonclip", storage=StorageConfig(path=str(tmp_path / "ckpt")))
    with pytest.raises(MoonclipTooOld):
        MoonclipBackend(cfg)
    assert MOONCLIP_FLOOR == (0, 5, 0)


def test_cli_status_prints_moonclip_capabilities(monkeypatch, capsys):
    from ravex._cli import _status

    mod = _make_fake_moonclip(version="0.5.0")
    monkeypatch.setitem(__import__("sys").modules, "moonclip", mod)
    assert _status(None) == 0
    out = capsys.readouterr().out
    assert "moonclip_cap" in out
    assert "protocol=1" in out
    assert "floor>=0.5.0 (ok)" in out
