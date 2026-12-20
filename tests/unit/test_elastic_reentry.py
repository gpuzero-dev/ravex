"""Tests for in-process elastic regroup re-entry in @ravex.train_loop(elastic=True)."""

from __future__ import annotations

import json
import os

import pytest
import torch

import ravex
from ravex._runtime import get_runtime


def test_elastic_regroup_preserves_model_optimizer_scheduler_and_step(storage):
    """Regrouping in-process restores exact weights, Adam state, LR, and step count."""
    attempts = []
    callback_events = []
    original_train = torch.nn.Module.train
    captured_weights: dict[str, torch.Tensor] = {}
    resumed_weights: dict[str, torch.Tensor] = {}
    resumed_lr: list[float] = []

    def on_regroup():
        # Must run strictly outside the runtime with PyTorch unpatched.
        callback_events.append((ravex.is_active(), torch.nn.Module.train is original_train))

    @ravex.train_loop(
        backend="torch_save",
        checkpoint_every=10_000,
        elastic=True,
        resume=False,
        checkpoint_on_exit=False,
    )
    def train():
        attempt = len(attempts)
        attempts.append(attempt)
        torch.manual_seed(42 + attempt)
        model = torch.nn.Linear(4, 2)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)

        if attempt == 1:
            ravex.step()  # trigger lazy resume from in-memory regroup state
            resumed_weights.update({k: v.detach().clone() for k, v in model.state_dict().items()})
            resumed_lr.append(scheduler.get_last_lr()[0])
            return ravex.step()

        for _ in range(3):
            model(torch.randn(2, 4)).sum().backward()
            optimizer.step()
            optimizer.zero_grad()
            scheduler.step()

        captured_weights.update({k: v.detach().clone() for k, v in model.state_dict().items()})
        ravex.request_regroup(callback=on_regroup, reason="grow 1->2")

    final_step = train()
    assert attempts == [0, 1]
    assert callback_events == [(False, True)]
    assert final_step == 3
    assert resumed_lr == [pytest.approx(0.05 * 0.5**3)]
    for name, want in captured_weights.items():
        assert torch.allclose(resumed_weights[name], want, atol=1e-7), name
    assert get_runtime(create=False) is None
    assert torch.nn.Module.train is original_train


def test_elastic_regroup_with_explicit_state_and_multiple_regroups(storage):
    seen_steps = []

    @ravex.train_loop(
        backend="torch_save",
        checkpoint_every=10_000,
        elastic=True,
        resume=False,
        checkpoint_on_exit=False,
    )
    def train():
        model = torch.nn.Linear(3, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        model(torch.randn(2, 3)).sum().backward()
        optimizer.step()
        optimizer.zero_grad()
        seen_steps.append(ravex.step())
        if len(seen_steps) < 3:
            explicit = get_runtime().capture_for_elastic()
            ravex.request_regroup(state=explicit, reason=f"regroup-{len(seen_steps)}")
        return ravex.step()

    assert train() == 3
    assert seen_steps == [1, 2, 3]


def test_elastic_regroup_does_not_write_exit_checkpoint_or_finished_status(storage):
    ckpt_dir = storage
    saw_files_during_callback = []
    saw_status_during_callback = []

    def check_dir():
        saw_files_during_callback.append(
            [f for f in os.listdir(ckpt_dir) if f.endswith(".pt")] if os.path.isdir(ckpt_dir) else []
        )
        status_path = os.path.join(ckpt_dir, "status.json")
        saw_status_during_callback.append(
            json.load(open(status_path)) if os.path.exists(status_path) else None
        )

    runs = 0

    @ravex.train_loop(
        backend="torch_save",
        checkpoint_every=10_000,
        checkpoint_on_exit=True,
        elastic=True,
        resume=False,
    )
    def train():
        nonlocal runs
        runs += 1
        model = torch.nn.Linear(2, 2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        model(torch.randn(1, 2)).sum().backward()
        optimizer.step()
        if runs == 1:
            ravex.request_regroup(callback=check_dir, reason="mid-run resize")
        return ravex.step()

    assert train() == 2
    assert saw_files_during_callback == [[]]
    # Status may remain "running" from activation, never overwritten as finished/failed/regrouping.
    if saw_status_during_callback[0] is not None:
        assert saw_status_during_callback[0]["state"] == "running"


def test_elastic_regroup_limit_enforced(storage, monkeypatch):
    monkeypatch.setattr(ravex, "MAX_ELASTIC_REGROUPS", 2)

    @ravex.train_loop(
        backend="torch_save",
        checkpoint_every=10_000,
        elastic=True,
        resume=False,
        checkpoint_on_exit=False,
    )
    def train():
        ravex.request_regroup(reason="loop")

    with pytest.raises(RuntimeError, match="elastic regroup limit exceeded"):
        train()
    assert get_runtime(create=False) is None
