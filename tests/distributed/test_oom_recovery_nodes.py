"""Distributed OOM recovery tests across two real Gloo ranks (GPU-591)."""

from __future__ import annotations

import datetime
import multiprocessing as mp
import traceback
from pathlib import Path

import pytest


def _store_server():
    from ravex._dist.rendezvous import _tcp_store

    return _tcp_store("127.0.0.1", 0, True, 120.0)


def _store_client(port: int):
    from ravex._dist.rendezvous import _tcp_store

    return _tcp_store("127.0.0.1", port, False, 120.0)


def _oom_worker(rank: int, port: int, store_dir: str, mode: str, out) -> None:
    try:
        import torch
        import torch.distributed as dist
        import torch.nn as nn
        import torch.nn.functional as F
        from torch.utils.data import DataLoader, TensorDataset

        import ravex
        from ravex._dist.agreement import rendezvous_store
        from ravex._dist.collectives import unwrap_model

        dist.init_process_group(
            "gloo",
            store=_store_client(port),
            rank=rank,
            world_size=2,
            timeout=datetime.timedelta(seconds=60),
        )

        class Block(nn.Module):
            def __init__(self, width: int) -> None:
                super().__init__()
                self.lin = nn.Linear(width, width, dtype=torch.float64)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + torch.tanh(self.lin(x))

        class Net(nn.Module):
            def __init__(self, width: int = 8) -> None:
                super().__init__()
                self.blocks = nn.ModuleList([Block(width) for _ in range(3)])
                self.head = nn.Linear(width, 2, dtype=torch.float64)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                for block in self.blocks:
                    x = block(x)
                return self.head(x)

        gen = torch.Generator().manual_seed(42)
        x_all = torch.randn(24, 8, generator=gen, dtype=torch.float64)
        y_all = torch.randn(24, 2, generator=gen, dtype=torch.float64)
        ds = TensorDataset(x_all, y_all)

        state = {"fired": False, "params": {}, "steps": 0, "rungs": []}

        @ravex.train_loop(
            backend="torch_save",
            storage={"path": store_dir},
            checkpoint_every=2,
            max_steps=6,
            resume=False,
            announce=False,
            metrics=False,
            oom_recovery=True,
        )
        def train():
            from ravex._runtime import get_runtime

            torch.manual_seed(100)
            model = Net()
            opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
            if mode == "opt_oom" and rank == 1:
                def flaky_hook(_opt, _args, _kwargs):
                    if not state["fired"] and ravex.step() == 2:
                        state["fired"] = True
                        with torch.no_grad():
                            next(model.parameters()).add_(500.0)
                        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 256 MiB")

                opt.register_step_pre_hook(flaky_hook)

            store = rendezvous_store()
            assert store is not None
            loader = DataLoader(ds, batch_size=4, shuffle=False)
            for x, y in loader:
                at_trigger = mode in ("backward_oom", "opt_oom") and not state["fired"] and ravex.step() == 2
                if at_trigger:
                    store.set(f"test_sync_{mode}_r{rank}", b"1")
                    store.wait(
                        [f"test_sync_{mode}_r0", f"test_sync_{mode}_r1"],
                        datetime.timedelta(seconds=30),
                    )
                opt.zero_grad()
                loss = F.mse_loss(unwrap_model(model)(x), y)
                if mode == "backward_oom" and rank == 1 and at_trigger:
                    state["fired"] = True
                    raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 128 MiB")
                loss.backward()
                if mode == "backward_oom" and rank == 0 and at_trigger:
                    state["fired"] = True
                    store.wait(["ravex/gpu591/oom/alarm/0"], datetime.timedelta(seconds=30))
                opt.step()
                if mode == "opt_oom" and rank == 0 and at_trigger:
                    state["fired"] = True
                    store.wait(["ravex/gpu591/oom/alarm/0"], datetime.timedelta(seconds=30))

            rt = get_runtime(create=False)
            state["rungs"] = rt.oom.active_rungs if rt is not None else []
            state["params"] = {k: v.detach().clone().tolist() for k, v in model.named_parameters()}
            state["steps"] = ravex.step()

        train()
        out.put((rank, True, state))
    except BaseException:
        out.put((rank, False, traceback.format_exc()))
    finally:
        try:
            import torch.distributed as dist

            if dist.is_initialized():
                dist.destroy_process_group()
        except Exception:
            pass


def _run_two_ranks(store_dir: Path, mode: str) -> dict[int, dict]:
    ctx = mp.get_context("spawn")
    server = _store_server()
    port = server.port
    out = ctx.Queue()
    procs = [
        ctx.Process(target=_oom_worker, args=(rank, port, str(store_dir), mode, out))
        for rank in (0, 1)
    ]
    for p in procs:
        p.start()
    results = {}
    for _ in (0, 1):
        rank, ok, payload = out.get(timeout=90)
        assert ok, f"rank {rank} failed:\n{payload}"
        results[rank] = payload
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0
    return results


def _max_rel_diff(a: dict, b: dict) -> float:
    import torch

    worst = 0.0
    for key in a:
        ta = torch.tensor(a[key], dtype=torch.float64)
        tb = torch.tensor(b[key], dtype=torch.float64)
        denom = max(float(ta.abs().max().item()), float(tb.abs().max().item()), 1e-12)
        worst = max(worst, float((ta - tb).abs().max().item()) / denom)
    return worst


@pytest.mark.distributed
def test_backward_oom_on_rank_1_matches_baseline(tmp_path):
    base = _run_two_ranks(tmp_path / "base", "clean")
    rec = _run_two_ranks(tmp_path / "rec", "backward_oom")
    for rank in (0, 1):
        assert rec[rank]["steps"] == base[rank]["steps"] == 6
        assert rec[rank]["rungs"] == ["activation_checkpointing"]
        assert _max_rel_diff(base[rank]["params"], rec[rank]["params"]) < 1e-12


@pytest.mark.distributed
def test_optimizer_step_oom_on_rank_1_rolls_back_and_matches_baseline(tmp_path):
    base = _run_two_ranks(tmp_path / "base", "clean")
    rec = _run_two_ranks(tmp_path / "rec", "opt_oom")
    for rank in (0, 1):
        assert rec[rank]["steps"] == base[rank]["steps"] == 6
        assert rec[rank]["rungs"] == ["activation_checkpointing"]
        assert _max_rel_diff(base[rank]["params"], rec[rank]["params"]) < 1e-12
