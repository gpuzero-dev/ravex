"""Tests for N-D DeviceMesh resharding (2D FSDP2+TP, 3D HSDP+TP, P2.3)."""

from __future__ import annotations

import copy
import math
import os

import pytest
import torch

from ravex._dist.collectives import (
    _SHARD_TAG,
    build_resharded_tree_nd,
    shard_specs,
    take_shard_slices_nd,
)
from ravex._dist.reshard import (
    ReshardUnsupported,
    check_covered_nd,
    global_boxes,
    mesh_coord_from_rank,
    plan_reshard_nd,
    shard_dims,
    sources_needed_nd,
)


def _chunk(total: int, parts: int) -> list[int]:
    """Match PyTorch DTensor uneven chunking rule (for test fixtures only)."""
    size = -(-total // parts) if parts > 0 else 0
    lengths = []
    left = total
    for _ in range(parts):
        take = min(size, max(left, 0))
        lengths.append(take)
        left -= take
    return lengths


def _shard_tensor_nd(
    full: torch.Tensor,
    mesh_shape: tuple[int, ...],
    placements: list[dict],
) -> tuple[list[torch.Tensor], list[tuple[int, ...]]]:
    """Partition ``full`` across ``mesh_shape`` following ``placements``."""
    world = math.prod(mesh_shape)
    axes_by_dim: dict[int, list[int]] = {}
    for axis, p in enumerate(placements):
        if p["kind"] == "shard":
            axes_by_dim.setdefault(p["dim"], []).append(axis)

    shards = []
    coords = []
    for r in range(world):
        coord = mesh_coord_from_rank(r, mesh_shape)
        coords.append(coord)
        slices = []
        for d, size in enumerate(full.shape):
            if d not in axes_by_dim:
                slices.append(slice(0, size))
                continue
            axes = axes_by_dim[d]
            grid = [mesh_shape[a] for a in axes]
            total_parts = math.prod(grid)
            lengths = _chunk(size, total_parts)
            # Outer-to-inner index matching lexicographical product order
            idx = 0
            for a in axes:
                idx = idx * mesh_shape[a] + coord[a]
            start = sum(lengths[:idx])
            stop = start + lengths[idx]
            slices.append(slice(start, stop))
        shards.append(full[tuple(slices)].clone())
    return shards, coords


def _assemble_and_verify(
    full: torch.Tensor,
    old_mesh: tuple[int, ...],
    old_placements: list[dict],
    new_mesh: tuple[int, ...],
    new_placements: list[dict],
):
    old_shards, old_coords = _shard_tensor_nd(full, old_mesh, old_placements)
    new_shards, new_coords = _shard_tensor_nd(full, new_mesh, new_placements)

    plan = plan_reshard_nd(
        old_shapes=[t.shape for t in old_shards],
        old_placements=old_placements,
        new_shapes=[t.shape for t in new_shards],
        new_placements=new_placements,
        old_mesh_shape=old_mesh,
        new_mesh_shape=new_mesh,
        old_mesh_coords=old_coords,
        new_mesh_coords=new_coords,
        where="test_tensor",
    )
    assert len(plan) == len(new_shards)

    for r, pieces in enumerate(plan):
        target = new_shards[r]
        check_covered_nd(pieces, target.shape, f"rank {r}")
        if target.numel() == 0:
            continue
        rebuilt = torch.empty_like(target)
        for q, src_box, dst_box in pieces:
            src_idx = tuple(slice(s, e) for s, e in src_box)
            dst_idx = tuple(slice(s, e) for s, e in dst_box)
            rebuilt[dst_idx] = old_shards[q][src_idx]
        assert torch.equal(rebuilt, target), (old_mesh, new_mesh, r)
    return plan


class TestNDPlanner:
    @pytest.mark.parametrize(
        "old_mesh,new_mesh",
        [
            ((2, 2), (1, 1)),
            ((2, 2), (4, 1)),
            ((2, 2), (1, 4)),
            ((2, 2), (3, 2)),
            ((3, 2), (2, 3)),
            ((2, 2), (2, 4)),
        ],
    )
    @pytest.mark.parametrize("shape", [(12, 16), (13, 17)])
    def test_2d_fsdp_tp_distinct_dims(self, old_mesh, new_mesh, shape):
        full = torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape)
        s01 = [{"kind": "shard", "dim": 0}, {"kind": "shard", "dim": 1}]
        _assemble_and_verify(full, old_mesh, s01, new_mesh, s01)

    def test_repeated_shard_dim_matches_pytorch_example(self):
        """Matches PyTorch's compute_local_shape_and_global_offset docstring example:
        global (2, 5) on (2, 2) with (Shard(1), Shard(1)) -> lengths (2, 1, 1, 1)."""
        full = torch.tensor([[0, 1, 2, 3, 4], [10, 11, 12, 13, 14]], dtype=torch.int64)
        p = [{"kind": "shard", "dim": 1}, {"kind": "shard", "dim": 1}]
        old_shapes = [(2, 2), (2, 1), (2, 1), (2, 1)]
        gshape, boxes = global_boxes(old_shapes, p, mesh_shape=(2, 2))
        assert gshape == (2, 5)
        assert boxes == [
            ((0, 2), (0, 2)),
            ((0, 2), (2, 3)),
            ((0, 2), (3, 4)),
            ((0, 2), (4, 5)),
        ]
        # Transition (2,2) [Shard(1), Shard(1)] -> (2,2) [Shard(0), Shard(1)]
        _assemble_and_verify(
            full,
            (2, 2),
            [{"kind": "shard", "dim": 1}, {"kind": "shard", "dim": 1}],
            (2, 2),
            [{"kind": "shard", "dim": 0}, {"kind": "shard", "dim": 1}],
        )
        # Transition (2,2) [Shard(1), Shard(1)] -> (4,) [Shard(0)]
        _assemble_and_verify(
            full,
            (2, 2),
            [{"kind": "shard", "dim": 1}, {"kind": "shard", "dim": 1}],
            (4,),
            [{"kind": "shard", "dim": 0}],
        )

    def test_3d_hsdp_tp_deduplicates_replicated_sources(self):
        full = torch.arange(16 * 12, dtype=torch.float32).reshape(16, 12)
        old_p = [
            {"kind": "replicate"},
            {"kind": "shard", "dim": 0},
            {"kind": "shard", "dim": 1},
        ]
        # HSDP=2 x FSDP=2 x TP=2 -> 1D FSDP=(4,)
        plan = _assemble_and_verify(
            full,
            (2, 2, 2),
            old_p,
            (4,),
            [{"kind": "shard", "dim": 0}],
        )
        # Replicated dim 0 means only ranks 0..3 hold unique boxes, not 4..7.
        assert sources_needed_nd(plan) == {0, 1, 2, 3}

        # Also 3D -> 3D with different splits
        _assemble_and_verify(
            full,
            (2, 2, 2),
            old_p,
            (1, 2, 4),
            old_p,
        )

    def test_replicated_to_sharded_and_zero_length_tail(self):
        full = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        _assemble_and_verify(
            full,
            (2,),
            [{"kind": "replicate"}],
            (4,),
            [{"kind": "shard", "dim": 0}],
        )
        _assemble_and_verify(
            full,
            (4,),
            [{"kind": "shard", "dim": 0}],
            (2,),
            [{"kind": "replicate"}],
        )

    def test_refuses_invalid_placements_and_shapes(self):
        with pytest.raises(ReshardUnsupported, match="Partial"):
            shard_dims([{"kind": "shard", "dim": 0}, {"kind": "partial", "op": "sum"}])
        with pytest.raises(ReshardUnsupported, match="does not understand"):
            shard_dims([{"kind": "unknown", "repr": "Weird()"}])
        with pytest.raises(ReshardUnsupported, match="no mesh_shape"):
            global_boxes(
                [(2, 2)] * 4,
                [{"kind": "shard", "dim": 0}, {"kind": "shard", "dim": 1}],
                mesh_shape=None,
            )
        with pytest.raises(ValueError, match="not of this tensor"):
            plan_reshard_nd(
                old_shapes=[(2, 2), (2, 2)],
                old_placements=[{"kind": "shard", "dim": 0}],
                new_shapes=[(3, 2)],
                new_placements=[{"kind": "shard", "dim": 0}],
            )
        with pytest.raises(ValueError, match="is replicated, yet rank"):
            global_boxes(
                shapes=[(2, 4), (2, 5), (2, 4), (2, 4)],
                placements=[{"kind": "replicate"}, {"kind": "shard", "dim": 0}],
                mesh_shape=(2, 2),
            )

    def test_check_covered_nd_catches_overlap_and_gap(self):
        with pytest.raises(ValueError, match="overlap"):
            check_covered_nd(
                [
                    (0, ((0, 2), (0, 2)), ((0, 2), (0, 2))),
                    (1, ((0, 2), (0, 2)), ((1, 2), (1, 2))),
                ],
                (2, 2),
                "t",
            )
        with pytest.raises(ValueError, match="cover 2 of 4"):
            check_covered_nd(
                [(0, ((0, 1), (0, 2)), ((0, 1), (0, 2)))],
                (2, 2),
                "t",
            )


class TestNDTreeHelpers:
    def test_take_slices_clones_and_build_stitches_2d(self):
        full = torch.arange(24.0).reshape(4, 6)
        p = [{"kind": "shard", "dim": 0}, {"kind": "shard", "dim": 1}]
        shards, coords = _shard_tensor_nd(full, (2, 2), p)
        trees = [
            {
                "w": {
                    _SHARD_TAG: 1,
                    "local": shards[r],
                    "global_shape": [4, 6],
                    "placements": p,
                    "mesh_shape": [2, 2],
                    "mesh_coord": list(coords[r]),
                }
            }
            for r in range(4)
        ]
        live = {
            "w": {
                _SHARD_TAG: 1,
                "local": torch.zeros(4, 6),
                "global_shape": [4, 6],
                "placements": [{"kind": "shard", "dim": 0}],
                "mesh_shape": [1],
            }
        }
        old_specs = [shard_specs(t)[("w",)] for t in trees]
        new_spec = shard_specs(live)[("w",)]
        pieces = plan_reshard_nd(
            old_shapes=[s["shape"] for s in old_specs],
            old_placements=old_specs[0]["placements"],
            new_shapes=[new_spec["shape"]],
            new_placements=new_spec["placements"],
            old_mesh_shape=old_specs[0]["mesh_shape"],
            new_mesh_shape=new_spec["mesh_shape"],
            old_mesh_coords=[s["mesh_coord"] for s in old_specs],
        )[0]

        taken: dict = {("w",): []}
        for q, src_box, dst_box in pieces:
            part = take_shard_slices_nd(trees[q], {("w",): [(src_box, dst_box)]})[("w",)][0]
            # Verify clone (mutating slice does not touch source shard)
            orig_val = trees[q]["w"]["local"][tuple(slice(s, e) for s, e in src_box)].clone()
            part[0].add_(100.0)
            assert torch.equal(
                trees[q]["w"]["local"][tuple(slice(s, e) for s, e in src_box)], orig_val
            )
            part[0].sub_(100.0)
            taken[("w",)].append(part)

        built = build_resharded_tree_nd(trees[0], live, taken)
        assert torch.equal(built["w"]["local"], full)


class TestEndToEnd2DTo1D:
    def test_2d_fsdp_tp_four_ranks_resume_onto_1d_fsdp(self, tmp_path):
        import torch.distributed as dist
        import torch.nn as nn
        from torch.distributed.fsdp import fully_shard

        from ravex._backends import get_backend, per_rank_store_path, store_config_at
        from ravex._config import RavexConfig, StorageConfig
        from ravex._dist.collectives import local_sharded_state, walk_shards
        from ravex._dist.identity import write_owner
        from ravex._registry import ObjectRegistry
        from ravex._resume import ResumeManager

        if dist.is_initialized():
            dist.destroy_process_group()
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29619")
        dist.init_process_group("gloo", rank=0, world_size=1)
        try:
            torch.manual_seed(0)
            model = nn.Sequential(nn.Linear(12, 8), nn.ReLU(), nn.Linear(8, 4))
            fully_shard(model)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
            model(torch.randn(4, 12)).sum().backward()
            optimizer.step()
            optimizer.zero_grad()

            model_tree, opt_tree = local_sharded_state(model, [optimizer])
            wanted = {n: p.to_local().detach().clone() for n, p in model.named_parameters()}

            # Manufacture 4 per-rank 2D (2, 2) stores with (Shard(0), Shard(1)) on 2D tensors
            # and (Shard(0), Replicate()) on 1D bias tensors.
            def split_2d(tree):
                from ravex._dist.collectives import node_at

                out = [copy.deepcopy(tree) for _ in range(4)]
                for path, node in walk_shards(tree):
                    local = node["local"]
                    if local.ndim >= 2:
                        p = [{"kind": "shard", "dim": 0}, {"kind": "shard", "dim": 1}]
                    elif local.ndim == 1:
                        p = [{"kind": "shard", "dim": 0}, {"kind": "replicate"}]
                    else:
                        p = [{"kind": "replicate"}, {"kind": "replicate"}]
                    shards, coords = _shard_tensor_nd(local, (2, 2), p)
                    for q in range(4):
                        target = node_at(out[q], path)
                        target["local"] = shards[q]
                        target["placements"] = p
                        target["mesh_shape"] = [2, 2]
                        target["mesh_coord"] = list(coords[q])
                return out

            config = RavexConfig(
                backend="torch_save",
                sharded_checkpoints="per_rank",
                reshard_on_resume=True,
                storage=StorageConfig(path=str(tmp_path / "ckpt_2d")),
            )
            m_parts = split_2d(model_tree)
            o_parts = split_2d(opt_tree)
            for q in range(4):
                snap = {
                    "ravex_version": 1,
                    "step": 9,
                    "models": {},
                    "optimizers": {},
                    "schedulers": {},
                    "scalers": {},
                    "dataloaders": {},
                    "sharded": {
                        "sharded_0": {
                            "model": m_parts[q],
                            "optimizer": o_parts[q],
                            "parameters": sorted(model_tree.keys()),
                            "layout": "per_rank",
                            "world_size": 4,
                            "rank": q,
                        }
                    },
                }
                store = get_backend(store_config_at(config, f"rank_{q}"))
                store.save(9, snap, {})
                store.close()
                write_owner(per_rank_store_path(config, q), "run-2d", q, 4)

            fresh = nn.Sequential(nn.Linear(12, 8), nn.ReLU(), nn.Linear(8, 4))
            fully_shard(fresh)
            fresh_opt = torch.optim.Adam(fresh.parameters(), lr=0.01)
            fresh(torch.randn(4, 12)).sum().backward()
            fresh_opt.step()
            for p in fresh.parameters():
                with torch.no_grad():
                    p.to_local().zero_()

            reg = ObjectRegistry()
            reg.register_model(fresh)
            reg.register_optimizer(fresh_opt)
            own = get_backend(config, per_rank=True)
            resume = ResumeManager(own, reg, config=config)
            assert resume.try_resume(per_rank=True) is True
            own.close()

            assert reg.step_count == 9
            for name, param in fresh.named_parameters():
                assert torch.allclose(param.to_local(), wanted[name], atol=1e-6), name
        finally:
            dist.destroy_process_group()
