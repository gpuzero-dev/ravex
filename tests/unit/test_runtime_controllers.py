"""Tests verifying RavexRuntime controller split and CONFIG_TIERS completeness."""

from dataclasses import fields

from ravex._checkpoint_coordinator import CheckpointCoordinator
from ravex._config import CONFIG_TIERS, RavexConfig
from ravex._outer_controller import OuterLoopController
from ravex._preemption import PreemptionController
from ravex._runtime import RavexRuntime
from ravex._telemetry import TelemetryController


def test_controllers_instantiate_directly_and_wire_lazily():
    rt = RavexRuntime.__new__(RavexRuntime)
    assert isinstance(rt.preemption, PreemptionController)
    assert isinstance(rt.telemetry, TelemetryController)
    assert isinstance(rt.checkpoints, CheckpointCoordinator)
    assert isinstance(rt.outer_ctrl, OuterLoopController)
    # Cached per instance.
    assert rt.preemption is rt.preemption
    assert rt.telemetry is rt.telemetry
    assert rt.checkpoints is rt.checkpoints
    assert rt.outer_ctrl is rt.outer_ctrl

    # Direct instantiation works cleanly.
    assert PreemptionController(rt)._rt is rt
    assert TelemetryController(rt)._rt is rt
    assert CheckpointCoordinator(rt)._rt is rt
    assert OuterLoopController(rt)._rt is rt


def test_config_tiers_cover_all_user_facing_fields():
    internal = {"source", "problems", "declared_save_dtype"}
    expected = {f.name for f in fields(RavexConfig)} - internal
    seen = []
    for names in CONFIG_TIERS.values():
        seen.extend(names)
    assert len(seen) == len(set(seen)), "duplicate field in CONFIG_TIERS"
    assert set(seen) == expected
