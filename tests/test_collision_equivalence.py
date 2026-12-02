"""Step-by-step episode equivalence for the C20 collision optimization.

The reference implementation must be the preserved pre-optimization
algorithm at lawless/world/collision_reference.py.

Both implementations are exercised through PilotAdapter.run_episode.
The controller vectors are synthetic and deterministic; no optimizer
checkpoint or S0 run artifact is required.
"""

from __future__ import annotations

from dataclasses import fields, is_dataclass
import importlib
from typing import Any

import pytest
import torch

from lawless.controllers.memory import MemoryController
from lawless.optimization.evaluator import flatten_parameters
from lawless.optimization.pilot_adapter import PilotAdapter
from lawless.world.collision import (
    CollisionResolution,
    resolve_static_obstacles as candidate_resolver,
)
from lawless.world.collision_reference import (
    resolve_static_obstacles as reference_resolver,
)


MAX_STEPS = 256
SEEDS = (11, 23, 37)
CONTROLLER_SEED = 7
VECTOR_SEED = 20261122


def _snapshot(value: Any) -> Any:
    """Copy nested step outputs so later episode mutation cannot affect them."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()

    if is_dataclass(value) and not isinstance(value, type):
        return (
            type(value).__qualname__,
            tuple(
                (field.name, _snapshot(getattr(value, field.name)))
                for field in fields(value)
            ),
        )

    if isinstance(value, dict):
        return tuple(
            (key, _snapshot(value[key]))
            for key in sorted(value, key=lambda item: repr(item))
        )

    if isinstance(value, (tuple, list)):
        return tuple(_snapshot(item) for item in value)

    if isinstance(value, (str, int, float, bool, type(None))):
        return value

    return ("object", type(value).__qualname__)


def _assert_snapshot_equal(
    actual: Any,
    expected: Any,
    *,
    path: str = "root",
) -> None:
    """Recursively compare snapshots, requiring exact tensor equality."""
    if isinstance(expected, torch.Tensor):
        assert isinstance(actual, torch.Tensor), path
        assert actual.dtype == expected.dtype, path
        assert actual.shape == expected.shape, path
        assert torch.equal(actual, expected), path
        return

    if isinstance(expected, tuple):
        assert isinstance(actual, tuple), path
        assert len(actual) == len(expected), path
        for index, (actual_item, expected_item) in enumerate(
            zip(actual, expected)
        ):
            _assert_snapshot_equal(
                actual_item,
                expected_item,
                path=f"{path}[{index}]",
            )
        return

    assert actual == expected, path


def _parameter_vectors() -> dict[str, torch.Tensor]:
    """Build vectors in the exact order expected by load_parameters."""
    default_controller = MemoryController(seed=CONTROLLER_SEED)
    default_vector = flatten_parameters(default_controller)

    # recurrent.weight (32*55), recurrent.bias (32),
    # output.weight (2*32), output.bias (2).
    parameter_count = default_vector.numel()
    assert parameter_count == 1858

    small_generator = torch.Generator(device="cpu")
    small_generator.manual_seed(VECTOR_SEED)
    small_random = (
        torch.randn(parameter_count, generator=small_generator) * 0.1
    )

    large_generator = torch.Generator(device="cpu")
    large_generator.manual_seed(VECTOR_SEED + 1)
    large_random = (
        torch.randn(parameter_count, generator=large_generator) * 2.0
    )

    return {
        "all_zeros": torch.zeros_like(default_vector),
        "small_random": small_random,
        "large_random": large_random,
        "untouched_defaults": default_vector.clone(),
    }


def _run_episode(
    resolver,
    *,
    vector: torch.Tensor,
    seed: int,
) -> tuple[dict[str, Any], list[Any]]:
    """Run PilotAdapter while recording collision and step-level outputs."""
    adapter_module = importlib.import_module(
        "lawless.optimization.pilot_adapter"
    )
    step_module = importlib.import_module("lawless.environment.step")

    original_step = adapter_module.step
    original_resolver = step_module.resolve_static_obstacles

    step_records: list[Any] = []
    collision_records: list[Any] = []

    def recording_resolver(*args, **kwargs):
        result = resolver(*args, **kwargs)
        assert isinstance(result, CollisionResolution)
        collision_records.append(
            _snapshot(
                (
                    result.physics.position,
                    result.physics.velocity,
                    result.contact,
                    result.unresolved_contact,
                    result.boundary_escape,
                )
            )
        )
        return result

    def recording_step(state, actions):
        result = original_step(state, actions)
        next_state, observations, rewards, terminated, truncated, info = result

        step_records.append(
            _snapshot(
                (
                    observations,
                    rewards,
                    terminated,
                    truncated,
                    info,
                )
            )
        )
        return result

    # PilotAdapter imports step into its own module namespace. Patch that
    # binding, while patching the resolver global used inside step.py.
    adapter_module.step = recording_step
    step_module.resolve_static_obstacles = recording_resolver
    try:
        adapter = PilotAdapter(
            deadline=float("inf"),
            max_steps=MAX_STEPS,
        )
        summary = adapter.run_episode(vector.clone(), seed)
    finally:
        adapter_module.step = original_step
        step_module.resolve_static_obstacles = original_resolver

    return _snapshot(summary), [
        tuple(collision_records),
        tuple(step_records),
    ]


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize(
    "case_name",
    (
        "all_zeros",
        "small_random",
        "large_random",
        "untouched_defaults",
    ),
)
def test_candidate_collision_matches_reference_episode_step_by_step(
    seed: int,
    case_name: str,
) -> None:
    vector = _parameter_vectors()[case_name]

    reference_summary, reference_records = _run_episode(
        reference_resolver,
        vector=vector,
        seed=seed,
    )
    candidate_summary, candidate_records = _run_episode(
        candidate_resolver,
        vector=vector,
        seed=seed,
    )

    _assert_snapshot_equal(
        candidate_summary,
        reference_summary,
        path="episode_summary",
    )

    reference_collisions, reference_steps = reference_records
    candidate_collisions, candidate_steps = candidate_records

    assert len(candidate_collisions) == len(reference_collisions)
    assert len(candidate_steps) == len(reference_steps)
    assert len(candidate_steps) <= MAX_STEPS

    for index, (candidate, reference) in enumerate(
        zip(candidate_collisions, reference_collisions)
    ):
        _assert_snapshot_equal(
            candidate,
            reference,
            path=f"collision_step[{index}]",
        )

    for index, (candidate, reference) in enumerate(
        zip(candidate_steps, reference_steps)
    ):
        _assert_snapshot_equal(
            candidate,
            reference,
            path=f"environment_step[{index}]",
        )

