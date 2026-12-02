
"""Step-level equivalence gate for C21 validation/dispatch optimizations.

The reference and production pipelines run in separate Python processes and
separate package copies. The reference copy replaces the six C21-optimized
modules with verbatim snapshots from 41b61f1.

Both runs use collision_reference.py and the same C20 parameter vectors,
seeds, PilotAdapter, and episode runner. This test owns its recording wrapper
so every step captures next_environment as well as all public step outputs.
"""

from __future__ import annotations

import os
import pickle
import shutil
import subprocess
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]

REFERENCE_MODULES = (
    "lawless/objectives/cores.py",
    "lawless/world/episode_state.py",
    "lawless/world/embodiment.py",
    "lawless/objectives/_validation.py",
    "lawless/objectives/extraction.py",
    "lawless/sensors/observations.py",
)

WORKER = r"""
import importlib
import pickle
import runpy
import sys
from pathlib import Path

from lawless.world.collision_reference import resolve_static_obstacles

root = Path.cwd()
helpers = runpy.run_path(
    str(root / "tests" / "test_collision_equivalence.py")
)

snapshot = helpers["_snapshot"]
parameter_vectors = helpers["_parameter_vectors"]()
seeds = helpers["SEEDS"]
max_steps = helpers["MAX_STEPS"]
PilotAdapter = helpers["PilotAdapter"]

# PilotAdapter imports step into its own module namespace. Patch that binding
# to record the returned EnvironmentState, and patch the environment step
# module's resolver binding to record each collision resolution.
adapter_module = importlib.import_module(PilotAdapter.__module__)
step_module = importlib.import_module("lawless.environment.step")

original_adapter_step = adapter_module.step
original_resolver = step_module.resolve_static_obstacles

def run_recorded_episode(vector, seed):
    collision_records = []
    step_records = []

    def recording_resolver(*args, **kwargs):
        resolution = original_resolver(*args, **kwargs)
        collision_records.append(
            snapshot(
                (
                    resolution.physics.position,
                    resolution.physics.velocity,
                    resolution.contact,
                    resolution.unresolved_contact,
                    resolution.boundary_escape,
                )
            )
        )
        return resolution

    def recording_step(*args, **kwargs):
        result = original_adapter_step(*args, **kwargs)

        if not isinstance(result, tuple) or len(result) != 6:
            raise AssertionError(
                "environment.step must return "
                "(next_environment, observations, rewards, terminated, "
                "truncated, info)"
            )

        next_environment, observations, rewards, terminated, truncated, info = result
        step_records.append(
            snapshot(
                (
                    next_environment,
                    observations,
                    rewards,
                    terminated,
                    truncated,
                    info,
                )
            )
        )
        return result

    adapter_module.step = recording_step
    step_module.resolve_static_obstacles = recording_resolver

    try:
        adapter = PilotAdapter(
            deadline=float("inf"),
            max_steps=max_steps,
        )
        summary = adapter.run_episode(vector.clone(), seed)
    finally:
        adapter_module.step = original_adapter_step
        step_module.resolve_static_obstacles = original_resolver

    return (
        snapshot(summary),
        collision_records,
        step_records,
    )


results = []
for case_name, vector in parameter_vectors.items():
    for seed in seeds:
        results.append(
            (
                case_name,
                seed,
                run_recorded_episode(vector, seed),
            )
        )

with open(sys.argv[1], "wb") as stream:
    pickle.dump(results, stream, protocol=pickle.HIGHEST_PROTOCOL)
"""


def _make_isolated_tree(destination: Path, *, reference: bool) -> None:
    """Create an independent import tree for one implementation."""
    destination.mkdir(parents=True)

    shutil.copytree(
        ROOT / "lawless",
        destination / "lawless",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )

    tests_dir = destination / "tests"
    tests_dir.mkdir()
    shutil.copy2(
        ROOT / "tests" / "test_collision_equivalence.py",
        tests_dir / "test_collision_equivalence.py",
    )

    if reference:
        for relative_path in REFERENCE_MODULES:
            source = (
                ROOT
                / "tests"
                / "reference"
                / "c21_before"
                / relative_path
            )
            target = destination / relative_path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)


def _run_pipeline(tree: Path, output_path: Path) -> list:
    worker_path = tree / "_c21_equivalence_worker.py"
    worker_path.write_text(WORKER, encoding="utf-8")

    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(tree)

    completed = subprocess.run(
        [sys.executable, str(worker_path), str(output_path)],
        cwd=tree,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 0, (
        f"Pipeline failed in isolated tree {tree.name}.\n"
        f"stdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )

    with output_path.open("rb") as stream:
        return pickle.load(stream)


def _assert_tree_equal(reference, production, path: str = "root") -> None:
    """Compare recursively snapshotted values with exact tensor equality."""
    assert type(reference) is type(production), (
        f"{path}: type differs: "
        f"{type(reference).__name__} != {type(production).__name__}"
    )

    if isinstance(reference, torch.Tensor):
        assert reference.dtype == production.dtype, (
            f"{path}: dtype differs: {reference.dtype} != {production.dtype}"
        )
        assert reference.shape == production.shape, (
            f"{path}: shape differs: {reference.shape} != {production.shape}"
        )
        assert torch.equal(reference, production), (
            f"{path}: tensor values differ"
        )
        return

    if isinstance(reference, dict):
        assert reference.keys() == production.keys(), (
            f"{path}: dictionary keys differ"
        )
        for key in reference:
            _assert_tree_equal(
                reference[key],
                production[key],
                f"{path}[{key!r}]",
            )
        return

    if isinstance(reference, (tuple, list)):
        assert len(reference) == len(production), (
            f"{path}: sequence lengths differ: "
            f"{len(reference)} != {len(production)}"
        )
        for index, (old_item, new_item) in enumerate(
            zip(reference, production)
        ):
            _assert_tree_equal(
                old_item,
                new_item,
                f"{path}[{index}]",
            )
        return

    assert reference == production, (
        f"{path}: values differ: {reference!r} != {production!r}"
    )


def test_c21_step_level_old_vs_new_equivalence(tmp_path: Path) -> None:
    reference_tree = tmp_path / "reference"
    production_tree = tmp_path / "production"

    _make_isolated_tree(reference_tree, reference=True)
    _make_isolated_tree(production_tree, reference=False)

    reference_results = _run_pipeline(
        reference_tree,
        tmp_path / "reference-results.pkl",
    )
    production_results = _run_pipeline(
        production_tree,
        tmp_path / "production-results.pkl",
    )

    assert len(reference_results) == len(production_results)

    for old_case, new_case in zip(reference_results, production_results):
        old_name, old_seed, old_result = old_case
        new_name, new_seed, new_result = new_case

        assert (old_name, old_seed) == (new_name, new_seed)

        # Each episode result contains:
        #   1. final episode summary
        #   2. collision records for every resolver call
        #   3. complete six-element environment step results
        assert len(old_result) == len(new_result) == 3

        _assert_tree_equal(
            old_result[0],
            new_result[0],
            f"{old_name}/seed={old_seed}/episode-summary",
        )
        _assert_tree_equal(
            old_result[1],
            new_result[1],
            f"{old_name}/seed={old_seed}/collision-records",
        )
        _assert_tree_equal(
            old_result[2],
            new_result[2],
            f"{old_name}/seed={old_seed}/step-results",
        )
