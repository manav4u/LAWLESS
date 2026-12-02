import json

import pytest
import torch

from lawless.optimization import full_run
from lawless.optimization import pilot_authorization
from lawless.optimization import comparison_orchestrator


@pytest.fixture
def commit_identity(monkeypatch):
    commit = "a53e613"

    monkeypatch.setattr(
        pilot_authorization,
        "current_commit",
        lambda root: commit,
    )
    monkeypatch.setattr(
        full_run,
        "current_commit",
        lambda root: commit,
    )
    return commit


@pytest.fixture
def tiny_schedule():
    return {
        "methods": ["GA", "OpenAI-ES", "CMA-ES"],
        "search_seeds": [11, 23],
        "heldout_seeds": [101],
        "generations": 2,
        "population": 2,
        "sigma": 0.1,
        "seed": 7,
    }


def fake_episode(vector, seed):
    return {
        "seed": seed,
        "success": bool(float(vector.sum()) + seed % 3 > 0),
        "steps": 2,
    }


def authorize(root, path, schedule):
    full_run.write_delegated_authorization(
        root, path, schedule
    )


def execute(root, output, schedule, runner, resume=False):
    authorization = root / "authorization.json"
    authorize(root, authorization, schedule)

    return comparison_orchestrator.run_comparison_experiment(
        repo_root=root,
        authorization_path=authorization,
        initial=torch.tensor([0.1, 0.2]),
        episode_runner=runner,
        output_dir=output,
        schedule=schedule,
        resume=resume,
    )


def test_stage_budget_uses_orchestrator_formula():
    expected = {
        "S0": 549,
        "S1": 5049,
        "S2": 50049,
        "S3": 249765,
        "S4": 999030,
    }

    for stage, episodes in expected.items():
        assert full_run.stage_budget(stage)["episode_budget"] == episodes

def test_delegated_authorization_accepted(
    tmp_path, commit_identity, tiny_schedule
):
    path = tmp_path / "authorization.json"

    record = full_run.write_delegated_authorization(
        tmp_path, path, tiny_schedule
    )

    assert record["checkout_commit"] == commit_identity
    assert record["personal_human_attestation"] is False
    assert record["authorization_basis"] == (
        "delegated_project_execution_decision"
    )

    result = pilot_authorization.inspect_authorization(
        tmp_path,
        path,
        tiny_schedule,
        4,
    )

    assert result["authorized"] is True
    assert result["checkout_commit"] == commit_identity


def test_resume_matches_uninterrupted_execution(
    tmp_path, commit_identity, tiny_schedule
):
    interrupted = {"done": False}
    resumed_dir = tmp_path / "resumed"

    def interrupt_once(vector, seed):
        if not interrupted["done"]:
            interrupted["done"] = True
            raise KeyboardInterrupt("test interruption")
        return fake_episode(vector, seed)

    with pytest.raises(KeyboardInterrupt):
        execute(
            tmp_path,
            resumed_dir,
            tiny_schedule,
            interrupt_once,
        )

    assert (resumed_dir / "checkpoint.json").is_file()

    resumed = execute(
        tmp_path,
        resumed_dir,
        tiny_schedule,
        fake_episode,
        resume=True,
    )

    uninterrupted = execute(
        tmp_path,
        tmp_path / "uninterrupted",
        tiny_schedule,
        fake_episode,
    )

    assert resumed["receipts"] == uninterrupted["receipts"]
    assert resumed["summaries"] == uninterrupted["summaries"]


def test_promotion_gate_blocks_unverified_evidence(tmp_path):
    result = full_run.promotion_gate(tmp_path, "S0")

    assert result["allowed"] is False
    assert "not verified" in result["reason"].lower()


def test_promotion_gate_rejects_unknown_stage(tmp_path):
    with pytest.raises(ValueError, match="Unknown stage"):
        full_run.promotion_gate(tmp_path, "S9")


def test_promotion_gate_allows_only_verified_predecessor(
    tmp_path, monkeypatch
):
    def verified(stage_dir, stage):
        return {
            "valid": True,
            "stage": stage,
            "episodes": 549,
        }

    monkeypatch.setattr(full_run, "verify_stage", verified)

    result = full_run.promotion_gate(tmp_path, "S0")

    assert result["allowed"] is True
    assert result["next_stage"] == "S1"
