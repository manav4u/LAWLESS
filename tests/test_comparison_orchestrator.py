import json

import pytest
import torch

import lawless.optimization.comparison_orchestrator as orchestrator


@pytest.fixture
def authorized(monkeypatch):
    monkeypatch.setattr(
        orchestrator,
        "inspect_authorization",
        lambda **kwargs: {
            "decision": "authorized",
            "authorized": True,
            "dry_run": True,
            "experiment_launched": False,
            "failures": [],
        },
    )


@pytest.fixture
def schedule():
    return {
        "methods": ["GA", "OpenAI-ES", "CMA-ES"],
        "search_seeds": [11, 23],
        "heldout_seeds": [101],
        "generations": 2,
        "population": 2,
        "sigma": 0.1,
        "seed": 7,
    }


def run(tmp_path, episode_runner, schedule, name="run", resume=False):
    return orchestrator.run_comparison_experiment(
        repo_root=tmp_path,
        authorization_path=tmp_path / "authorization.json",
        initial=torch.tensor([0.1, 0.2], dtype=torch.float32),
        episode_runner=episode_runner,
        output_dir=tmp_path / name,
        schedule=schedule,
        resume=resume,
    )


def fake_episode(vector, seed):
    return {
        "seed": seed,
        "success": bool(float(vector.sum()) + seed % 3 > 0),
        "steps": 2,
    }


def test_default_schedule_is_549_episodes():
    manifest = orchestrator.schedule_manifest(
        orchestrator.DEFAULT_SCHEDULE
    )

    assert manifest["candidate_budget"] == 60
    assert manifest["total_candidate_evaluations"] == 180
    assert manifest["episode_budget"] == 549


def test_schedule_validation_rejects_invalid_openai_population():
    with pytest.raises(ValueError, match="even population"):
        orchestrator.normalize_schedule({
            "methods": ["OpenAI-ES"],
            "population": 3,
        })


def test_deterministic_schedule_and_replay(tmp_path, authorized, schedule):
    first = run(tmp_path, fake_episode, schedule, "first")
    second = run(tmp_path, fake_episode, schedule, "second")

    assert first["schedule"] == second["schedule"]
    assert first["receipts"] == second["receipts"]
    assert first["summaries"] == second["summaries"]

    for summary in first["summaries"]:
        assert summary["status"] == "completed"
        assert summary["generations_completed"] == 2
        assert summary["heldout_score"] is not None

    expected = 3 * (2 * 2 * 2 + 1)
    assert len(first["receipts"]) == expected


def test_interrupted_run_resume_matches_uninterrupted_run(
    tmp_path, authorized, schedule
):
    interrupted = {"raised": False}

    def interrupt_once(vector, seed):
        if not interrupted["raised"]:
            interrupted["raised"] = True
            raise KeyboardInterrupt("simulated interruption")
        return fake_episode(vector, seed)

    with pytest.raises(KeyboardInterrupt, match="simulated interruption"):
        run(
            tmp_path,
            interrupt_once,
            schedule,
            "resumed",
        )

    checkpoint = tmp_path / "resumed" / "checkpoint.json"
    assert checkpoint.is_file()

    resumed = run(
        tmp_path,
        fake_episode,
        schedule,
        "resumed",
        resume=True,
    )

    uninterrupted = run(
        tmp_path,
        fake_episode,
        schedule,
        "uninterrupted",
    )

    assert resumed["receipts"] == uninterrupted["receipts"]
    assert resumed["summaries"] == uninterrupted["summaries"]


def test_torch_version_identity_ignores_local_build_tag(monkeypatch):
    import lawless.optimization.comparison_orchestrator as orchestrator

    monkeypatch.setattr(
        orchestrator.torch,
        "__version__",
        "2.14.1+cu130",
    )
    cuda_identity = orchestrator._torch_version_identity()

    monkeypatch.setattr(
        orchestrator.torch,
        "__version__",
        "2.14.1+cpu",
    )
    cpu_identity = orchestrator._torch_version_identity()

    monkeypatch.setattr(
        orchestrator.torch,
        "__version__",
        "2.14.0+cpu",
    )
    older_identity = orchestrator._torch_version_identity()

    assert cuda_identity == "2.14.1"
    assert cpu_identity == "2.14.1"
    assert cuda_identity == cpu_identity
    assert older_identity == "2.14.0"
    assert older_identity != cpu_identity


def test_resume_accepts_checkpoint_with_different_local_torch_build_tag(
    tmp_path, authorized, schedule, monkeypatch
):
    from lawless.optimization.pilot_recovery import make_checkpoint

    monkeypatch.setattr(
        orchestrator.torch,
        "__version__",
        "2.14.1+cu130",
    )

    interrupted = {"raised": False}

    def interrupt_once(vector, seed):
        if not interrupted["raised"]:
            interrupted["raised"] = True
            raise KeyboardInterrupt("simulated interruption")
        return fake_episode(vector, seed)

    with pytest.raises(KeyboardInterrupt, match="simulated interruption"):
        run(
            tmp_path,
            interrupt_once,
            schedule,
            "cuda_checkpoint",
        )

    checkpoint = tmp_path / "cuda_checkpoint" / "checkpoint.json"
    assert checkpoint.is_file()

    # Stage a legacy checkpoint written with the raw CUDA build tag.
    record = json.loads(checkpoint.read_text())
    record["payload"]["identity"]["torch_version"] = "2.14.1+cu130"
    checkpoint.write_text(
        json.dumps(make_checkpoint(record["payload"]), sort_keys=True)
    )

    original = json.loads(checkpoint.read_text())
    assert original["payload"]["identity"]["torch_version"] == "2.14.1+cu130"

    monkeypatch.setattr(
        orchestrator.torch,
        "__version__",
        "2.14.1+cpu",
    )

    resumed = run(
        tmp_path,
        fake_episode,
        schedule,
        "cuda_checkpoint",
        resume=True,
    )

    uninterrupted = run(
        tmp_path,
        fake_episode,
        schedule,
        "cpu_uninterrupted",
    )

    assert resumed["receipts"] == uninterrupted["receipts"]
    assert resumed["summaries"] == uninterrupted["summaries"]

    # Resume must not rewrite or normalize the stored checkpoint identity.
    after_resume = json.loads(checkpoint.read_text())
    assert after_resume["payload"]["identity"] == original["payload"]["identity"]


def test_resume_rejects_checkpoint_with_different_torch_release(
    tmp_path, authorized, schedule, monkeypatch
):
    from lawless.optimization.pilot_recovery import make_checkpoint

    monkeypatch.setattr(
        orchestrator.torch,
        "__version__",
        "2.14.1+cu130",
    )

    interrupted = {"raised": False}

    def interrupt_once(vector, seed):
        if not interrupted["raised"]:
            interrupted["raised"] = True
            raise KeyboardInterrupt("simulated interruption")
        return fake_episode(vector, seed)

    with pytest.raises(KeyboardInterrupt, match="simulated interruption"):
        run(
            tmp_path,
            interrupt_once,
            schedule,
            "older_checkpoint",
        )

    checkpoint = tmp_path / "older_checkpoint" / "checkpoint.json"
    record = json.loads(checkpoint.read_text())

    # Simulate a checkpoint created under a different upstream release.
    record["payload"]["identity"]["torch_version"] = "2.14.0"
    checkpoint.write_text(
        json.dumps(make_checkpoint(record["payload"]), sort_keys=True)
    )

    monkeypatch.setattr(
        orchestrator.torch,
        "__version__",
        "2.14.1+cpu",
    )

    calls = {"count": 0}

    def should_not_run(vector, seed):
        calls["count"] += 1
        return fake_episode(vector, seed)

    with pytest.raises(ValueError, match="Checkpoint identity mismatch"):
        run(
            tmp_path,
            should_not_run,
            schedule,
            "older_checkpoint",
            resume=True,
        )

    assert calls["count"] == 0


def test_partial_method_failure_does_not_block_other_methods(
    tmp_path, authorized, schedule
):
    calls = {"count": 0}

    def fail_first_method(vector, seed):
        calls["count"] += 1
        if calls["count"] == 1:
            raise RuntimeError("deliberate method failure")
        return fake_episode(vector, seed)

    result = run(
        tmp_path,
        fail_first_method,
        schedule,
    )

    statuses = {
        item["method"]: item["status"]
        for item in result["summaries"]
    }

    assert statuses["GA"] == "failed"
    assert statuses["OpenAI-ES"] == "completed"
    assert statuses["CMA-ES"] == "completed"

    ga = next(
        item for item in result["summaries"]
        if item["method"] == "GA"
    )
    assert "deliberate method failure" in ga["error"]

    assert any(
        item["method"] == "OpenAI-ES"
        for item in result["receipts"]
    )
    assert any(
        item["method"] == "CMA-ES"
        for item in result["receipts"]
    )


def test_evidence_integrity_detects_modified_artifact(
    tmp_path, authorized, schedule
):
    output = tmp_path / "run"

    run(
        tmp_path,
        fake_episode,
        schedule,
    )

    report = orchestrator.verify_comparison_evidence(output)

    assert report["valid"] is True
    assert report["files_verified"] == 3

    metrics = output / "metrics.json"
    metrics.write_text(
        metrics.read_text(encoding="utf-8") + "\n",
        encoding="utf-8",
    )

    report = orchestrator.verify_comparison_evidence(output)

    assert report["valid"] is False
    assert report["failures"]


def test_evidence_integrity_rejects_path_traversal(
    tmp_path, authorized, schedule
):
    output = tmp_path / "run"
    run(tmp_path, fake_episode, schedule)

    manifest_path = output / "evidence_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"][0]["path"] = "../outside.json"
    manifest_path.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    report = orchestrator.verify_comparison_evidence(output)

    assert report["valid"] is False
    assert report["failures"]


def test_evidence_rejects_tampered_schedule_digest(tmp_path, authorized, schedule):
    run(tmp_path, fake_episode, schedule)
    evidence_dir = tmp_path / "run"
    manifest_path = evidence_dir / "evidence_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["schedule_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    result = orchestrator.verify_comparison_evidence(evidence_dir)
    assert result["valid"] is False
    assert "Evidence schedule identity mismatch" in result["failures"]


def test_normalize_schedule_rejects_overlapping_seeds():
    from lawless.optimization import comparison_orchestrator
    schedule = dict(comparison_orchestrator.DEFAULT_SCHEDULE)
    schedule.update(search_seeds=[11, 23, 37], heldout_seeds=[11, 211, 307])
    with pytest.raises(ValueError) as exc:
        comparison_orchestrator.normalize_schedule(schedule)
    assert str(exc.value) == "Overlapping search and heldout seeds: [11]"
