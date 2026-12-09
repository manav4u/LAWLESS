import hashlib
import json

import pytest
import torch

import lawless.optimization.comparison_orchestrator as orchestrator


@pytest.fixture
def authorized(monkeypatch):
    monkeypatch.setattr(
        orchestrator, "inspect_authorization",
        lambda **kwargs: {"authorized": True, "failures": []},
    )


@pytest.fixture
def schedule():
    return {
        "methods": ["GA"], "search_seeds": [11, 23],
        "heldout_seeds": [101], "generations": 1,
        "population": 2, "sigma": 0.1, "seed": 7,
    }


def fake_episode(vector, seed):
    return {"seed": seed, "success": True, "steps": 2}


def run(tmp_path, schedule, runner=fake_episode, *,
        name="run", resume=False, initial=None):
    if initial is None:
        initial = torch.tensor([0.1, 0.2])
    return orchestrator.run_comparison_experiment(
        repo_root=tmp_path,
        authorization_path=tmp_path / "authorization.json",
        initial=initial, episode_runner=runner,
        output_dir=tmp_path / name,
        schedule=schedule, resume=resume,
    )


def interrupted_run(tmp_path, schedule, name="run"):
    calls = {"count": 0}

    def interrupt(vector, seed):
        calls["count"] += 1
        raise KeyboardInterrupt("test interruption")

    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, schedule, interrupt, name=name)

    return tmp_path / name / "checkpoint.json"


def rewrite_checkpoint(checkpoint, mutate):
    from lawless.optimization.pilot_recovery import make_checkpoint

    record = json.loads(checkpoint.read_text(encoding="utf-8"))
    mutate(record["payload"])
    checkpoint.write_text(
        json.dumps(make_checkpoint(record["payload"]), sort_keys=True),
        encoding="utf-8",
    )


def test_resume_rejects_truncated_checkpoint(
    tmp_path, authorized, schedule
):
    output = tmp_path / "run"
    output.mkdir()
    checkpoint = output / "checkpoint.json"
    checkpoint.write_text('{"payload":', encoding="utf-8")
    calls = {"count": 0}

    def should_not_run(vector, seed):
        calls["count"] += 1
        return fake_episode(vector, seed)

    with pytest.raises((ValueError, RuntimeError, OSError)):
        run(tmp_path, schedule, should_not_run, resume=True)

    assert calls["count"] == 0


def test_resume_rejects_checkpoint_schedule_mismatch(
    tmp_path, authorized, schedule
):
    checkpoint = interrupted_run(tmp_path, schedule)

    def change_schedule(payload):
        payload["schedule"]["seed"] += 1

    rewrite_checkpoint(checkpoint, change_schedule)
    calls = {"count": 0}

    def should_not_run(vector, seed):
        calls["count"] += 1
        return fake_episode(vector, seed)

    with pytest.raises(ValueError, match="Checkpoint schedule mismatch"):
        run(tmp_path, schedule, should_not_run, resume=True)

    assert calls["count"] == 0


def test_resume_rejects_different_initial_vector(
    tmp_path, authorized, schedule
):
    interrupted_run(tmp_path, schedule)
    calls = {"count": 0}

    def should_not_run(vector, seed):
        calls["count"] += 1
        return fake_episode(vector, seed)

    with pytest.raises(ValueError, match="Checkpoint identity mismatch"):
        run(
            tmp_path, schedule, should_not_run, resume=True,
            initial=torch.tensor([0.9, 0.2]),
        )

    assert calls["count"] == 0


def test_resume_false_refuses_existing_checkpoint(
    tmp_path, authorized, schedule
):
    checkpoint = interrupted_run(tmp_path, schedule)
    original = checkpoint.read_bytes()
    calls = {"count": 0}

    def should_not_run(vector, seed):
        calls["count"] += 1
        return fake_episode(vector, seed)

    with pytest.raises(FileExistsError, match="resume=True"):
        run(tmp_path, schedule, should_not_run, resume=False)

    assert calls["count"] == 0
    assert checkpoint.read_bytes() == original


def test_resume_completed_run_is_idempotent(
    tmp_path, authorized, schedule
):
    original = run(tmp_path, schedule)
    calls = {"count": 0}

    def should_not_run(vector, seed):
        calls["count"] += 1
        raise AssertionError("Completed method was executed again")

    resumed = run(
        tmp_path, schedule, should_not_run, resume=True
    )

    assert calls["count"] == 0
    assert resumed == original


def test_failed_candidate_does_not_commit_partial_receipt(
    tmp_path, authorized, schedule
):
    calls = {"count": 0}

    def fail_second_episode(vector, seed):
        calls["count"] += 1
        if calls["count"] == 2:
            raise RuntimeError("second episode failed")
        return fake_episode(vector, seed)

    result = run(tmp_path, schedule, fail_second_episode)

    assert calls["count"] == 2
    assert len(result["receipts"]) == 1
    assert result["receipts"][0]["seed"] == 11
    assert result["receipts"][0]["phase"] == "search"


def test_evidence_verification_rejects_missing_file(
    tmp_path, authorized, schedule
):
    output = tmp_path / "run"
    run(tmp_path, schedule)

    (output / "metrics.json").unlink()

    report = orchestrator.verify_comparison_evidence(output)

    assert report["valid"] is False
    assert report["files_verified"] == 0
    assert report["failures"]


def test_evidence_verification_rejects_extra_manifest_entry(
    tmp_path, authorized, schedule
):
    output = tmp_path / "run"
    run(tmp_path, schedule)

    extra = output / "extra.json"
    extra.write_text("{}", encoding="utf-8")
    manifest_path = output / "evidence_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["files"].append({
        "path": "extra.json",
        "sha256": hashlib.sha256(extra.read_bytes()).hexdigest(),
    })
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    report = orchestrator.verify_comparison_evidence(output)

    assert report["valid"] is False
    assert report["failures"]
