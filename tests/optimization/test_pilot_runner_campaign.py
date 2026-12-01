from pathlib import Path
from types import SimpleNamespace

import pytest

import lawless.optimization.pilot_runner as runner


class FakeSession:
    def __init__(self, *, already_terminal=False, existing_usage=None):
        self.already_terminal = already_terminal
        self.existing_usage = existing_usage
        self.calls = []
        self.closed = False

    def prepare_finalization(
        self,
        terminal_status,
        *,
        evidence_manifest=None,
        actual_units=None,
    ):
        self.calls.append((
            "prepare",
            terminal_status,
            evidence_manifest,
            actual_units,
        ))

    def commit_finalization(self):
        self.calls.append(("commit",))

    def close(self):
        self.closed = True
        self.calls.append(("close",))


def campaign_arguments(tmp_path):
    return {
        "campaign_root": tmp_path / "campaign",
        "compute_limit_units": 1000,
        "reservation_allowance_units": 500,
    }


def test_partial_campaign_configuration_fails_before_state_creation(
    tmp_path, monkeypatch
):
    run_root = tmp_path / "run"

    def unexpected(*args, **kwargs):
        pytest.fail("Campaign preparation must not occur")

    monkeypatch.setattr(
        runner,
        "_run_pilot_impl",
        unexpected,
    )

    with pytest.raises(ValueError, match="must be supplied together"):
        runner.run_pilot(
            tmp_path,
            tmp_path / "authorization.json",
            run_root,
            campaign_root=tmp_path / "campaign",
        )

    assert not run_root.exists()


def test_legacy_path_does_not_initialize_campaign_accounting(
    tmp_path, monkeypatch
):
    expected = {"terminal_status": "completed"}
    calls = []

    def fake_impl(*args, **kwargs):
        calls.append((args, kwargs))
        return expected

    monkeypatch.setattr(runner, "_run_pilot_impl", fake_impl)

    result = runner.run_pilot(
        tmp_path,
        tmp_path / "authorization.json",
        tmp_path / "run",
    )

    assert result is expected
    assert len(calls) == 1
    assert calls[0][1]["schedule"] is None


def test_campaign_configuration_is_passed_to_preparation(
    tmp_path, monkeypatch
):
    session = FakeSession()
    preparation = {}

    def fake_prepare(**kwargs):
        preparation.update(kwargs)
        return session

    monkeypatch.setattr(
        "lawless.optimization.campaign_lifecycle.prepare_campaign_run",
        fake_prepare,
    )

    expected = {"terminal_status": "timed_out"}

    def fake_impl(*args, **kwargs):
        return expected

    monkeypatch.setattr(runner, "_run_pilot_impl", fake_impl)

    config = campaign_arguments(tmp_path)

    schedule = {
        "methods": ["GA"],
        "generations": 2,
        "population": 3,
    }

    result = runner.run_pilot(
        tmp_path,
        tmp_path / "authorization.json",
        tmp_path / "run",
        schedule=schedule,
        **config,
    )

    assert result is expected
    assert preparation["campaign_root"] == config["campaign_root"]
    assert preparation["compute_limit_units"] == 1000
    assert preparation["reservation_allowance_units"] == 500

    assert preparation["schedule"]["methods"] == ["GA"]

    assert preparation["candidate_budget"] == (
        len(preparation["schedule"]["methods"])
        * (
            preparation["schedule"]["generations"]
            * preparation["schedule"]["population"]
            + 1
        )
    )

    assert preparation["candidate_limit"] == preparation["candidate_budget"]

    assert session.calls == [
        ("prepare", "timed_out", None, None),
        ("commit",),
        ("close",),
    ]
    assert session.closed


def test_completed_campaign_prepares_evidence_before_commit(
    tmp_path, monkeypatch
):
    session = FakeSession()
    run_root = tmp_path / "run"
    run_root.mkdir()
    evidence_file = run_root / "evidence.json"
    evidence_file.write_text('{"passed": true}', encoding="utf-8")

    monkeypatch.setattr(
        "lawless.optimization.campaign_lifecycle.prepare_campaign_run",
        lambda **kwargs: session,
    )

    monkeypatch.setattr(
        runner,
        "_run_pilot_impl",
        lambda *args, **kwargs: {
            "terminal_status": "completed",
        },
    )

    result = runner.run_pilot(
        tmp_path,
        tmp_path / "authorization.json",
        run_root,
        **campaign_arguments(tmp_path),
    )

    assert result["terminal_status"] == "completed"

    prepare_call = session.calls[0]
    assert prepare_call[0] == "prepare"
    assert prepare_call[1] == "completed"

    manifest = prepare_call[2]
    assert set(manifest) == {"files"}
    assert {
        item["path"] for item in manifest["files"]
    } == {"evidence.json"}

    assert len(manifest["files"][0]["sha256"]) == 64
    assert session.calls[1:] == [("commit",), ("close",)]


def test_terminal_campaign_resume_does_not_rerun_pilot(
    tmp_path, monkeypatch
):
    usage = SimpleNamespace(terminal_status="completed")
    session = FakeSession(
        already_terminal=True,
        existing_usage=usage,
    )

    monkeypatch.setattr(
        "lawless.optimization.campaign_lifecycle.prepare_campaign_run",
        lambda **kwargs: session,
    )

    def unexpected(*args, **kwargs):
        pytest.fail("An already-terminal campaign must not rerun the pilot")

    monkeypatch.setattr(runner, "_run_pilot_impl", unexpected)

    result = runner.run_pilot(
        tmp_path,
        tmp_path / "authorization.json",
        tmp_path / "run",
        resume=True,
        **campaign_arguments(tmp_path),
    )

    assert result["terminal_status"] == "completed"
    assert result["campaign_already_terminal"] is True
    assert result["existing_usage"] is usage
    assert session.closed
    assert session.calls == [("close",)]


def test_campaign_session_closes_when_pilot_raises(
    tmp_path, monkeypatch
):
    session = FakeSession()

    monkeypatch.setattr(
        "lawless.optimization.campaign_lifecycle.prepare_campaign_run",
        lambda **kwargs: session,
    )

    def failing_impl(*args, **kwargs):
        raise RuntimeError("pilot failure")

    monkeypatch.setattr(runner, "_run_pilot_impl", failing_impl)

    with pytest.raises(RuntimeError, match="pilot failure"):
        runner.run_pilot(
            tmp_path,
            tmp_path / "authorization.json",
            tmp_path / "run",
            **campaign_arguments(tmp_path),
        )

    assert session.calls == [
        ("prepare", "failed", None, None),
        ("commit",),
        ("close",),
    ]
    assert session.closed


def test_campaign_session_closes_when_finalization_raises(
    tmp_path, monkeypatch
):
    session = FakeSession()

    def failing_prepare(*args, **kwargs):
        raise RuntimeError("finalization failure")

    session.prepare_finalization = failing_prepare

    monkeypatch.setattr(
        "lawless.optimization.campaign_lifecycle.prepare_campaign_run",
        lambda **kwargs: session,
    )

    monkeypatch.setattr(
        runner,
        "_run_pilot_impl",
        lambda *args, **kwargs: {
            "terminal_status": "timed_out",
        },
    )

    with pytest.raises(RuntimeError, match="finalization failure"):
        runner.run_pilot(
            tmp_path,
            tmp_path / "authorization.json",
            tmp_path / "run",
            **campaign_arguments(tmp_path),
        )

    assert session.closed
    assert session.calls == [("close",)]


def test_campaign_evidence_manifest_accepted_by_real_normalizer(
    tmp_path,
):
    import hashlib

    from lawless.optimization.campaign_lifecycle import (
        _normalize_evidence_manifest,
    )

    run_root = tmp_path / "run"
    run_root.mkdir()

    (run_root / "evidence.json").write_text(
        '{"passed": true}',
        encoding="utf-8",
    )

    nested = run_root / "c1"
    nested.mkdir()

    (nested / "report.json").write_text(
        '{"valid": true}',
        encoding="utf-8",
    )

    manifest = runner._campaign_evidence_manifest(run_root)

    assert set(manifest) == {"files"}
    assert len(manifest["files"]) == 2

    normalized, manifest_digest, receipt = (
        _normalize_evidence_manifest(run_root, manifest)
    )

    assert normalized == manifest
    assert len(manifest_digest) == 64
    assert len(receipt) == 64

    expected = {
        "evidence.json": hashlib.sha256(
            b'{"passed": true}'
        ).hexdigest(),
        "c1/report.json": hashlib.sha256(
            b'{"valid": true}'
        ).hexdigest(),
    }

    assert {
        item["path"]: item["sha256"]
        for item in normalized["files"]
    } == expected
