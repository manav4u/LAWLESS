from __future__ import annotations

import hashlib

import pytest

from lawless.optimization import campaign_lifecycle as lifecycle
from lawless.optimization import pilot_runner as runner


RUN_SCHEDULE = {
    "methods": ["GA"],
    "search_seeds": [11],
    "heldout_seeds": [101],
    "generations": 1,
    "population": 1,
    "sigma": 0.1,
    "seed": 7,
}


def authorized(*args, **kwargs):
    return {
        "decision": "authorized",
        "authorized": True,
        "failures": [],
    }


def configure_authorization(monkeypatch):
    monkeypatch.setattr(
        lifecycle,
        "inspect_authorization",
        authorized,
    )


def campaign_args(tmp_path):
    return {
        "repo_root": tmp_path,
        "authorization_path": tmp_path / "authorization.json",
        "run_root": tmp_path / "run-a",
        "campaign_root": tmp_path / "persistent-campaigns",
        "schedule": {
            "methods": ["GA"],
            "search_seeds": [11],
            "heldout_seeds": [101],
            "generations": 1,
            "population": 1,
            "sigma": 0.1,
        },
        "compute_limit_units": 10_000_000_000,
        "reservation_allowance_units": 7_200_000_000,
    }


def invoke_campaign(tmp_path, **overrides):
    args = campaign_args(tmp_path)
    args.update(overrides)

    return runner.run_pilot(
        args.pop("repo_root"),
        args.pop("authorization_path"),
        args.pop("run_root"),
        **args,
    )


def test_campaign_configuration_is_all_or_none(tmp_path, monkeypatch):
    configure_authorization(monkeypatch)

    configurations = [
        {"campaign_root": tmp_path / "campaign"},
        {"compute_limit_units": 1000},
        {"reservation_allowance_units": 100},
        {
            "campaign_root": tmp_path / "campaign",
            "compute_limit_units": 1000,
        },
        {
            "campaign_root": tmp_path / "campaign",
            "reservation_allowance_units": 100,
        },
        {
            "compute_limit_units": 1000,
            "reservation_allowance_units": 100,
        },
    ]

    for configuration in configurations:
        with pytest.raises(ValueError):
            runner.run_pilot(
                tmp_path,
                tmp_path / "authorization.json",
                tmp_path / "run-a",
                **configuration,
            )


def test_empty_campaign_configuration_preserves_legacy_path(
    tmp_path, monkeypatch
):
    schedule = {
        "methods": ["GA"],
        "generations": 1,
        "population": 1,
    }

    calls = []

    def legacy_impl(*args, **kwargs):
        calls.append((args, kwargs))
        return {"terminal_status": "completed"}

    monkeypatch.setattr(
        runner,
        "_run_pilot_impl",
        legacy_impl,
    )

    result = runner.run_pilot(
        tmp_path,
        tmp_path / "authorization.json",
        tmp_path / "legacy-run",
        schedule=schedule,
    )

    assert result == {"terminal_status": "completed"}
    assert len(calls) == 1
    assert calls[0][1]["schedule"] is schedule
    assert calls[0][1]["resume"] is False


def test_legacy_reduced_schedule_does_not_require_campaign_configuration(
    tmp_path, monkeypatch
):
    reduced_schedule = {
        "methods": ["GA"],
        "search_seeds": [11],
        "generations": 1,
        "population": 1,
    }

    calls = []

    def legacy_impl(*args, **kwargs):
        calls.append(kwargs)
        return {"terminal_status": "interrupted"}

    monkeypatch.setattr(
        runner,
        "_run_pilot_impl",
        legacy_impl,
    )

    result = runner.run_pilot(
        tmp_path,
        tmp_path / "authorization.json",
        tmp_path / "reduced-run",
        schedule=reduced_schedule,
        resume=True,
    )

    assert result["terminal_status"] == "interrupted"
    assert len(calls) == 1
    assert calls[0]["schedule"] is reduced_schedule
    assert calls[0]["resume"] is True


def test_campaign_run_calls_implementation_once(
    tmp_path, monkeypatch
):
    configure_authorization(monkeypatch)

    calls = []

    def implementation(*args, **kwargs):
        calls.append(kwargs)
        return {"terminal_status": "interrupted"}

    monkeypatch.setattr(
        runner,
        "_run_pilot_impl",
        implementation,
    )

    result = invoke_campaign(tmp_path)

    assert result["terminal_status"] == "interrupted"
    assert len(calls) == 1


def test_committed_terminal_run_is_not_rerun(
    tmp_path, monkeypatch
):
    configure_authorization(monkeypatch)

    calls = []

    def implementation(*args, **kwargs):
        calls.append(kwargs)

        run_root = tmp_path / "run-a"
        run_root.mkdir(parents=True, exist_ok=True)

        evidence = run_root / "evidence.json"
        evidence.write_bytes(b'{"result":"completed"}')

        return {
            "terminal_status": "completed",
            "result": "original-result",
        }

    monkeypatch.setattr(
        runner,
        "_run_pilot_impl",
        implementation,
    )

    first = invoke_campaign(tmp_path)

    assert first["terminal_status"] == "completed"
    assert len(calls) == 1

    second = invoke_campaign(
        tmp_path,
        resume=True,
    )

    assert len(calls) == 1
    assert second["campaign_already_terminal"] is True
    assert second["terminal_status"] == "completed"
    assert second["existing_usage"].terminal_status == "completed"


def test_terminal_run_does_not_invoke_adapter_factory(
    tmp_path, monkeypatch
):
    configure_authorization(monkeypatch)

    implementation_calls = []

    def implementation(*args, **kwargs):
        implementation_calls.append(kwargs)

        run_root = tmp_path / "run-a"
        run_root.mkdir(parents=True, exist_ok=True)
        (run_root / "evidence.json").write_bytes(b"valid")

        return {"terminal_status": "completed"}

    monkeypatch.setattr(
        runner,
        "_run_pilot_impl",
        implementation,
    )

    invoke_campaign(tmp_path)

    adapter_calls = []

    def adapter_factory(*args, **kwargs):
        adapter_calls.append((args, kwargs))
        raise AssertionError("Terminal run must not create an adapter")

    result = invoke_campaign(
        tmp_path,
        resume=True,
        adapter_factory=adapter_factory,
    )

    assert result["campaign_already_terminal"] is True
    assert len(implementation_calls) == 1
    assert adapter_calls == []


def test_runner_finalizes_failed_when_implementation_raises(
    tmp_path, monkeypatch
):
    configure_authorization(monkeypatch)

    def failing_impl(*args, **kwargs):
        raise RuntimeError("simulated pilot failure")

    monkeypatch.setattr(
        runner,
        "_run_pilot_impl",
        failing_impl,
    )

    args = campaign_args(tmp_path)
    normalized_schedule = runner._normalize_schedule(
        args["schedule"]
    )
    candidate_budget = runner._schedule_candidate_budget(
        normalized_schedule
    )

    with pytest.raises(RuntimeError, match="simulated pilot failure"):
        invoke_campaign(tmp_path)

    session = lifecycle.prepare_campaign_run(
        repo_root=args["repo_root"],
        authorization_path=args["authorization_path"],
        run_root=args["run_root"],
        campaign_root=args["campaign_root"],
        schedule=normalized_schedule,
        candidate_budget=candidate_budget,
        compute_limit_units=args["compute_limit_units"],
        candidate_limit=candidate_budget,
        reservation_allowance_units=args[
            "reservation_allowance_units"
        ],
    )

    try:
        assert session.already_terminal
        assert session.existing_usage.terminal_status == "failed"
        assert len(session.accounting.ledger.usages) == 1
    finally:
        session.close()


def test_runner_does_not_publish_completed_without_evidence(
    tmp_path, monkeypatch
):
    configure_authorization(monkeypatch)

    def implementation(*args, **kwargs):
        return {"terminal_status": "completed"}

    monkeypatch.setattr(
        runner,
        "_run_pilot_impl",
        implementation,
    )

    with pytest.raises(Exception):
        invoke_campaign(tmp_path)

    # Evidence generation failed before completed finalization could commit.
    session = lifecycle.prepare_campaign_run(
        repo_root=tmp_path,
        authorization_path=tmp_path / "authorization.json",
        run_root=tmp_path / "run-a",
        campaign_root=tmp_path / "persistent-campaigns",
        schedule=RUN_SCHEDULE,
        candidate_budget=1,
        compute_limit_units=10_000_000,
        candidate_limit=1,
        reservation_allowance_units=1_000_000,
    )

    try:
        assert not session.already_terminal
        assert session.accounting.ledger.usages == ()
    finally:
        session.close()


def test_evidence_is_created_before_manifest_generation(
    tmp_path, monkeypatch
):
    configure_authorization(monkeypatch)

    events = []

    def implementation(*args, **kwargs):
        events.append("implementation")

        run_root = tmp_path / "run-a"
        run_root.mkdir(parents=True, exist_ok=True)

        evidence = run_root / "qualification.json"
        evidence.write_bytes(b'{"qualification":"passed"}')

        return {"terminal_status": "completed"}

    original_manifest = runner._campaign_evidence_manifest

    def checked_manifest(run_root):
        events.append("manifest")

        evidence = run_root / "qualification.json"
        assert evidence.is_file()
        assert evidence.read_bytes() == b'{"qualification":"passed"}'

        return original_manifest(run_root)

    monkeypatch.setattr(
        runner,
        "_run_pilot_impl",
        implementation,
    )
    monkeypatch.setattr(
        runner,
        "_campaign_evidence_manifest",
        checked_manifest,
    )

    result = invoke_campaign(tmp_path)

    assert result["terminal_status"] == "completed"
    assert events == ["implementation", "manifest"]


def test_generated_manifest_contains_actual_file_digest(
    tmp_path, monkeypatch
):
    configure_authorization(monkeypatch)

    content = b'{"qualification":"verified"}'

    def implementation(*args, **kwargs):
        run_root = tmp_path / "run-a"
        run_root.mkdir(parents=True, exist_ok=True)
        (run_root / "qualification.json").write_bytes(content)

        return {"terminal_status": "completed"}

    captured = {}
    original_manifest = runner._campaign_evidence_manifest

    def capture_manifest(run_root):
        manifest = original_manifest(run_root)
        captured.update(manifest)
        return manifest

    monkeypatch.setattr(
        runner,
        "_run_pilot_impl",
        implementation,
    )
    monkeypatch.setattr(
        runner,
        "_campaign_evidence_manifest",
        capture_manifest,
    )

    invoke_campaign(tmp_path)

    assert captured["files"]
    assert {
        "path": "qualification.json",
        "sha256": hashlib.sha256(content).hexdigest(),
    } in captured["files"]


def test_interrupted_terminal_result_is_finalized(
    tmp_path, monkeypatch
):
    configure_authorization(monkeypatch)

    def implementation(*args, **kwargs):
        return {
            "terminal_status": "interrupted",
            "reason": "controlled interruption",
        }

    monkeypatch.setattr(
        runner,
        "_run_pilot_impl",
        implementation,
    )

    args = campaign_args(tmp_path)
    normalized_schedule = runner._normalize_schedule(
        args["schedule"]
    )
    candidate_budget = runner._schedule_candidate_budget(
        normalized_schedule
    )

    result = invoke_campaign(tmp_path)

    assert result["terminal_status"] == "interrupted"

    session = lifecycle.prepare_campaign_run(
        repo_root=args["repo_root"],
        authorization_path=args["authorization_path"],
        run_root=args["run_root"],
        campaign_root=args["campaign_root"],
        schedule=normalized_schedule,
        candidate_budget=candidate_budget,
        compute_limit_units=args["compute_limit_units"],
        candidate_limit=candidate_budget,
        reservation_allowance_units=args[
            "reservation_allowance_units"
        ],
    )

    try:
        assert session.already_terminal
        assert session.existing_usage.terminal_status == "interrupted"
        assert len(session.accounting.ledger.usages) == 1
    finally:
        session.close()


def test_failed_terminal_run_is_not_reexecuted(
    tmp_path, monkeypatch
):
    configure_authorization(monkeypatch)

    calls = []

    def failing_impl(*args, **kwargs):
        calls.append(1)
        raise RuntimeError("failure")

    monkeypatch.setattr(
        runner,
        "_run_pilot_impl",
        failing_impl,
    )

    with pytest.raises(RuntimeError):
        invoke_campaign(tmp_path)

    result = invoke_campaign(
        tmp_path,
        resume=True,
    )

    assert len(calls) == 1
    assert result["campaign_already_terminal"] is True
    assert result["terminal_status"] == "failed"


def test_campaign_configuration_rejects_zero_compute_limit(
    tmp_path, monkeypatch
):
    configure_authorization(monkeypatch)

    with pytest.raises(Exception):
        invoke_campaign(
            tmp_path,
            compute_limit_units=0,
        )


def test_campaign_configuration_rejects_zero_reservation_allowance(
    tmp_path, monkeypatch
):
    configure_authorization(monkeypatch)

    with pytest.raises(Exception):
        invoke_campaign(
            tmp_path,
            reservation_allowance_units=0,
        )
