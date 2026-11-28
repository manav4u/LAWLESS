from __future__ import annotations

import json
import shutil
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from lawless.optimization import pilot_runner
from lawless.optimization.pilot_adapter import PilotAdapter, PilotTimeout
from lawless.optimization.pilot_authorization import (
    DELEGATION, planned_identity,
)


TEST_SCHEDULE = {
    "methods": ["GA"],
    "generations": 2,
    "population": 2,
    "sigma": 0.1,
    "optimizer_seed": 7,
    "search_seeds": [11],
    "heldout_seeds": [101],
    "max_steps": 20,
    "wall_seconds": 300,
}


def _schedule_for_method(method):
    schedule = dict(TEST_SCHEDULE)
    schedule["methods"] = [method]
    return schedule


def _git(root, *args):
    return subprocess.run(
        ["git", *args], cwd=root, check=True,
        capture_output=True, text=True,
    ).stdout.strip()


def _make_authorized_repo(tmp_path, schedule=None):
    source_root = Path(__file__).resolve().parents[2]
    root = tmp_path / "checkout"
    root.mkdir()

    for relative in pilot_runner.SOURCE_INVENTORY:
        source = source_root / relative
        assert source.is_file(), f"Missing source fixture: {relative}"
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)

    for relative in ("lawless/optimization/validate_compare.py",):
        source = source_root / relative
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)

    _git(root, "init")
    _git(root, "config", "user.name", "LAWLESS recovery test")
    _git(root, "config", "user.email", "recovery-test@example.invalid")
    _git(root, "add", ".")
    _git(root, "commit", "-m", "authorized recovery fixture")
    commit = _git(root, "rev-parse", "HEAD")

    schedule_to_authorize = (
        TEST_SCHEDULE if schedule is None else schedule
    )
    normalized_schedule = pilot_runner._normalize_schedule(
        schedule_to_authorize
    )
    candidate_budget = pilot_runner._schedule_candidate_budget(
        normalized_schedule
    )

    from lawless.optimization.pilot_authorization import schedule_identity

    bound_schedule_identity = schedule_identity(
        normalized_schedule, candidate_budget
    )

    now = datetime.now(timezone.utc)
    approval = {
        "schema_version": 1,
        "authorized": True,
        "issued_utc": (now - timedelta(minutes=2)).isoformat(),
        "expires_utc": (now + timedelta(days=2)).isoformat(),
        "checkout_commit": commit,
        "experiment_manifest_sha256": planned_identity(),
        "max_candidate_evaluations": candidate_budget,
        "schedule_manifest_sha256": bound_schedule_identity,
        **DELEGATION,
    }
    authorization_path = tmp_path / "authorization.json"
    authorization_path.write_text(
        json.dumps(approval, indent=2), encoding="utf-8"
    )
    return root, authorization_path


class DeterministicFakeAdapter(PilotAdapter):
    def run_episode(self, vector, seed):
        value = float(vector.reshape(-1)[0].item())
        success = bool((value >= 0.0) != (int(seed) == 23))
        return {"seed": int(seed), "success": success, "steps": 1}


class InterruptOnceAdapter(DeterministicFakeAdapter):
    interrupted = False

    def run_episode(self, vector, seed):
        if not type(self).interrupted:
            type(self).interrupted = True
            raise KeyboardInterrupt()
        return super().run_episode(vector, seed)


class TimeoutOnceAdapter(DeterministicFakeAdapter):
    timed_out = False

    def run_episode(self, vector, seed):
        if not type(self).timed_out:
            type(self).timed_out = True
            raise PilotTimeout("Injected deterministic timeout")
        return super().run_episode(vector, seed)


def _factory(adapter_type):
    return lambda deadline, max_steps: adapter_type(
        deadline, max_steps
    )


def _run(root, authorization, output, adapter_type, resume=False,
         schedule=TEST_SCHEDULE):
    return pilot_runner.run_pilot(
        root,
        authorization,
        output,
        resume=resume,
        adapter_factory=_factory(adapter_type),
        watchdog_enabled=False,
        schedule=schedule,
    )


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _assert_completed_accounting(result, expected_episode_starts):
    accounting = result["accounting"]
    assert accounting["candidates_started"] == 5
    assert accounting["episodes_started"] == expected_episode_starts
    assert accounting["episodes_completed"] == 5
    assert accounting["fitnesses_recorded"] == 5
    assert accounting["candidates_committed"] == 5
    assert accounting["active_candidate"] is None
    assert accounting["active_episode"] is None


def _assert_reduced_schedule_evidence_withheld(output):
    output = Path(output)

    # Reduced schedules must not produce production acceptance evidence.
    assert not (output / "c1").exists()
    assert not (output / "c2").exists()
    assert not (output / "c3").exists()
    assert not (output / "c5").exists()

    incomplete = _read(output / "incomplete_run.json")
    assert incomplete["search_complete"] is True
    assert incomplete["production_schedule"] is False


@pytest.mark.parametrize("method", ["GA", "OpenAI-ES", "CMA-ES"])
def test_run_pilot_interruption_resume_matches_uninterrupted(
    tmp_path, method,
):
    schedule = _schedule_for_method(method)
    root, authorization = _make_authorized_repo(
        tmp_path, schedule=schedule
    )
    interrupted_output = tmp_path / "interrupted-run"

    # Reset the deterministic interruption for every parameterized run.
    InterruptOnceAdapter.interrupted = False

    first = _run(
        root,
        authorization,
        interrupted_output,
        InterruptOnceAdapter,
        schedule=schedule,
    )

    assert first["terminal_status"] == "interrupted"
    assert first["search_complete"] is False
    assert first["candidate_starts"] == 1
    assert first["episode_starts"] == 1
    assert first["accounting"]["episodes_completed"] == 0
    assert first["accounting"]["active_candidate"] is not None
    assert first["accounting"]["active_episode"] is None
    assert (interrupted_output / "checkpoint.json").is_file()
    assert (interrupted_output / "incomplete_run.json").is_file()

    # Verify that the interruption occurred after the ask-boundary
    # checkpoint persisted the pending population and optimizer state.
    interrupted_payload = _read(
        interrupted_output / "checkpoint.json"
    )["payload"]

    assert interrupted_payload["current_candidates"] is not None
    assert interrupted_payload["candidate_index"] == 0
    assert interrupted_payload["fitnesses"] == []
    assert interrupted_payload["optimizer_state"] is not None

    resumed = _run(
        root,
        authorization,
        interrupted_output,
        InterruptOnceAdapter,
        resume=True,
        schedule=schedule,
    )

    assert resumed["terminal_status"] == "completed"
    assert resumed["search_complete"] is True
    _assert_completed_accounting(resumed, 6)

    baseline_output = tmp_path / "baseline-run"
    baseline = _run(
        root,
        authorization,
        baseline_output,
        DeterministicFakeAdapter,
        schedule=schedule,
    )

    assert baseline["terminal_status"] == "completed"
    assert baseline["search_complete"] is True
    _assert_completed_accounting(baseline, 5)

    resumed_checkpoint = _read(
        interrupted_output / "checkpoint.json"
    )["payload"]
    baseline_checkpoint = _read(
        baseline_output / "checkpoint.json"
    )["payload"]

    # Generation records, including the post-interruption generations,
    # must be identical to the uninterrupted baseline.
    assert resumed_checkpoint["records"] == baseline_checkpoint["records"]

    # Optimizer state at the completed checkpoint must be equivalent.
    assert (
        resumed_checkpoint["optimizer_state"]
        == baseline_checkpoint["optimizer_state"]
    )

    # Runtime is inherently wall-clock dependent. Normalize it before
    # comparing the remaining summaries.
    resumed_summaries = resumed_checkpoint["summaries"]
    baseline_summaries = baseline_checkpoint["summaries"]
    for resumed_row, baseline_row in zip(
        resumed_summaries, baseline_summaries
    ):
        resumed_row.pop("runtime_seconds")
        baseline_row.pop("runtime_seconds")
    assert resumed_summaries == baseline_summaries

    assert resumed_checkpoint["heldout"] == baseline_checkpoint["heldout"]

    _assert_reduced_schedule_evidence_withheld(interrupted_output)
    _assert_reduced_schedule_evidence_withheld(baseline_output)


def test_run_pilot_timeout_checkpoint_can_resume(tmp_path):
    root, authorization = _make_authorized_repo(tmp_path)
    output = tmp_path / "timeout-run"

    TimeoutOnceAdapter.timed_out = False
    first = _run(root, authorization, output, TimeoutOnceAdapter)

    assert first["terminal_status"] == "timed_out"
    assert first["candidate_starts"] == 1
    assert first["episode_starts"] == 1
    assert first["accounting"]["episodes_completed"] == 0
    assert first["accounting"]["active_candidate"] is not None
    assert first["accounting"]["active_episode"] is None
    assert (output / "checkpoint.json").is_file()

    resumed = _run(
        root, authorization, output,
        TimeoutOnceAdapter, resume=True,
    )
    assert resumed["terminal_status"] == "completed"
    _assert_completed_accounting(resumed, 6)


def test_resume_rejects_tampered_checkpoint(tmp_path):
    root, authorization = _make_authorized_repo(tmp_path)
    output = tmp_path / "tamper-run"

    InterruptOnceAdapter.interrupted = False
    first = _run(
        root, authorization, output, InterruptOnceAdapter
    )
    assert first["terminal_status"] == "interrupted"

    checkpoint = output / "checkpoint.json"
    record = _read(checkpoint)
    record["payload"]["method_index"] = 2
    checkpoint.write_text(json.dumps(record), encoding="utf-8")

    with pytest.raises(ValueError, match="integrity"):
        _run(
            root, authorization, output,
            InterruptOnceAdapter, resume=True,
        )


def test_resume_revalidates_authorization_commit(tmp_path):
    root, authorization = _make_authorized_repo(tmp_path)
    output = tmp_path / "authorization-run"

    InterruptOnceAdapter.interrupted = False
    first = _run(
        root, authorization, output, InterruptOnceAdapter
    )
    assert first["terminal_status"] == "interrupted"

    approval = _read(authorization)
    approval["checkout_commit"] = "0" * 40
    authorization.write_text(json.dumps(approval), encoding="utf-8")

    with pytest.raises(PermissionError, match="authorization denied"):
        _run(
            root, authorization, output,
            InterruptOnceAdapter, resume=True,
        )


def test_resume_rejects_schedule_change(tmp_path):
    root, authorization = _make_authorized_repo(tmp_path)
    output = tmp_path / "schedule-run"

    InterruptOnceAdapter.interrupted = False
    first = _run(
        root, authorization, output, InterruptOnceAdapter
    )
    assert first["terminal_status"] == "interrupted"

    changed = dict(TEST_SCHEDULE)
    changed["population"] = 3

    with pytest.raises(
        PermissionError, match="Pilot authorization denied"
    ):
        _run(
            root, authorization, output,
            InterruptOnceAdapter, resume=True,
            schedule=changed,
        )


def test_schedule_validation_and_budget():
    with pytest.raises(ValueError, match="methods"):
        pilot_runner._normalize_schedule({"methods": []})

    with pytest.raises(ValueError, match="generations"):
        pilot_runner._normalize_schedule({"generations": 0})

    with pytest.raises(ValueError, match="search_seeds"):
        pilot_runner._normalize_schedule({"search_seeds": []})

    production = pilot_runner._normalize_schedule(None)
    assert production == pilot_runner.PRODUCTION_SCHEDULE

    assert pilot_runner._schedule_candidate_budget(TEST_SCHEDULE) == 5
    assert pilot_runner._schedule_candidate_budget(production) == 183
