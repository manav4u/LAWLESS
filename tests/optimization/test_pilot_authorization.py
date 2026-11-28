from datetime import datetime, timedelta, timezone

import pytest

import lawless.optimization.pilot_authorization as auth
from lawless.optimization.pilot_runner import (
    PRODUCTION_SCHEDULE,
    _normalize_schedule,
    _schedule_candidate_budget,
    run_pilot,
)


COMMIT = "16378e4f0b226e7cdd45c5c14de513334084d542"


def reduced_schedule():
    return _normalize_schedule({
        "methods": ["GA"],
        "generations": 1,
        "population": 2,
        "sigma": 0.1,
        "optimizer_seed": 7,
        "search_seeds": [11, 23, 37],
        "heldout_seeds": [101, 211, 307],
        "max_steps": 2400,
        "wall_seconds": 1200,
    })


def production_schedule():
    return _normalize_schedule(PRODUCTION_SCHEDULE)


def make_approval(schedule, budget, now, commit=COMMIT):
    return {
        "schema_version": 1,
        "authorized": True,
        "issued_utc": (now - timedelta(minutes=1)).isoformat(),
        "expires_utc": (now + timedelta(minutes=30)).isoformat(),
        "checkout_commit": commit,
        "experiment_manifest_sha256": auth.planned_identity(),
        "schedule_manifest_sha256": auth.schedule_identity(
            schedule, budget
        ),
        "max_candidate_evaluations": budget,
        **auth.DELEGATION,
    }


def setup_authorization(
    tmp_path,
    monkeypatch,
    schedule,
    budget,
    now,
    *,
    authorized_budget=None,
):
    monkeypatch.setattr(auth, "current_commit", lambda _root: COMMIT)

    approval = make_approval(schedule, budget, now)
    if authorized_budget is not None:
        approval["max_candidate_evaluations"] = authorized_budget

    path = tmp_path / "authorization.json"
    auth.write_json(path, approval)
    return path


def inspect(schedule, budget, path, now, tmp_path):
    return auth.inspect_authorization(
        tmp_path,
        path,
        schedule,
        budget,
        now=now,
    )


def test_planned_manifest_budget():
    m = auth.planned_manifest()
    assert m["methods"] == ["GA", "OpenAI-ES", "CMA-ES"]
    assert m["seeds"] == [11, 23, 37]
    assert m["candidate_budget"] == 60
    assert m["episode_budget"] == 180


def test_identity_deterministic():
    assert auth.planned_identity() == auth.planned_identity()
    assert len(auth.planned_identity()) == 64


def test_planned_manifest_exact():
    assert auth.planned_manifest() == {
        "methods": ["GA", "OpenAI-ES", "CMA-ES"],
        "seeds": [11, 23, 37],
        "generations": 10,
        "population": 6,
        "sigma": 0.1,
        "seed": 7,
        "candidate_budget": 60,
        "episode_budget": 180,
    }


def test_authorization_denied_without_file(tmp_path):
    result = auth.inspect_authorization(
        tmp_path,
        tmp_path / "missing.json",
        reduced_schedule(),
        3,
    )
    assert result["authorized"] is False
    assert result["experiment_launched"] is False


def test_reduced_schedule_matching_authorization_passes(
    tmp_path, monkeypatch
):
    now = datetime.now(timezone.utc)
    schedule = reduced_schedule()
    budget = _schedule_candidate_budget(schedule)
    assert budget == 3

    path = setup_authorization(
        tmp_path, monkeypatch, schedule, budget, now
    )
    result = inspect(schedule, budget, path, now, tmp_path)

    assert result["authorized"] is True
    assert result["experiment_launched"] is False
    assert result["requested_candidate_evaluations"] == 3
    assert result["authorized_candidate_evaluations"] == 3
    assert result["schedule_manifest_sha256"] == (
        auth.schedule_identity(schedule, budget)
    )


def test_schedule_mismatch_denied(tmp_path, monkeypatch):
    now = datetime.now(timezone.utc)
    authorized_schedule = reduced_schedule()
    authorized_budget = _schedule_candidate_budget(
        authorized_schedule
    )
    path = setup_authorization(
        tmp_path, monkeypatch, authorized_schedule,
        authorized_budget, now,
    )

    changed_schedule = dict(authorized_schedule)
    changed_schedule["max_steps"] = 2399
    changed_budget = _schedule_candidate_budget(changed_schedule)

    result = inspect(
        changed_schedule, changed_budget, path, now, tmp_path
    )

    assert result["authorized"] is False
    assert result["failures"][0]["code"] == "schedule_identity"


def test_budget_exceeded_denied(tmp_path, monkeypatch):
    now = datetime.now(timezone.utc)
    schedule = reduced_schedule()
    budget = _schedule_candidate_budget(schedule)

    path = setup_authorization(
        tmp_path, monkeypatch, schedule, budget, now,
        authorized_budget=budget - 1,
    )
    result = inspect(schedule, budget, path, now, tmp_path)

    assert result["authorized"] is False
    assert result["failures"][0]["code"] == "budget"


def test_production_schedule_matching_authorization_passes(
    tmp_path, monkeypatch
):
    now = datetime.now(timezone.utc)
    schedule = production_schedule()
    budget = _schedule_candidate_budget(schedule)
    assert budget == 183

    path = setup_authorization(
        tmp_path, monkeypatch, schedule, budget, now
    )
    result = inspect(schedule, budget, path, now, tmp_path)

    assert result["authorized"] is True
    assert result["experiment_launched"] is False
    assert result["requested_candidate_evaluations"] == 183
    assert result["authorized_candidate_evaluations"] == 183
    assert result["schedule_manifest_sha256"] == (
        auth.schedule_identity(schedule, budget)
    )


def test_denial_occurs_before_adapter_construction(
    tmp_path, monkeypatch
):
    now = datetime.now(timezone.utc)
    schedule = reduced_schedule()
    budget = _schedule_candidate_budget(schedule)

    # The artifact binds the reduced schedule with a modified step cap.
    mismatched = dict(schedule)
    mismatched["max_steps"] = schedule["max_steps"] - 1
    path = setup_authorization(
        tmp_path, monkeypatch, mismatched,
        _schedule_candidate_budget(mismatched), now,
    )

    monkeypatch.setattr(auth, "current_commit", lambda _root: COMMIT)

    adapter_calls = []

    def adapter_factory(*args, **kwargs):
        adapter_calls.append((args, kwargs))
        raise AssertionError("Adapter must not be constructed")

    with pytest.raises(PermissionError):
        run_pilot(
            tmp_path,
            path,
            tmp_path / "run",
            adapter_factory=adapter_factory,
            watchdog_enabled=False,
            schedule=schedule,
        )

    assert adapter_calls == []


def test_authorization_module_is_inspection_only():
    import lawless.optimization.pilot_authorization as module

    assert not hasattr(module, "run_pilot")
    assert not hasattr(module, "launch_experiment")
