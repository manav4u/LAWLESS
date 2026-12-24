import pytest

from lawless.optimization.pilot_accounting import RecoveryAccounting
from lawless.optimization.pilot_recovery import validate_accounting


def test_accounting_starts_empty():
    a = RecoveryAccounting()
    s = a.snapshot()
    assert s["candidates_started"] == 0
    assert s["episodes_started"] == 0
    assert s["episodes_completed"] == 0
    assert s["fitnesses_recorded"] == 0
    assert s["candidates_committed"] == 0
    assert s["active_candidate"] is None
    assert s["active_episode"] is None


def test_candidate_and_episode_lifecycle():
    a = RecoveryAccounting()
    a.candidate_start("candidate-1")
    a.episode_start(11)
    a.episode_complete({"seed": 11, "success": True, "steps": 1})
    a.fitness_recorded(1.0)
    a.candidate_committed()
    s = a.snapshot()
    assert s["candidates_started"] == 1
    assert s["episodes_started"] == 1
    assert s["episodes_completed"] == 1
    assert s["fitnesses_recorded"] == 1
    assert s["candidates_committed"] == 1
    assert s["active_candidate"] is None
    assert s["active_episode"] is None


def test_interrupted_episode_is_not_completed():
    a = RecoveryAccounting()
    a.candidate_start("candidate-2")
    a.episode_start(23)
    a.abandon_interrupted_episode()
    s = a.snapshot()
    assert s["episodes_started"] == 1
    assert s["episodes_completed"] == 0
    assert s["active_episode"] is None
    assert s["active_candidate"] is not None
    assert s["receipts"] == []


def test_completed_episode_receipt_is_retained():
    a = RecoveryAccounting()
    a.candidate_start("candidate-3")
    a.episode_start(37)
    result = {"seed": 37, "success": False, "steps": 100}
    a.episode_complete(result)
    s = a.snapshot()
    assert s["episodes_completed"] == 1
    assert len(s["receipts"]) == 1
    assert s["receipts"][0] == {
        "candidate_id": "candidate-3",
        "phase": "search",
        "seed": 37,
        "success": False,
        "steps": 100,
    }


def test_multiple_episode_accounting():
    a = RecoveryAccounting()
    a.candidate_start("candidate-4")
    for seed in (11, 23, 37):
        a.episode_start(seed)
        a.episode_complete(
            {"seed": seed, "success": seed == 23, "steps": 1}
        )
    s = a.snapshot()
    assert s["episodes_started"] == 3
    assert s["episodes_completed"] == 3
    assert len(s["receipts"]) == 3
    a.validate()


def test_accounting_snapshot_restores():
    a = RecoveryAccounting()
    a.candidate_start("candidate-5")
    a.episode_start(101)
    a.episode_complete({"seed": 101, "success": True, "steps": 1})
    a.fitness_recorded(1.0)
    a.candidate_committed()
    snapshot = a.snapshot()

    restored = RecoveryAccounting.restore(snapshot)

    assert restored.snapshot() == snapshot


def test_interrupted_state_roundtrips():
    a = RecoveryAccounting()
    a.candidate_start("candidate-6")
    a.episode_start(211)
    a.abandon_interrupted_episode()
    snapshot = a.snapshot()

    restored = RecoveryAccounting.restore(snapshot)

    assert restored.snapshot() == snapshot
    assert restored.snapshot()["episodes_completed"] == 0
    assert restored.snapshot()["active_episode"] is None
    assert restored.snapshot()["active_candidate"] is not None


def test_structural_accounting_validation():
    a = RecoveryAccounting()
    a.candidate_start("candidate-7")
    a.episode_start(307)
    a.episode_complete({"seed": 307, "success": False, "steps": 1})
    s = a.snapshot()
    normalized = {
        "candidate_started": s["candidates_started"],
        "episode_started": s["episodes_started"],
        "episode_completed": s["episodes_completed"],
        "fitness_recorded": s["fitnesses_recorded"],
        "candidate_committed": s["candidates_committed"],
    }
    validate_accounting(normalized)


@pytest.mark.parametrize("bad_value", [-1, 1.5, True, "1", None])
def test_structural_validator_rejects_invalid_counts(bad_value):
    record = {
        "candidate_started": 0,
        "episode_started": 0,
        "episode_completed": 0,
        "fitness_recorded": 0,
        "candidate_committed": 0,
    }
    record["episode_completed"] = bad_value
    with pytest.raises(ValueError):
        validate_accounting(record)


def test_structural_validator_rejects_missing_field():
    record = {
        "candidate_started": 0,
        "episode_started": 0,
        "episode_completed": 0,
        "fitness_recorded": 0,
    }
    with pytest.raises(ValueError):
        validate_accounting(record)


@pytest.mark.parametrize(
    "active_candidate",
    (
        "candidate-1",
        [],
        {"id": "candidate-1", "phase": "search"},
    ),
)
def test_restore_reports_a_malformed_active_candidate_as_value_error(active_candidate):
    """A corrupt snapshot must fail the same way for every bad field.

    The counter cross-checks read ``active_candidate`` before its shape was
    validated, so a malformed record escaped as KeyError or TypeError instead
    of the ValueError that restore() documents for every other bad field.
    """
    snapshot = RecoveryAccounting().snapshot()
    snapshot["candidates_started"] = 1
    snapshot["active_candidate"] = active_candidate

    with pytest.raises(ValueError):
        RecoveryAccounting.restore(snapshot)


def test_episode_start_rejects_recorded_fitness():
    a = RecoveryAccounting()
    a.candidate_start("c1")
    a.episode_start(11)
    result = dict(seed=11, success=True, steps=5)
    a.episode_complete(result)
    a.fitness_recorded(1.25)
    with pytest.raises(ValueError):
        a.episode_start(12)


def test_episode_start_after_commit_round_trips():
    a = RecoveryAccounting()
    a.candidate_start("c1")
    a.episode_start(11)
    a.episode_complete(dict(seed=11, success=True, steps=5))
    a.fitness_recorded(1.25)
    a.candidate_committed()
    snapshot = a.snapshot()
    restored = RecoveryAccounting.restore(snapshot)
    assert restored.snapshot() == snapshot
    restored.candidate_start("c2")
