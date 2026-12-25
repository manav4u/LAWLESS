import json

import pytest

from lawless.optimization.pilot_recovery import (
    atomic_write_checkpoint,
    canonical_bytes,
    checkpoint_identity,
    make_checkpoint,
    payload_hash,
    read_checkpoint,
    require_checkpoint_fields,
    validate_accounting,
    verify_checkpoint,
    verify_resume_identity,
)


def test_canonical_bytes_are_deterministic():
    left = {"b": 2, "a": 1}
    right = {"a": 1, "b": 2}
    assert canonical_bytes(left) == canonical_bytes(right)


def test_payload_hash_is_deterministic():
    payload = {"experiment_id": "test", "generation": 1}
    assert payload_hash(payload) == payload_hash(payload)


def test_checkpoint_roundtrip():
    payload = {
        "experiment_id": "test",
        "generation": 2,
        "candidate_index": 1,
    }
    record = make_checkpoint(payload)
    assert verify_checkpoint(record) == payload


def test_checkpoint_hash_rejects_mutation():
    payload = {"generation": 1}
    record = make_checkpoint(payload)
    record["payload"]["generation"] = 2
    with pytest.raises(ValueError):
        verify_checkpoint(record)


def test_checkpoint_rejects_wrong_schema():
    record = make_checkpoint({"generation": 1})
    record["schema_version"] = -1
    with pytest.raises(ValueError):
        verify_checkpoint(record)


def test_checkpoint_rejects_non_object():
    with pytest.raises(ValueError):
        verify_checkpoint([])


def test_atomic_checkpoint_roundtrip(tmp_path):
    path = tmp_path / "checkpoint.json"
    payload = {"experiment_id": "test", "generation": 4}
    atomic_write_checkpoint(path, payload)
    assert read_checkpoint(path) == payload


def test_atomic_checkpoint_overwrites_atomically(tmp_path):
    path = tmp_path / "checkpoint.json"
    atomic_write_checkpoint(path, {"generation": 1})
    atomic_write_checkpoint(path, {"generation": 2})
    assert read_checkpoint(path) == {"generation": 2}


def test_read_checkpoint_rejects_corrupt_file(tmp_path):
    path = tmp_path / "checkpoint.json"
    path.write_text("{broken", encoding="utf-8")
    with pytest.raises(ValueError):
        read_checkpoint(path)


def test_resume_identity_matches():
    payload = {
        "experiment_id": "pilot-test",
        "manifest_sha256": "m1",
        "checkout_commit": "c1",
        "source_sha256": "s1",
    }
    expected = checkpoint_identity(payload)
    assert verify_resume_identity(payload, expected)


@pytest.mark.parametrize(
    "field,value",
    [
        ("experiment_id", "other"),
        ("manifest_sha256", "other"),
        ("checkout_commit", "other"),
        ("source_sha256", "other"),
    ],
)
def test_resume_identity_rejects_mismatch(field, value):
    payload = {
        "experiment_id": "pilot-test",
        "manifest_sha256": "m1",
        "checkout_commit": "c1",
        "source_sha256": "s1",
    }
    expected = checkpoint_identity(payload)
    expected[field] = value
    with pytest.raises(ValueError):
        verify_resume_identity(payload, expected)


def test_verify_resume_identity_rejects_empty_expectation():
    payload = checkpoint_identity(dict(
        experiment_id="pilot-1",
        manifest_sha256="a" * 64,
        checkout_commit="bb1d558",
        source_sha256="b" * 64,
        schedule_manifest_sha256="c" * 64,
    ))
    with pytest.raises(
        ValueError, match="Checkpoint identity expectation is empty"
    ):
        verify_resume_identity(payload, dict())


def test_require_checkpoint_fields():
    payload = {"a": 1, "b": 2}
    require_checkpoint_fields(payload, ["a", "b"])


def test_require_checkpoint_fields_rejects_missing():
    payload = {"a": 1}
    with pytest.raises(ValueError):
        require_checkpoint_fields(payload, ["a", "b"])


def test_validate_accounting_accepts_nonnegative_integers():
    validate_accounting({
        "candidate_started": 1,
        "episode_started": 2,
        "episode_completed": 1,
        "fitness_recorded": 0,
        "candidate_committed": 0,
    })


@pytest.mark.parametrize(
    "value",
    [True, -1, 1.5, None, "1"],
)
def test_validate_accounting_rejects_bad_counts(value):
    record = {
        "candidate_started": 1,
        "episode_started": 1,
        "episode_completed": 0,
        "fitness_recorded": 0,
        "candidate_committed": 0,
    }
    record["episode_started"] = value
    with pytest.raises(ValueError):
        validate_accounting(record)
