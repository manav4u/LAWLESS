import hashlib
import json
import os
import tempfile
from pathlib import Path


CHECKPOINT_SCHEMA = 1


def canonical_bytes(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def payload_hash(payload):
    return sha256_bytes(canonical_bytes(payload))

def make_checkpoint(payload):
    if not isinstance(payload, dict):
        raise TypeError("Checkpoint payload must be a dict")
    return {
        "schema_version": CHECKPOINT_SCHEMA,
        "payload": payload,
        "payload_sha256": payload_hash(payload),
    }


def verify_checkpoint(record):
    if not isinstance(record, dict):
        raise ValueError("Checkpoint must be an object")
    if record.get("schema_version") != CHECKPOINT_SCHEMA:
        raise ValueError("Unsupported checkpoint schema")
    payload = record.get("payload")
    if not isinstance(payload, dict):
        raise ValueError("Missing checkpoint payload")

    expected = record.get("payload_sha256")
    actual = payload_hash(payload)
    if not isinstance(expected, str) or expected != actual:
        raise ValueError("Checkpoint integrity mismatch")
    return payload


def read_checkpoint(path):
    path = Path(path)
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("Checkpoint unreadable") from exc
    return verify_checkpoint(record)

def atomic_write_checkpoint(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = make_checkpoint(payload)
    data = canonical_bytes(record)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp",
        dir=str(path.parent),
    )
    tmp_path = Path(tmp_name)

    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_path, path)
        try:
            dir_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass

    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return record["payload_sha256"]


def checkpoint_identity(payload):
    fields = (
        "experiment_id",
        "manifest_sha256",
        "checkout_commit",
        "source_sha256",
        "schedule_manifest_sha256",
    )
    return {key: payload.get(key) for key in fields}

def verify_resume_identity(payload, expected):
    if not expected:
        raise ValueError("Checkpoint identity expectation is empty")
    actual = checkpoint_identity(payload)
    unknown = sorted(set(expected) - set(actual))
    if unknown:
        raise ValueError(
            "Unknown checkpoint identity keys: " + str(unknown)
        )
    for key, value in expected.items():
        if actual.get(key) != value:
            raise ValueError("Checkpoint identity mismatch: " + str(key))
    return True


def require_checkpoint_fields(payload, fields):
    missing = [key for key in fields if key not in payload]
    if missing:
        raise ValueError(f"Checkpoint fields missing: {missing}")

ACCOUNTING_FIELDS = (
    "candidate_started", "episode_started",
    "episode_completed", "fitness_recorded",
    "candidate_committed",
)


def validate_accounting(record):
    if not isinstance(record, dict):
        raise ValueError("Accounting must be an object")
    for key in ACCOUNTING_FIELDS:
        value = record.get(key)
        if type(value) is not int or value < 0:
            raise ValueError(f"Invalid accounting count: {key}")
