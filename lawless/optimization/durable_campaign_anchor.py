
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import tempfile
from decimal import Decimal, ROUND_CEILING
from pathlib import Path
from typing import Any


class _FileLock:
    def __init__(self, path: Path):
        self.path = path
        self.stream = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("a+b")
        fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if self.stream is not None:
            fcntl.flock(self.stream.fileno(), fcntl.LOCK_UN)
            self.stream.close()
        return False


UNIT_CONVENTION = "wall-clock-microseconds-v1"
ANCHOR_SCHEMA = 1


class DurableAnchorError(RuntimeError):
    """Durable anchor state is missing, inconsistent, or unverifiable."""


class PendingOperationError(DurableAnchorError):
    """A prepared operation is awaiting explicit retry completion."""


def canonical(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def record_hash(record: dict) -> str:
    return sha256_bytes(canonical(record))


def elapsed_to_units(elapsed_seconds: float) -> int:
    if isinstance(elapsed_seconds, bool):
        raise ValueError("elapsed_seconds must be numeric")

    if not isinstance(elapsed_seconds, (float, int)):
        raise ValueError("elapsed_seconds must be numeric")

    value = float(elapsed_seconds)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("elapsed_seconds must be finite and positive")

    return int(
        (Decimal.from_float(value) * Decimal(1_000_000))
        .to_integral_value(rounding=ROUND_CEILING)
    )


def validate_timing_record(record: dict) -> int:
    if not isinstance(record, dict):
        raise ValueError("Timing record must be a JSON object")

    elapsed = record.get("elapsed_seconds")
    if isinstance(elapsed, bool) or not isinstance(elapsed, (int, float)):
        raise ValueError("Missing or invalid elapsed_seconds")

    if not math.isfinite(float(elapsed)) or float(elapsed) <= 0:
        raise ValueError("elapsed_seconds must be finite and positive")

    required = {
        "candidate_id": str,
        "phase": str,
        "method": str,
        "seed": int,
        "started_epoch": (float, int),
        "ended_epoch": (float, int),
        "status": str,
    }
    for name, expected in required.items():
        value = record.get(name)
        if isinstance(value, bool) or not isinstance(value, expected):
            raise ValueError(f"Invalid timing field: {name}")

    started = float(record["started_epoch"])
    ended = float(record["ended_epoch"])
    elapsed = float(elapsed)

    if not math.isfinite(started) or not math.isfinite(ended):
        raise ValueError("Epoch timestamps must be finite")

    if ended < started:
        raise ValueError("ended_epoch must not precede started_epoch")

    wall_elapsed = ended - started
    if abs(elapsed - wall_elapsed) > 5.0:
        raise ValueError("elapsed_seconds disagrees with epoch timestamps")

    if record["phase"] not in ("search", "heldout"):
        raise ValueError("Invalid phase")
    if record["status"] not in ("returned", "error"):
        raise ValueError("Invalid status")

    generation = record.get("generation")
    if record["phase"] == "heldout":
        if generation is not None:
            raise ValueError("Heldout generation must be null")
    elif isinstance(generation, bool) or not isinstance(generation, int):
        raise ValueError("Search generation must be an integer")

    error = record.get("error")
    if record["status"] == "returned":
        if error is not None:
            raise ValueError("Returned timing record must have null error")
    else:
        if (
            not isinstance(error, dict)
            or not isinstance(error.get("type"), str)
            or not isinstance(error.get("message"), str)
        ):
            raise ValueError("Malformed error timing record")

    return elapsed_to_units(float(elapsed))


def validate_evidence(
    evidence_path: str | Path,
    line_number: int,
    expected_sha256: str,
    expected_candidate_id: str,
    expected_phase: str,
    expected_method: str,
    expected_seed: int,
    expected_generation: int | None,
    expected_status: str,
    unit_convention: str = UNIT_CONVENTION,
) -> dict:
    if unit_convention != UNIT_CONVENTION:
        raise DurableAnchorError("Unsupported unit convention")

    if (
        isinstance(line_number, bool)
        or not isinstance(line_number, int)
        or line_number < 1
    ):
        raise ValueError("Invalid line number")

    if len(expected_sha256) != 64:
        raise ValueError("Invalid evidence SHA-256")

    path = Path(evidence_path)
    try:
        with path.open("rb") as stream:
            for _ in range(line_number - 1):
                if stream.readline() == b"":
                    raise ValueError("Evidence line missing")
            raw = stream.readline()
    except OSError as exc:
        raise DurableAnchorError("Cannot read timing evidence") from exc

    if not raw or not raw.endswith(b"\n"):
        raise ValueError("Incomplete timing evidence record")

    observed_hash = sha256_bytes(raw)
    if observed_hash != expected_sha256:
        raise DurableAnchorError("Timing evidence hash mismatch")

    try:
        record = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise ValueError("Malformed timing evidence JSON") from exc

    actual_units = validate_timing_record(record)

    expected_fields = {
        "candidate_id": expected_candidate_id,
        "phase": expected_phase,
        "method": expected_method,
        "seed": expected_seed,
        "generation": expected_generation,
        "status": expected_status,
    }
    for name, expected in expected_fields.items():
        if record.get(name) != expected:
            raise DurableAnchorError(
                f"Timing evidence identity mismatch: {name}"
            )

    return {
        "measurement_source": (
            f"{path.name}:{line_number}:{observed_hash}"
        ),
        "evidence_sha256": observed_hash,
        "evidence_file": path.name,
        "evidence_line": line_number,
        "candidate_id": expected_candidate_id,
        "phase": expected_phase,
        "method": expected_method,
        "seed": expected_seed,
        "generation": expected_generation,
        "status": expected_status,
        "actual_units": actual_units,
        "unit_convention": UNIT_CONVENTION,
    }


class DurableCampaignAnchor:
    """
    Single-writer POSIX durable anchor.

    A prepared journal operation is not committed. Only explicit completion
    of that exact operation advances the durable head.

    Trust domain: local host, OS, and filesystem. Whole-system rollback,
    hostile administrators, and cross-host fork detection are unsupported.
    """

    def __init__(
        self,
        anchor_dir: str | Path,
        campaign_id: str,
        manifest_sha256: str,
        schedule_sha256: str,
        compute_limit_units: int,
        candidate_limit: int,
    ):
        self.directory = Path(anchor_dir)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.campaign_id = campaign_id
        self.manifest_sha256 = manifest_sha256
        self.schedule_sha256 = schedule_sha256
        self.compute_limit_units = compute_limit_units
        self.candidate_limit = candidate_limit

        self.head_path = self.directory / "head.json"
        self.journal_path = self.directory / "journal.jsonl"
        self.lock_path = self.directory / "writer.lock"
        self.pending_path = self.directory / "pending-operation.json"
        self.snapshots_dir = self.directory / "snapshots"
        self.snapshots_dir.mkdir(exist_ok=True)

        self._validate_identity()

    def _validate_identity(self):
        if not self.campaign_id:
            raise ValueError("campaign_id required")
        for value in (self.manifest_sha256, self.schedule_sha256):
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(c not in "0123456789abcdef" for c in value)
            ):
                raise ValueError("Invalid identity SHA-256")
        for value in (
            self.compute_limit_units,
            self.candidate_limit,
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError("Limits must be positive integers")

    def _lock(self):
        return _FileLock(self.lock_path)

    def _snapshot_path(self, digest: str) -> Path:
        if len(digest) != 64:
            raise DurableAnchorError("Invalid snapshot digest")
        return self.snapshots_dir / f"{digest}.json"

    def _atomic_write(self, path: Path, data: bytes):
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(
            prefix=f".{path.name}.",
            dir=str(path.parent),
        )
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
            self._fsync_dir(path.parent)
        except Exception:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
            raise

    @staticmethod
    def _fsync_dir(path: Path):
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def _write_head(self, head: dict):
        self._atomic_write(self.head_path, canonical(head))

    def _read_head(self) -> dict:
        try:
            value = json.loads(self.head_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise DurableAnchorError("Cannot read durable head") from exc
        if not isinstance(value, dict):
            raise DurableAnchorError("Malformed head")
        return value

    def _append_journal(self, entry: dict):
        raw = canonical(entry) + b"\n"
        self.journal_path.parent.mkdir(parents=True, exist_ok=True)
        with self.journal_path.open("ab") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        self._fsync_dir(self.journal_path.parent)
    def _operation_hash(
        self,
        operation_id: str,
        record: dict,
        snapshot_sha256: str,
    ) -> str:
        payload = {
            "schema_version": ANCHOR_SCHEMA,
            "campaign_id": self.campaign_id,
            "operation_id": operation_id,
            "record": record,
            "snapshot_sha256": snapshot_sha256,
        }
        return sha256_bytes(canonical(payload))

    def _operation_marker(self, entry: dict) -> dict:
        return {
            "schema_version": ANCHOR_SCHEMA,
            "campaign_id": self.campaign_id,
            "operation_id": entry["operation_id"],
            "operation_hash": entry["operation_hash"],
            "record": entry["record"],
            "snapshot_sha256": entry["snapshot_sha256"],
            "previous_journal_hash": entry["previous_journal_hash"],
            "entry_hash": entry["entry_hash"],
        }

    def _read_pending_marker(self) -> dict | None:
        try:
            raw = self.pending_path.read_bytes()
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise DurableAnchorError(
                "Cannot read pending operation marker"
            ) from exc

        try:
            marker = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise DurableAnchorError(
                "Malformed pending operation marker"
            ) from exc

        required = {
            "schema_version",
            "campaign_id",
            "operation_id",
            "operation_hash",
            "record",
            "snapshot_sha256",
            "previous_journal_hash",
            "entry_hash",
        }

        if not isinstance(marker, dict) or set(marker) != required:
            raise DurableAnchorError(
                "Invalid pending operation marker structure"
            )

        if marker["schema_version"] != ANCHOR_SCHEMA:
            raise DurableAnchorError(
                "Pending marker schema mismatch"
            )

        if marker["campaign_id"] != self.campaign_id:
            raise DurableAnchorError(
                "Pending marker campaign mismatch"
            )

        if not isinstance(marker["operation_id"], str) or not marker["operation_id"]:
            raise DurableAnchorError(
                "Invalid pending marker operation ID"
            )

        if not isinstance(marker["record"], dict):
            raise DurableAnchorError(
                "Invalid pending marker record"
            )

        self._validate_record(marker["record"])

        for name in (
            "operation_hash",
            "snapshot_sha256",
            "entry_hash",
        ):
            value = marker[name]
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(c not in "0123456789abcdef" for c in value)
            ):
                raise DurableAnchorError(
                    f"Invalid pending marker {name}"
                )

        predecessor = marker["previous_journal_hash"]
        if predecessor is not None and (
            not isinstance(predecessor, str)
            or len(predecessor) != 64
            or any(c not in "0123456789abcdef" for c in predecessor)
        ):
            raise DurableAnchorError(
                "Invalid pending marker predecessor"
            )

        expected_hash = self._operation_hash(
            marker["operation_id"],
            marker["record"],
            marker["snapshot_sha256"],
        )

        if marker["operation_hash"] != expected_hash:
            raise DurableAnchorError(
                "Pending marker operation hash mismatch"
            )

        if (
            marker["record"].get("ledger_sha256")
            != marker["snapshot_sha256"]
        ):
            raise DurableAnchorError(
                "Pending marker snapshot binding mismatch"
            )

        return marker

    def _write_pending_marker(self, entry: dict):
        marker = self._operation_marker(entry)
        self._atomic_write(
            self.pending_path,
            canonical(marker),
        )

    def _cleanup_pending_marker(self):
        try:
            self.pending_path.unlink()
        except FileNotFoundError:
            return

        self._fsync_dir(self.pending_path.parent)

    def _validate_marker_entry(
        self,
        marker: dict,
        entry: dict,
    ):
        if not isinstance(entry, dict):
            raise DurableAnchorError(
                "Malformed operation entry"
            )

        if entry.get("operation_id") != marker["operation_id"]:
            raise DurableAnchorError(
                "Pending marker operation ID mismatch"
            )

        if entry.get("operation_hash") != marker["operation_hash"]:
            raise DurableAnchorError(
                "Pending marker operation hash mismatch"
            )

        if entry.get("record") != marker["record"]:
            raise DurableAnchorError(
                "Pending marker record mismatch"
            )

        if entry.get("snapshot_sha256") != marker["snapshot_sha256"]:
            raise DurableAnchorError(
                "Pending marker snapshot mismatch"
            )

        if (
            entry.get("previous_journal_hash")
            != marker["previous_journal_hash"]
        ):
            raise DurableAnchorError(
                "Pending marker predecessor mismatch"
            )

        if entry.get("entry_hash") != marker["entry_hash"]:
            raise DurableAnchorError(
                "Pending marker journal entry mismatch"
            )

        expected_operation_hash = self._operation_hash(
            entry["operation_id"],
            entry["record"],
            entry["snapshot_sha256"],
        )

        if entry["operation_hash"] != expected_operation_hash:
            raise DurableAnchorError(
                "Journal operation hash mismatch"
            )

        expected_marker = self._operation_marker(entry)
        if marker != expected_marker:
            raise DurableAnchorError(
                "Pending marker payload disagreement"
            )

    def _check_pending_marker_state(
        self,
        head: dict,
        committed: dict,
        pending: list[dict],
    ) -> str:
        """
        Validate the durable marker against the journal and head.

        Returns:
            "none": no marker and no pending operation.
            "pending": marker exactly matches the pending entry.
            "committed": marker matched the already-advanced head and
                         cleanup was attempted.

        This method never advances the head or publishes a ledger.
        """
        marker = self._read_pending_marker()

        if marker is None:
            if pending:
                raise DurableAnchorError(
                    "Prepared journal entry has no pending marker"
                )
            return "none"

        if len(pending) > 1:
            raise DurableAnchorError(
                "Ambiguous pending marker state"
            )

        if pending:
            self._validate_marker_entry(
                marker,
                pending[0],
            )

            if (
                marker["previous_journal_hash"]
                != head.get("journal_hash")
            ):
                raise DurableAnchorError(
                    "Pending marker head predecessor mismatch"
                )

            return "pending"

        # No journal successor exists. The marker is valid only if
        # its exact operation is already represented by the committed
        # head and its journal entry.
        self._validate_marker_entry(
            marker,
            committed,
        )

        if (
            head.get("journal_hash") != marker["entry_hash"]
            or head.get("record") != marker["record"]
            or head.get("snapshot_sha256") != marker["snapshot_sha256"]
        ):
            raise DurableAnchorError(
                "Pending marker has no matching committed head"
            )

        # The head is already the commit point. Cleanup is the only
        # permitted action in this state.
        try:
            self._cleanup_pending_marker()
        except OSError:
            # The head remains authoritative. A subsequent process
            # can retry marker cleanup without another commit.
            pass

        return "committed"


    def _read_journal(self) -> list[dict]:
        if not self.journal_path.exists():
            return []
        try:
            raw = self.journal_path.read_bytes()
        except OSError as exc:
            raise DurableAnchorError("Cannot read journal") from exc

        entries = []
        for line in raw.splitlines(keepends=True):
            if not line.endswith(b"\n"):
                raise DurableAnchorError("Incomplete journal tail")
            try:
                value = json.loads(line)
            except Exception as exc:
                raise DurableAnchorError("Malformed journal") from exc
            if not isinstance(value, dict):
                raise DurableAnchorError("Malformed journal entry")
            entries.append(value)
        return entries

    def _snapshot_payload(self, ledger: dict) -> bytes:
        return canonical({
            "schema_version": 1,
            "campaign_id": self.campaign_id,
            "manifest_sha256": self.manifest_sha256,
            "schedule_sha256": self.schedule_sha256,
            "ledger": ledger,
        })

    def prepare_ledger_snapshot(self, ledger: dict) -> str:
        if not isinstance(ledger, dict):
            raise ValueError("Ledger must be a dict")
        payload = self._snapshot_payload(ledger)
        digest = self._ledger_digest(ledger)
        path = self._snapshot_path(digest)
        if path.exists():
            if path.read_bytes() != payload:
                raise DurableAnchorError("Snapshot collision")
        else:
            self._atomic_write(path, payload)
        return digest

    def _read_snapshot(self, digest: str) -> dict:
        path = self._snapshot_path(digest)
        try:
            raw = path.read_bytes()
        except OSError as exc:
            raise DurableAnchorError("Committed snapshot missing") from exc
        try:
            value = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise DurableAnchorError("Malformed snapshot") from exc
        if (
            value.get("schema_version") != 1
            or value.get("campaign_id") != self.campaign_id
            or value.get("manifest_sha256") != self.manifest_sha256
            or value.get("schedule_sha256") != self.schedule_sha256
        ):
            raise DurableAnchorError("Snapshot identity mismatch")
        ledger = value.get("ledger")
        if not isinstance(ledger, dict):
            raise DurableAnchorError("Malformed inner ledger")
        if self._ledger_digest(ledger) != digest:
            raise DurableAnchorError("Snapshot ledger hash mismatch")
        return ledger

    def _head_record(self, head: dict) -> dict:
        record = head.get("record")
        if not isinstance(record, dict):
            raise DurableAnchorError("Malformed head record")
        if record.get("campaign_id") != self.campaign_id:
            raise DurableAnchorError("Campaign identity mismatch")
        if head.get("snapshot_sha256") != record.get("ledger_sha256"):
            raise DurableAnchorError("Head snapshot binding mismatch")
        return record

    def _validate_record(self, record: dict):
        required = (
            "campaign_id",
            "version",
            "ledger_sha256",
            "previous_anchor_sha256",
            "cumulative_reserved_units",
            "cumulative_actual_units",
            "cumulative_candidates",
        )
        if any(name not in record for name in required):
            raise DurableAnchorError("Incomplete anchor record")
        if record["campaign_id"] != self.campaign_id:
            raise DurableAnchorError("Campaign identity mismatch")
        for name in (
            "version",
            "cumulative_reserved_units",
            "cumulative_actual_units",
            "cumulative_candidates",
        ):
            value = record[name]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise DurableAnchorError(f"Invalid {name}")
        digest = record["ledger_sha256"]
        if not isinstance(digest, str) or len(digest) != 64:
            raise DurableAnchorError("Invalid ledger digest")

    def _validate_snapshot_counters(self, record: dict, ledger: dict):
        for name in (
            "cumulative_reserved_units",
            "cumulative_actual_units",
            "cumulative_candidates",
        ):
            if ledger.get(name) != record[name]:
                raise DurableAnchorError(f"Snapshot counter mismatch: {name}")
        if ledger.get("version") != record["version"]:
            raise DurableAnchorError("Snapshot version mismatch")
        if ledger.get("campaign_id") != self.campaign_id:
            raise DurableAnchorError("Snapshot campaign mismatch")
        if ledger.get("manifest_sha256") != self.manifest_sha256:
            raise DurableAnchorError("Snapshot manifest mismatch")
        if ledger.get("schedule_sha256") != self.schedule_sha256:
            raise DurableAnchorError("Snapshot schedule mismatch")
        if ledger.get("compute_limit_units") != self.compute_limit_units:
            raise DurableAnchorError("Snapshot compute limit mismatch")
        if ledger.get("candidate_limit") != self.candidate_limit:
            raise DurableAnchorError("Snapshot candidate limit mismatch")

    def _validate_usage_convention(self, ledger: dict):
        for usage in ledger.get("usages", []):
            convention = usage.get("unit_convention")
            if convention is None:
                # Legacy abstract-unit usage is not reinterpreted.
                continue
            if convention != UNIT_CONVENTION:
                raise DurableAnchorError("Usage convention mismatch")

    def _validate_chain(self, entries: list[dict], head: dict):
        if not entries:
            raise DurableAnchorError("Journal missing")

        entry_hashes = []
        for entry in entries:
            if entry.get("campaign_id") != self.campaign_id:
                raise DurableAnchorError("Journal campaign mismatch")
            if entry.get("entry_hash") != record_hash({
                key: value for key, value in entry.items()
                if key != "entry_hash"
            }):
                raise DurableAnchorError("Journal hash mismatch")
            entry_hashes.append(entry["entry_hash"])

        if len(set(entry_hashes)) != len(entry_hashes):
            raise DurableAnchorError("Duplicate journal entries")

        head_journal_hash = head.get("journal_hash")
        if head_journal_hash not in entry_hashes:
            raise DurableAnchorError("Head not bound to journal")

        index = entry_hashes.index(head_journal_hash)
        committed = entries[index]

        if committed.get("record") != head.get("record"):
            raise DurableAnchorError("Head record differs from journal")
        if committed.get("snapshot_sha256") != head.get("snapshot_sha256"):
            raise DurableAnchorError("Head snapshot differs from journal")

        # Validate the entire committed journal history, including the
        # historical anchor-record chain and cumulative accounting counters.
        previous_journal_hash = None
        previous_record = None

        for position, entry in enumerate(entries[: index + 1]):
            if entry.get("previous_journal_hash") != previous_journal_hash:
                raise DurableAnchorError("Journal chain broken")

            record = entry.get("record")
            if not isinstance(record, dict):
                raise DurableAnchorError("Malformed journal record")

            self._validate_record(record)

            snapshot_sha256 = entry.get("snapshot_sha256")
            if snapshot_sha256 != record.get("ledger_sha256"):
                raise DurableAnchorError("Journal snapshot binding mismatch")

            if position == 0:
                if record["version"] != 0:
                    raise DurableAnchorError("Invalid genesis version")
                if record["previous_anchor_sha256"] is not None:
                    raise DurableAnchorError("Invalid genesis predecessor")

                for name in (
                    "cumulative_reserved_units",
                    "cumulative_actual_units",
                    "cumulative_candidates",
                ):
                    if record[name] != 0:
                        raise DurableAnchorError("Invalid genesis counters")
            else:
                if record["version"] != previous_record["version"] + 1:
                    raise DurableAnchorError("Committed version transition")

                if record["previous_anchor_sha256"] != record_hash(
                    previous_record
                ):
                    raise DurableAnchorError("Committed anchor chain broken")

                self._check_monotonic(previous_record, record)

            previous_record = record
            previous_journal_hash = entry["entry_hash"]

        # Entries after the head are pending, not authority. Permit only
        # one exact successor and validate its structural predecessor,
        # version, record digest binding, and counter monotonicity.
        pending = entries[index + 1:]

        if pending:
            if len(pending) != 1:
                raise DurableAnchorError("Ambiguous prepared operations")

            entry = pending[0]

            if entry.get("previous_journal_hash") != head_journal_hash:
                raise DurableAnchorError("Prepared operation fork")

            record = entry.get("record")
            if not isinstance(record, dict):
                raise DurableAnchorError("Malformed prepared record")

            self._validate_record(record)

            if record["version"] != head["record"]["version"] + 1:
                raise DurableAnchorError("Prepared version mismatch")

            if record["previous_anchor_sha256"] != record_hash(
                head["record"]
            ):
                raise DurableAnchorError("Prepared anchor chain broken")

            if entry.get("snapshot_sha256") != record["ledger_sha256"]:
                raise DurableAnchorError("Prepared snapshot binding mismatch")

            self._check_monotonic(head["record"], record)

        return committed, pending

    def _publish_ledger(self, ledger: dict):
        # Increment 2 will connect this to C11's local ledger publication.
        # This adapter intentionally does not mutate campaign_accounting.py.
        return ledger

    def initialize(self, initial_ledger: dict):
        with self._lock():
            if (
                self.head_path.exists()
                or self.journal_path.exists()
                or self.pending_path.exists()
            ):
                raise DurableAnchorError("Anchor already initialized")

            if initial_ledger.get("version") != 0:
                raise ValueError("Initial ledger must be version zero")

            digest = self.prepare_ledger_snapshot(initial_ledger)

            record = {
                "campaign_id": self.campaign_id,
                "version": 0,
                "ledger_sha256": digest,
                "previous_anchor_sha256": None,
                "cumulative_reserved_units": 0,
                "cumulative_actual_units": 0,
                "cumulative_candidates": 0,
            }

            entry = self._make_entry(
                record,
                digest,
                None,
                "genesis",
            )

            self._append_journal(entry)

            head = {
                "schema_version": ANCHOR_SCHEMA,
                "campaign_id": self.campaign_id,
                "record": record,
                "snapshot_sha256": digest,
                "journal_hash": entry["entry_hash"],
            }

            self._write_head(head)
            self._publish_ledger(initial_ledger)
            return record

    def _make_entry(
        self,
        record: dict,
        snapshot_sha256: str,
        previous_journal_hash: str | None,
        operation_id: str,
    ) -> dict:
        entry = {
            "schema_version": ANCHOR_SCHEMA,
            "campaign_id": self.campaign_id,
            "operation_id": operation_id,
            "previous_journal_hash": previous_journal_hash,
            "record": record,
            "snapshot_sha256": snapshot_sha256,
        }
        entry["entry_hash"] = record_hash(entry)
        return entry

    def read(self, campaign_id: str) -> dict | None:
        if campaign_id != self.campaign_id:
            raise DurableAnchorError("Campaign identity mismatch")

        with self._lock():
            head = self._read_head()

            if head.get("campaign_id") != self.campaign_id:
                raise DurableAnchorError("Head identity mismatch")

            entries = self._read_journal()
            committed, pending = self._validate_chain(entries, head)

            self._check_pending_marker_state(
                head,
                committed,
                pending,
            )

            record = self._head_record(head)
            self._validate_record(record)

            ledger = self._read_snapshot(head["snapshot_sha256"])
            self._validate_snapshot_counters(record, ledger)
            self._validate_usage_convention(ledger)

            if pending:
                raise PendingOperationError(
                    "Prepared operation requires explicit retry completion"
                )

            return record

    def _read_unblocked_head(self):
        head = self._read_head()
        entries = self._read_journal()
        committed, pending = self._validate_chain(entries, head)

        self._check_pending_marker_state(
            head,
            committed,
            pending,
        )

        if pending:
            raise PendingOperationError(
                "Prepared operation requires explicit retry completion"
            )

        record = self._head_record(head)
        ledger = self._read_snapshot(head["snapshot_sha256"])
        self._validate_snapshot_counters(record, ledger)
        self._validate_usage_convention(ledger)

        return head, record, ledger, entries, committed


    def read_committed_allow_pending(self, campaign_id: str) -> dict | None:
        """
        Read and validate committed state even when one structurally
        valid prepared successor exists.

        Read-only with respect to commitment: never promotes or
        republishes a prepared operation.

        May perform marker cleanup when the head already proves that
        the operation committed.
        """
        if campaign_id != self.campaign_id:
            raise DurableAnchorError("Campaign identity mismatch")

        with self._lock():
            head = self._read_head()

            if head.get("campaign_id") != self.campaign_id:
                raise DurableAnchorError("Head identity mismatch")

            entries = self._read_journal()
            committed, pending = self._validate_chain(entries, head)

            self._check_pending_marker_state(
                head,
                committed,
                pending,
            )

            record = self._head_record(head)
            self._validate_record(record)

            ledger = self._read_snapshot(head["snapshot_sha256"])
            self._validate_snapshot_counters(record, ledger)
            self._validate_usage_convention(ledger)

            return record
    def prepare_operation(
        self,
        operation_id: str,
        new_record: dict,
        new_ledger: dict,
    ) -> dict:
        """
        Persist an identity-bound prepared successor.

        The durable marker is written and directory-fsynced before
        the journal entry. Neither artifact commits the operation.
        Only explicit completion can advance the head.
        """
        if not isinstance(operation_id, str) or not operation_id:
            raise ValueError("operation_id required")

        self._validate_record(new_record)

        if new_record["campaign_id"] != self.campaign_id:
            raise DurableAnchorError("Campaign identity mismatch")

        if not isinstance(new_ledger, dict):
            raise ValueError("Ledger must be a dict")

        if new_record["ledger_sha256"] != self._ledger_digest(new_ledger):
            raise DurableAnchorError("Record/ledger hash mismatch")

        with self._lock():
            head, current, current_ledger, entries, committed = (
                self._read_unblocked_head()
            )

            # An operation ID cannot be reused for a different payload.
            # Even an identical previously committed operation cannot
            # be prepared again as a new journal operation.
            for existing in entries:
                if existing.get("operation_id") == operation_id:
                    existing_hash = existing.get("operation_hash")

                    proposed_hash = self._operation_hash(
                        operation_id,
                        new_record,
                        new_record["ledger_sha256"],
                    )

                    if existing_hash != proposed_hash:
                        raise DurableAnchorError(
                            "Operation ID reused with different payload"
                        )

                    raise DurableAnchorError(
                        "Operation ID already exists"
                    )

            if new_record["version"] != current["version"] + 1:
                raise DurableAnchorError("Invalid version transition")

            if new_record["previous_anchor_sha256"] != record_hash(current):
                raise DurableAnchorError("Previous anchor hash mismatch")

            self._check_monotonic(current, new_record)

            snapshot_digest = self.prepare_ledger_snapshot(new_ledger)

            if snapshot_digest != new_record["ledger_sha256"]:
                raise DurableAnchorError("Snapshot hash mismatch")

            entry = self._make_entry(
                new_record,
                snapshot_digest,
                head["journal_hash"],
                operation_id,
            )

            entry["operation_hash"] = self._operation_hash(
                operation_id,
                new_record,
                snapshot_digest,
            )

            # Recompute after adding operation_hash. The journal hash
            # consequently authenticates the operation identity too.
            entry["entry_hash"] = record_hash({
                key: value
                for key, value in entry.items()
                if key != "entry_hash"
            })

            # Required persistence order:
            # 1. Atomic marker replacement.
            # 2. Marker file fsync and parent-directory fsync.
            # 3. Journal append and journal fsync.
            # 4. Journal parent-directory fsync.
            self._write_pending_marker(entry)
            self._append_journal(entry)

            return entry

    def complete_prepared_operation(
        self,
        operation_id: str,
        expected_version: int,
        new_record: dict,
        new_ledger: dict,
    ) -> dict:
        """
        Explicit, identity-bound completion of a prepared operation.

        The head replacement is the sole commit point.

        If the head already advanced and the matching marker remains,
        this method recognizes the existing commit and performs
        cleanup only. It never advances the head twice.
        """
        if not isinstance(operation_id, str) or not operation_id:
            raise ValueError("operation_id required")

        if (
            isinstance(expected_version, bool)
            or not isinstance(expected_version, int)
            or expected_version < 0
        ):
            raise ValueError("Invalid expected_version")

        self._validate_record(new_record)

        if new_record["campaign_id"] != self.campaign_id:
            raise DurableAnchorError("Campaign identity mismatch")

        if not isinstance(new_ledger, dict):
            raise ValueError("Ledger must be a dict")

        supplied_digest = self._ledger_digest(new_ledger)

        if new_record["ledger_sha256"] != supplied_digest:
            raise DurableAnchorError("Record/ledger hash mismatch")

        supplied_operation_hash = self._operation_hash(
            operation_id,
            new_record,
            supplied_digest,
        )

        with self._lock():
            head = self._read_head()
            entries = self._read_journal()
            committed, pending = self._validate_chain(entries, head)

            marker = self._read_pending_marker()

            if marker is None:
                if pending:
                    raise DurableAnchorError(
                        "Prepared journal entry has no pending marker"
                    )

                raise DurableAnchorError(
                    "No matching prepared operation"
                )

            # Case 1: the head has already advanced.
            # Validate the committed entry against the marker before
            # allowing cleanup. Never perform another head replacement.
            if not pending:
                self._validate_marker_entry(marker, committed)

                current = self._head_record(head)
                self._validate_record(current)

                if (
                    head.get("journal_hash") != marker["entry_hash"]
                    or current != new_record
                    or marker["operation_id"] != operation_id
                    or marker["operation_hash"] != supplied_operation_hash
                    or current["version"] != expected_version + 1
                ):
                    raise DurableAnchorError(
                        "Committed operation retry identity mismatch"
                    )

                ledger = self._read_snapshot(head["snapshot_sha256"])
                self._validate_snapshot_counters(current, ledger)
                self._validate_usage_convention(ledger)

                if canonical(ledger) != canonical(new_ledger):
                    raise DurableAnchorError(
                        "Committed retry ledger mismatch"
                    )

                # This is cleanup-only recovery. The head already
                # proves commitment. Do not publish or count again.
                try:
                    self._cleanup_pending_marker()
                except OSError:
                    pass

                return current

            if len(pending) != 1:
                raise DurableAnchorError(
                    "No unique prepared operation"
                )

            entry = pending[0]

            self._validate_marker_entry(marker, entry)

            current = self._head_record(head)
            self._validate_record(current)

            if current["version"] != expected_version:
                raise DurableAnchorError("CAS version conflict")

            if entry["operation_id"] != operation_id:
                raise DurableAnchorError("Retry operation ID mismatch")

            if entry["operation_hash"] != supplied_operation_hash:
                raise DurableAnchorError("Retry operation payload mismatch")

            if entry["record"] != new_record:
                raise DurableAnchorError("Retry record mismatch")

            if entry["snapshot_sha256"] != supplied_digest:
                raise DurableAnchorError("Retry ledger mismatch")

            if entry["previous_journal_hash"] != head["journal_hash"]:
                raise DurableAnchorError("Prepared predecessor mismatch")

            if new_record["previous_anchor_sha256"] != record_hash(current):
                raise DurableAnchorError("Retry predecessor hash mismatch")

            ledger = self._read_snapshot(entry["snapshot_sha256"])

            if canonical(ledger) != canonical(new_ledger):
                raise DurableAnchorError("Retry snapshot payload mismatch")

            self._validate_snapshot_counters(new_record, ledger)
            self._validate_usage_convention(ledger)

            new_head = {
                "schema_version": ANCHOR_SCHEMA,
                "campaign_id": self.campaign_id,
                "record": new_record,
                "snapshot_sha256": entry["snapshot_sha256"],
                "journal_hash": entry["entry_hash"],
            }

            # THE SOLE COMMIT POINT.
            self._write_head(new_head)

            # Publication follows the committed head. It cannot
            # authorize or reverse the commit.
            self._publish_ledger(ledger)

            # Cleanup failure does not undo or invalidate the commit.
            # The next process recognizes the advanced head and retries
            # cleanup only.
            try:
                self._cleanup_pending_marker()
            except OSError:
                pass

            return new_record

    def reconcile_committed_head(self):
        """
        Republish the exact committed snapshot.

        Does not promote prepared records.

        If a pending marker belongs to the already-advanced head,
        marker cleanup is permitted without another commitment.
        """
        with self._lock():
            head = self._read_head()
            entries = self._read_journal()
            committed, pending = self._validate_chain(entries, head)

            self._check_pending_marker_state(
                head,
                committed,
                pending,
            )

            if pending:
                raise PendingOperationError(
                    "Prepared operation requires explicit retry completion"
                )

            record = self._head_record(head)
            ledger = self._read_snapshot(head["snapshot_sha256"])

            self._validate_snapshot_counters(record, ledger)
            self._validate_usage_convention(ledger)

            self._publish_ledger(ledger)
            return ledger

    def compare_and_swap(
        self,
        campaign_id: str,
        expected_version: int | None,
        new_record: dict,
    ) -> dict:
        """
        CAS interface compatible in shape with C11's AnchorRecord CAS.

        Direct CAS cannot commit without a matching prepared snapshot and
        operation ID; use prepare_operation + complete_prepared_operation.
        """
        if campaign_id != self.campaign_id:
            raise DurableAnchorError("Campaign identity mismatch")
        if expected_version is None:
            raise DurableAnchorError("Initialized anchor required")
        with self._lock():
            head, current, ledger, entries, committed = (
                self._read_unblocked_head()
            )
            if current["version"] != expected_version:
                raise DurableAnchorError("CAS version conflict")
            if new_record["version"] != expected_version + 1:
                raise DurableAnchorError("Invalid version transition")
            if new_record["previous_anchor_sha256"] != record_hash(current):
                raise DurableAnchorError("Predecessor hash mismatch")
            self._check_monotonic(current, new_record)
            raise DurableAnchorError(
                "Direct CAS disabled; explicit prepared-operation retry required"
            )

    def _check_monotonic(self, current: dict, proposed: dict):
        for name in (
            "cumulative_reserved_units",
            "cumulative_actual_units",
            "cumulative_candidates",
        ):
            if proposed[name] < current[name]:
                raise DurableAnchorError("Cumulative totals regressed")

    def _ledger_digest(self, ledger: dict) -> str:
        # Byte-compatible with C11's canonical(asdict(ledger)) hash
        # when the supplied dict is the exact asdict() payload.
        return sha256_bytes(canonical(ledger))
