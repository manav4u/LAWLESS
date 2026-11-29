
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
            if self.head_path.exists() or self.journal_path.exists():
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
                record, digest, None, "genesis"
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
        Read and validate committed state even when one structurally valid
        prepared successor exists.

        Read-only: this method never promotes, republishes, or resolves
        a pending operation.
        """
        if campaign_id != self.campaign_id:
            raise DurableAnchorError("Campaign identity mismatch")

        with self._lock():
            head = self._read_head()
            if head.get("campaign_id") != self.campaign_id:
                raise DurableAnchorError("Head identity mismatch")

            entries = self._read_journal()
            committed, pending = self._validate_chain(entries, head)

            record = self._head_record(head)
            self._validate_record(record)

            ledger = self._read_snapshot(head["snapshot_sha256"])
            self._validate_snapshot_counters(record, ledger)
            self._validate_usage_convention(ledger)

            # _validate_chain has already structurally validated the
            # pending journal tail, if present. It is deliberately not
            # promoted or interpreted as committed state here.
            return record
    def prepare_operation(
        self,
        operation_id: str,
        new_record: dict,
        new_ledger: dict,
    ) -> dict:
        """
        Persist a prepared successor without advancing the head.

        Preparation is not a commit. A caller must explicitly retry
        completion using the same operation ID and exact successor.
        """
        if not isinstance(operation_id, str) or not operation_id:
            raise ValueError("operation_id required")
        self._validate_record(new_record)
        if new_record["campaign_id"] != self.campaign_id:
            raise DurableAnchorError("Campaign identity mismatch")
        if new_record["ledger_sha256"] != self._ledger_digest(new_ledger):
            raise DurableAnchorError("Record/ledger hash mismatch")

        with self._lock():
            head, current, current_ledger, entries, committed = (
                self._read_unblocked_head()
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
        Explicit retry-completion path.

        Only the exact pending operation can be promoted. Ordinary recovery
        and read never promote a prepared record.
        """
        if not operation_id:
            raise ValueError("operation_id required")
        self._validate_record(new_record)
        if new_record["campaign_id"] != self.campaign_id:
            raise DurableAnchorError("Campaign identity mismatch")
        if new_record["ledger_sha256"] != self._ledger_digest(new_ledger):
            raise DurableAnchorError("Record/ledger hash mismatch")

        with self._lock():
            head = self._read_head()
            entries = self._read_journal()
            committed, pending = self._validate_chain(entries, head)
            current = self._head_record(head)
            if current["version"] != expected_version:
                raise DurableAnchorError("CAS version conflict")
            if len(pending) != 1:
                raise DurableAnchorError("No unique prepared operation")

            entry = pending[0]
            if entry["operation_id"] != operation_id:
                raise DurableAnchorError("Retry operation ID mismatch")
            if entry["record"] != new_record:
                raise DurableAnchorError("Retry record mismatch")
            if entry["snapshot_sha256"] != new_record["ledger_sha256"]:
                raise DurableAnchorError("Retry snapshot mismatch")
            if entry["snapshot_sha256"] != self._ledger_digest(new_ledger):
                raise DurableAnchorError("Retry ledger mismatch")
            if entry["previous_journal_hash"] != head["journal_hash"]:
                raise DurableAnchorError("Prepared predecessor mismatch")
            if new_record["previous_anchor_sha256"] != record_hash(current):
                raise DurableAnchorError("Retry predecessor hash mismatch")

            ledger = self._read_snapshot(entry["snapshot_sha256"])
            self._validate_snapshot_counters(new_record, ledger)
            self._validate_usage_convention(ledger)

            # The head replacement is the commit point.
            new_head = {
                "schema_version": ANCHOR_SCHEMA,
                "campaign_id": self.campaign_id,
                "record": new_record,
                "snapshot_sha256": entry["snapshot_sha256"],
                "journal_hash": entry["entry_hash"],
            }
            self._write_head(new_head)
            self._publish_ledger(ledger)
            return new_record

    def reconcile_committed_head(self):
        """
        Republish the exact committed snapshot after a head commit.

        Does not promote prepared records and does not fabricate usage.
        """
        with self._lock():
            head = self._read_head()
            entries = self._read_journal()
            committed, pending = self._validate_chain(entries, head)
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
