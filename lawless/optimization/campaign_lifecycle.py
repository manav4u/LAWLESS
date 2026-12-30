
from __future__ import annotations

import base64
import fcntl
import hashlib
import json
import math
import os
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from lawless.optimization.campaign_accounting import (
    CampaignAccounting,
    CampaignAnchorError,
    CampaignIntegrityError,
    ComputeReservation,
    ComputeUsage,
)
from lawless.optimization.durable_campaign_anchor import (
    DurableAnchorError,
    DurableCampaignAnchor,
    elapsed_to_units,
)
from lawless.optimization.pilot_authorization import (
    inspect_authorization,
    planned_identity,
    schedule_identity,
)


TERMINAL_STATUSES = frozenset({
    "completed",
    "interrupted",
    "timed_out",
    "failed",
})

MEASUREMENT_SOURCE = "time.monotonic_ns"
IDENTITY_SCHEMA = 1


class CampaignLifecycleError(RuntimeError):
    """Campaign lifecycle operation failed closed."""


class CampaignAuthorizationError(CampaignLifecycleError):
    def __init__(self, report: dict):
        self.report = report
        failures = report.get("failures", [])
        super().__init__(
            "Campaign authorization denied: "
            + "; ".join(
                str(item.get("detail", item))
                for item in failures
            )
        )


class CampaignRunLocked(CampaignLifecycleError):
    """Another process already owns this campaign run."""


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _positive_int(value: Any, label: str) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value <= 0
    ):
        raise ValueError(f"{label} must be a positive integer")
    return value


def _safe_resolved_path(value: str | Path, label: str) -> Path:
    if not isinstance(value, (str, Path)) or not str(value):
        raise ValueError(f"{label} is required")
    return Path(value).expanduser().resolve()


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


FINALIZATION_SCHEMA = 1
FINALIZATION_OPERATION_PREFIX = "campaign-finalization-v1."


def _normalize_evidence_manifest(
    run_root: Path,
    evidence_manifest: Any,
) -> tuple[dict, str, str]:
    """
    Normalize and verify a production evidence manifest.

    Manifest paths are relative to run_root. Every file must exist,
    resolve inside run_root, and match its declared SHA-256.

    Returns:
        normalized_manifest, manifest_sha256, evidence_receipt
    """
    if not isinstance(evidence_manifest, dict):
        raise CampaignLifecycleError(
            "Evidence manifest must be a dictionary"
        )

    if set(evidence_manifest) != {"files"}:
        raise CampaignLifecycleError(
            "Evidence manifest must contain exactly the files field"
        )

    files = evidence_manifest["files"]
    if not isinstance(files, list) or not files:
        raise CampaignLifecycleError(
            "Completed finalization requires nonempty evidence"
        )

    normalized_files = []
    seen_paths = set()

    try:
        root = run_root.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise CampaignLifecycleError(
            "Evidence run_root is missing or cannot be resolved"
        ) from exc
    if not root.is_dir():
        raise CampaignLifecycleError(
            "Evidence run_root is not a directory"
        )

    for item in files:
        if not isinstance(item, dict) or set(item) != {"path", "sha256"}:
            raise CampaignLifecycleError(
                "Malformed evidence manifest entry"
            )

        relative = item["path"]
        digest = item["sha256"]

        if (
            not isinstance(relative, str)
            or not relative
            or "\x00" in relative
        ):
            raise CampaignLifecycleError(
                "Invalid evidence path"
            )

        relative_path = Path(relative)

        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise CampaignLifecycleError(
                "Evidence path escapes run_root"
            )

        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(
                character not in "0123456789abcdef"
                for character in digest
            )
        ):
            raise CampaignLifecycleError(
                "Invalid evidence SHA-256"
            )

        canonical_path = relative_path.as_posix()

        if canonical_path in seen_paths:
            raise CampaignLifecycleError(
                "Duplicate evidence path"
            )

        seen_paths.add(canonical_path)

        candidate = root / relative_path

        try:
            resolved = candidate.resolve(strict=True)
        except OSError as exc:
            raise CampaignLifecycleError(
                f"Evidence file is missing: {canonical_path}"
            ) from exc

        if not _is_within(resolved, root) or resolved == root:
            raise CampaignLifecycleError(
                "Evidence file resolves outside run_root"
            )

        if not resolved.is_file():
            raise CampaignLifecycleError(
                "Evidence path is not a regular file"
            )

        calculated = hashlib.sha256()

        try:
            with resolved.open("rb") as stream:
                while True:
                    chunk = stream.read(1024 * 1024)
                    if not chunk:
                        break
                    calculated.update(chunk)
        except OSError as exc:
            raise CampaignLifecycleError(
                f"Cannot read evidence file: {canonical_path}"
            ) from exc

        if calculated.hexdigest() != digest:
            raise CampaignLifecycleError(
                f"Evidence digest mismatch: {canonical_path}"
            )

        normalized_files.append({
            "path": canonical_path,
            "sha256": digest,
        })

    normalized_files.sort(key=lambda item: item["path"])

    normalized = {"files": normalized_files}

    manifest_digest = _sha256(_canonical(normalized))

    receipt = _sha256(_canonical({
        "receipt_schema": FINALIZATION_SCHEMA,
        "manifest_sha256": manifest_digest,
        "files": normalized_files,
    }))

    return normalized, manifest_digest, receipt


def _make_finalization_operation_id(descriptor: dict) -> str:
    encoded = base64.urlsafe_b64encode(
        _canonical(descriptor)
    ).decode("ascii").rstrip("=")

    return FINALIZATION_OPERATION_PREFIX + encoded


def _decode_finalization_operation_id(operation_id: Any) -> dict | None:
    if (
        not isinstance(operation_id, str)
        or not operation_id.startswith(FINALIZATION_OPERATION_PREFIX)
    ):
        return None

    encoded = operation_id[len(FINALIZATION_OPERATION_PREFIX):]

    if not encoded:
        raise CampaignLifecycleError(
            "Empty finalization operation descriptor"
        )

    try:
        padded = encoded + "=" * (-len(encoded) % 4)
        raw = base64.urlsafe_b64decode(padded.encode("ascii"))
        descriptor = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise CampaignLifecycleError(
            "Malformed finalization operation descriptor"
        ) from exc

    if not isinstance(descriptor, dict):
        raise CampaignLifecycleError(
            "Invalid finalization operation descriptor"
        )

    if _make_finalization_operation_id(descriptor) != operation_id:
        raise CampaignLifecycleError(
            "Noncanonical finalization operation descriptor"
        )

    required = {
        "schema",
        "campaign_id",
        "run_id",
        "reservation_id",
        "terminal_status",
        "actual_units",
        "measurement_source",
        "evidence_manifest",
        "manifest_sha256",
        "evidence_receipt",
    }

    if set(descriptor) != required:
        raise CampaignLifecycleError(
            "Invalid finalization descriptor structure"
        )

    if descriptor["schema"] != FINALIZATION_SCHEMA:
        raise CampaignLifecycleError(
            "Unsupported finalization descriptor schema"
        )

    if descriptor["terminal_status"] not in TERMINAL_STATUSES:
        raise CampaignLifecycleError(
            "Invalid finalization terminal status"
        )

    if (
        isinstance(descriptor["actual_units"], bool)
        or not isinstance(descriptor["actual_units"], int)
        or descriptor["actual_units"] < 0
    ):
        raise CampaignLifecycleError(
            "Invalid finalization usage"
        )

    if (
        not isinstance(descriptor["measurement_source"], str)
        or not descriptor["measurement_source"]
    ):
        raise CampaignLifecycleError(
            "Invalid finalization measurement source"
        )

    for field in ("campaign_id", "run_id", "reservation_id"):
        if not isinstance(descriptor[field], str) or not descriptor[field]:
            raise CampaignLifecycleError(
                f"Invalid finalization {field}"
            )

    for field in ("manifest_sha256", "evidence_receipt"):
        value = descriptor[field]
        if value is not None and (
            not isinstance(value, str)
            or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)
        ):
            raise CampaignLifecycleError(
                f"Invalid finalization {field}"
            )

    if descriptor["terminal_status"] == "completed":
        if (
            not isinstance(descriptor["evidence_manifest"], dict)
            or descriptor["manifest_sha256"] is None
            or descriptor["evidence_receipt"] is None
        ):
            raise CampaignLifecycleError(
                "Completed finalization lacks evidence receipt"
            )
    elif any(
        descriptor[field] is not None
        for field in (
            "evidence_manifest",
            "manifest_sha256",
            "evidence_receipt",
        )
    ):
        raise CampaignLifecycleError(
            "Non-completed finalization cannot contain production evidence"
        )

    return descriptor


class _ProcessLock:
    """POSIX advisory lock held for the lifetime of the run session."""

    def __init__(self, path: Path, *, nonblocking: bool):
        self.path = path
        self.nonblocking = nonblocking
        self.fd = None

    def acquire(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fd = os.open(
            self.path,
            os.O_CREAT | os.O_RDWR,
            0o600,
        )
        flags = fcntl.LOCK_EX
        if self.nonblocking:
            flags |= fcntl.LOCK_NB

        try:
            fcntl.flock(self.fd, flags)
        except BlockingIOError as exc:
            os.close(self.fd)
            self.fd = None
            raise CampaignRunLocked(
                f"Campaign run is already locked: {self.path}"
            ) from exc
        except BaseException:
            os.close(self.fd)
            self.fd = None
            raise

        return self

    def release(self):
        if self.fd is None:
            return
        fd, self.fd = self.fd, None
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def __enter__(self):
        return self.acquire()

    def __exit__(self, exc_type, exc_value, traceback):
        self.release()


def _charge_usage(actual_units, allowance_units, measurement_source):
    charged_units = min(actual_units, allowance_units)
    if actual_units == charged_units:
        return charged_units, measurement_source
    return (
        charged_units,
        measurement_source + ":overrun:measured_units=" + str(actual_units),
    )


SESSION_RECORD_DIR = "session-starts"


def _session_record_path(campaign_dir, reservation_id: str):
    return (
        Path(campaign_dir)
        / SESSION_RECORD_DIR
        / f"{reservation_id}.json"
    )


def _read_session_record(campaign_dir, reservation_id: str):
    """Return the open-session record for this reservation, if any."""
    path = _session_record_path(campaign_dir, reservation_id)

    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise CampaignIntegrityError(
            "Campaign session record is unreadable"
        ) from exc

    if (
        not isinstance(record, dict)
        or set(record)
        != {"reservation_id", "run_id", "carried_units", "started_epoch"}
        or record["reservation_id"] != reservation_id
        or not isinstance(record["run_id"], str)
        or not record["run_id"]
        or isinstance(record["carried_units"], bool)
        or not isinstance(record["carried_units"], int)
        or record["carried_units"] < 0
        or isinstance(record["started_epoch"], bool)
        or not isinstance(record["started_epoch"], (int, float))
        or not math.isfinite(float(record["started_epoch"]))
    ):
        raise CampaignIntegrityError(
            "Campaign session record is malformed"
        )

    return record


def _write_session_record(
    campaign_dir,
    reservation_id: str,
    run_id: str,
    carried_units: int,
    started_epoch: float,
) -> None:
    path = _session_record_path(campaign_dir, reservation_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "reservation_id": reservation_id,
        "run_id": run_id,
        "carried_units": carried_units,
        "started_epoch": started_epoch,
    }
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(payload, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _clear_session_record(campaign_dir, reservation_id: str) -> None:
    try:
        _session_record_path(campaign_dir, reservation_id).unlink()
    except FileNotFoundError:
        pass


def _carried_units(
    campaign_dir,
    reservation_id: str,
    run_id: str,
    now_epoch: float,
) -> int:
    """Compute the units an abandoned session consumed and never recorded.

    The monotonic clock a live session measures with does not survive the
    process, so the wall-clock start of each session is written next to the
    campaign ledger when the session opens. A session that dies without
    finish() leaves that record behind; the next session carries its elapsed
    time forward and charges it with its own usage.
    """
    record = _read_session_record(campaign_dir, reservation_id)

    if record is None:
        return 0

    if record["run_id"] != run_id:
        raise CampaignIntegrityError(
            "Campaign session record belongs to another run"
        )

    carried = record["carried_units"]
    elapsed = float(now_epoch) - float(record["started_epoch"])

    if elapsed > 0:
        carried += elapsed_to_units(elapsed)

    return carried


def derive_campaign_identity(
    *,
    manifest_sha256: str,
    schedule_sha256: str,
    compute_limit_units: int,
    candidate_limit: int,
) -> dict:
    """Derive a stable campaign identity from immutable campaign inputs."""
    for label, value in (
        ("manifest", manifest_sha256),
        ("schedule", schedule_sha256),
    ):
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)
        ):
            raise ValueError(f"Invalid {label} SHA-256")

    compute_limit_units = _positive_int(
        compute_limit_units, "compute_limit_units"
    )
    candidate_limit = _positive_int(candidate_limit, "candidate_limit")

    payload = {
        "identity_schema": IDENTITY_SCHEMA,
        "manifest_sha256": manifest_sha256,
        "schedule_sha256": schedule_sha256,
        "compute_limit_units": compute_limit_units,
        "candidate_limit": candidate_limit,
    }
    digest = _sha256(_canonical(payload))
    return {
        **payload,
        "campaign_id": "campaign-" + digest,
        "identity_sha256": digest,
    }


def derive_run_identity(
    campaign_id: str,
    run_root: str | Path,
) -> dict:
    if not isinstance(campaign_id, str) or not campaign_id:
        raise ValueError("campaign_id is required")

    resolved_run_root = _safe_resolved_path(run_root, "run_root")
    payload = {
        "identity_schema": IDENTITY_SCHEMA,
        "campaign_id": campaign_id,
        "run_root": str(resolved_run_root),
    }
    digest = _sha256(_canonical(payload))
    return {
        **payload,
        "run_id": "run-" + digest,
        "reservation_id": "reservation-" + digest,
    }


def authorization_preflight(
    *,
    repo_root: str | Path,
    authorization_path: str | Path,
    schedule: dict,
    candidate_budget: int,
    now=None,
) -> dict:
    """Check authorization without creating campaign or run state."""
    if not isinstance(schedule, dict):
        raise ValueError("schedule must be a dictionary")
    candidate_budget = _positive_int(
        candidate_budget, "candidate_budget"
    )

    report = inspect_authorization(
        repo_root=Path(repo_root).resolve(),
        authorization_path=Path(authorization_path).resolve(),
        schedule=schedule,
        candidate_budget=candidate_budget,
        now=now,
    )
    if not isinstance(report, dict) or report.get("authorized") is not True:
        if not isinstance(report, dict):
            report = {
                "authorized": False,
                "failures": [{
                    "code": "invalid_preflight_result",
                    "detail": "Authorization checker returned invalid data",
                }],
            }
        raise CampaignAuthorizationError(report)
    return report


def _genesis_ledger(
    *,
    campaign_id: str,
    manifest_sha256: str,
    schedule_sha256: str,
    compute_limit_units: int,
    candidate_limit: int,
) -> dict:
    return {
        "campaign_id": campaign_id,
        "manifest_sha256": manifest_sha256,
        "schedule_sha256": schedule_sha256,
        "compute_limit_units": compute_limit_units,
        "candidate_limit": candidate_limit,
        "version": 0,
        "cumulative_reserved_units": 0,
        "cumulative_actual_units": 0,
        "cumulative_candidates": 0,
        "reservations": [],
        "usages": [],
        "previous_hash": None,
    }


def _initialize_or_reopen(
    *,
    ledger_path: Path,
    anchor: DurableCampaignAnchor,
    campaign_id: str,
    manifest_sha256: str,
    schedule_sha256: str,
    compute_limit_units: int,
    candidate_limit: int,
) -> CampaignAccounting:
    """
    Initialize only a genuinely empty anchor.

    Any partial anchor or orphaned local ledger is treated as corruption,
    not as permission to create a replacement genesis.
    """
    head_exists = anchor.head_path.exists()
    journal_exists = anchor.journal_path.exists()
    pending_exists = anchor.pending_path.exists()
    local_exists = ledger_path.exists()

    anchor_has_state = (
        head_exists or journal_exists or pending_exists
    )

    if not anchor_has_state:
        if local_exists:
            raise CampaignIntegrityError(
                "Local ledger exists without its durable anchor"
            )

        genesis = _genesis_ledger(
            campaign_id=campaign_id,
            manifest_sha256=manifest_sha256,
            schedule_sha256=schedule_sha256,
            compute_limit_units=compute_limit_units,
            candidate_limit=candidate_limit,
        )
        try:
            anchor.initialize(genesis)
        except DurableAnchorError as exc:
            raise CampaignAnchorError(
                "Durable campaign genesis initialization failed"
            ) from exc

    # If any anchor state exists, let the anchor's complete validation and
    # reconciliation protocol decide whether it is recoverable.
    return CampaignAccounting(
        ledger_path=ledger_path,
        anchor=anchor,
        campaign_id=campaign_id,
        manifest_sha256=manifest_sha256,
        schedule_sha256=schedule_sha256,
        compute_limit_units=compute_limit_units,
        candidate_limit=candidate_limit,
        create=False,
    )


class CampaignRunSession:
    """
    Reserved campaign run.

    The caller must hold this session open throughout execution and call
    finish() with the runner's terminal status. close() releases the lock;
    it does not refund or erase an outstanding reservation.
    """

    def __init__(
        self,
        *,
        accounting: CampaignAccounting | None,
        reservation: ComputeReservation,
        run_identity: dict,
        run_lock: _ProcessLock,
        started_monotonic_ns: int,
        carried_units: int = 0,
        campaign_dir: Path | None = None,
        pending_recovery: dict | None = None,
        accounting_factory: dict | None = None,
    ):
        self.accounting = accounting
        self.reservation = reservation
        self.run_identity = run_identity
        self._run_lock = run_lock
        self._started_monotonic_ns = started_monotonic_ns
        self._carried_units = carried_units
        self._campaign_dir = campaign_dir
        self._closed = False
        self._prepared_finalization = None
        self._finalization_usage = None
        self._finalization_descriptor = None

        # A pending recovery session deliberately has no CampaignAccounting
        # instance yet. Its constructor would call reconcile_committed_head(),
        # which correctly refuses to promote an uncommitted prepared operation.
        self._pending_recovery = pending_recovery
        self._accounting_factory = accounting_factory

    @property
    def already_terminal(self) -> bool:
        return self.existing_usage is not None


    @property
    def existing_usage(self) -> ComputeUsage | None:
        if self.accounting is None:
            return None

        return next(
            (
                item
                for item in self.accounting.ledger.usages
                if item.reservation_id == self.reservation.reservation_id
            ),
            None,
        )


    def elapsed_units(self) -> int:
        elapsed_ns = time.monotonic_ns() - self._started_monotonic_ns
        if elapsed_ns < 0:
            raise CampaignLifecycleError(
                "Monotonic clock moved backwards"
            )
        # Positive elapsed time is charged at microsecond granularity.
        # A zero-duration execution is represented as zero.
        return elapsed_to_units(elapsed_ns / 1_000_000_000) if elapsed_ns else 0

    def finish(
        self,
        terminal_status: str,
        *,
        actual_units: int | None = None,
    ) -> ComputeUsage:
        if self._closed:
            raise CampaignLifecycleError("Run session is closed")
        if terminal_status not in TERMINAL_STATUSES:
            raise ValueError("Invalid terminal status")

        existing = self.existing_usage
        if existing is not None:
            if existing.terminal_status != terminal_status:
                raise CampaignIntegrityError(
                    "Existing terminal usage has a different status"
                )
            return existing

        measured_here = actual_units is None

        if actual_units is None:
            actual_units = self.elapsed_units()
            measurement_source = MEASUREMENT_SOURCE
        else:
            if (
                isinstance(actual_units, bool)
                or not isinstance(actual_units, int)
                or actual_units < 0
            ):
                raise ValueError("actual_units must be a nonnegative integer")
            measurement_source = "explicit-unit-input"

        if self._carried_units:
            if measured_here:
                actual_units += self._carried_units
                measurement_source += (
                    ":carried_units=" + str(self._carried_units)
                )
            else:
                measurement_source += (
                    ":carried_units_uncharged="
                    + str(self._carried_units)
                )

        actual_units, measurement_source = _charge_usage(
            actual_units,
            self.reservation.allowance_units,
            measurement_source,
        )
        usage = self.accounting.record_usage(
            reservation_id=self.reservation.reservation_id,
            actual_units=actual_units,
            terminal_status=terminal_status,
            measurement_source=measurement_source,
        )

        if self._campaign_dir is not None:
            _clear_session_record(
                self._campaign_dir,
                self.reservation.reservation_id,
            )

        return usage

    def _validate_finalization_identity(self, descriptor: dict) -> None:
        if (
            descriptor["campaign_id"]
            != self.run_identity["campaign_id"]
            or descriptor["run_id"] != self.run_identity["run_id"]
            or descriptor["reservation_id"]
            != self.reservation.reservation_id
        ):
            raise CampaignIntegrityError(
                "Finalization identity does not match this run"
            )

    def _verify_descriptor_evidence(self, descriptor: dict) -> None:
        if descriptor["terminal_status"] != "completed":
            if any(
                descriptor[field] is not None
                for field in (
                    "evidence_manifest",
                    "manifest_sha256",
                    "evidence_receipt",
                )
            ):
                raise CampaignIntegrityError(
                    "Unexpected evidence on non-completed finalization"
                )
            return

        normalized, digest, receipt = _normalize_evidence_manifest(
            Path(self.run_identity["run_root"]),
            descriptor["evidence_manifest"],
        )

        if (
            normalized != descriptor["evidence_manifest"]
            or digest != descriptor["manifest_sha256"]
            or receipt != descriptor["evidence_receipt"]
        ):
            raise CampaignIntegrityError(
                "Finalization evidence receipt verification failed"
            )

    def _validate_prepared_ledger(
        self,
        descriptor: dict,
        ledger_payload: dict,
    ):
        from lawless.optimization.campaign_accounting import (
            _ledger_from_dict,
        )

        try:
            ledger = _ledger_from_dict(ledger_payload)
        except Exception as exc:
            raise CampaignIntegrityError(
                "Prepared finalization ledger is malformed"
            ) from exc

        self.accounting._validate_proposed(ledger)

        if ledger.version != self.accounting.ledger.version + 1:
            raise CampaignIntegrityError(
                "Prepared finalization version mismatch"
            )

        usages = {
            item.reservation_id: item
            for item in ledger.usages
        }

        usage = usages.get(self.reservation.reservation_id)

        if usage is None:
            raise CampaignIntegrityError(
                "Prepared finalization has no terminal usage"
            )

        if (
            usage.terminal_status != descriptor["terminal_status"]
            or usage.actual_units != descriptor["actual_units"]
            or usage.measurement_source
            != descriptor["measurement_source"]
        ):
            raise CampaignIntegrityError(
                "Prepared finalization usage differs from intent"
            )

        if usage.actual_units > self.reservation.allowance_units:
            raise CampaignIntegrityError(
                "Prepared usage exceeds reservation"
            )

        return ledger

    def _read_pending_finalization(self):
        if self.accounting is None:
            pending = self._pending_recovery

            if pending is None:
                return None

            descriptor = pending["descriptor"]
            self._validate_finalization_identity(descriptor)
            self._verify_descriptor_evidence(descriptor)
            return pending

        reader = getattr(
            self.accounting.anchor,
            "_read_pending_marker",
            None,
        )

        if not callable(reader):
            return None

        try:
            marker = reader()
        except Exception as exc:
            raise CampaignIntegrityError(
                "Cannot inspect pending finalization"
            ) from exc

        if marker is None:
            return None

        if not isinstance(marker, dict):
            raise CampaignIntegrityError(
                "Pending operation marker is malformed"
            )

        descriptor = _decode_finalization_operation_id(
            marker.get("operation_id")
        )

        if descriptor is None:
            # Never consume or complete another subsystem's pending
            # operation as a campaign finalization.
            return None

        self._validate_finalization_identity(descriptor)
        self._verify_descriptor_evidence(descriptor)

        snapshot_reader = getattr(
            self.accounting.anchor,
            "_read_snapshot",
            None,
        )

        if not callable(snapshot_reader):
            raise CampaignIntegrityError(
                "Anchor cannot read prepared finalization snapshot"
            )

        try:
            ledger_payload = snapshot_reader(
                marker["snapshot_sha256"]
            )
        except Exception as exc:
            raise CampaignIntegrityError(
                "Cannot read prepared finalization snapshot"
            ) from exc

        if not isinstance(ledger_payload, dict):
            raise CampaignIntegrityError(
                "Prepared finalization snapshot is invalid"
            )

        ledger = self._validate_prepared_ledger(
            descriptor,
            ledger_payload,
        )

        record = marker.get("record")
        if not isinstance(record, dict):
            raise CampaignIntegrityError(
                "Prepared finalization record is invalid"
            )

        if (
            record.get("campaign_id") != descriptor["campaign_id"]
            or record.get("version") != ledger.version
            or record.get("ledger_sha256")
            != marker["snapshot_sha256"]
        ):
            raise CampaignIntegrityError(
                "Prepared finalization record binding mismatch"
            )

        return {
            "operation_id": marker["operation_id"],
            "record": record,
            "ledger_payload": ledger_payload,
            "ledger": ledger,
            "descriptor": descriptor,
        }

    def _find_committed_finalization(self):
        """
        Recover an already committed finalization from the journal.

        The journal survives pending-marker cleanup, so the operation
        descriptor remains available without a second state file.
        """
        reader = getattr(
            self.accounting.anchor,
            "_read_journal",
            None,
        )

        if not callable(reader):
            return None

        try:
            entries = reader()
        except Exception as exc:
            raise CampaignIntegrityError(
                "Cannot inspect finalization journal"
            ) from exc

        committed_reader = getattr(
            self.accounting.anchor,
            "read_committed_allow_pending",
            None,
        )

        if not callable(committed_reader):
            raise CampaignIntegrityError(
                "Anchor cannot verify committed finalization"
            )

        committed_head = committed_reader(
            self.run_identity["campaign_id"]
        )

        if not isinstance(committed_head, dict):
            raise CampaignIntegrityError(
                "Cannot inspect committed finalization head"
            )

        committed_version = committed_head.get("version")

        if (
            isinstance(committed_version, bool)
            or not isinstance(committed_version, int)
            or committed_version < 0
        ):
            raise CampaignIntegrityError(
                "Invalid committed finalization head version"
            )

        matches = []

        for entry in entries:
            if not isinstance(entry, dict):
                raise CampaignIntegrityError(
                    "Malformed campaign journal entry"
                )

            descriptor = _decode_finalization_operation_id(
                entry.get("operation_id")
            )

            if descriptor is None:
                continue

            if descriptor["reservation_id"] != (
                self.reservation.reservation_id
            ):
                continue

            entry_record = entry.get("record")

            if not isinstance(entry_record, dict):
                raise CampaignIntegrityError(
                    "Finalization journal record is malformed"
                )

            entry_version = entry_record.get("version")

            if (
                isinstance(entry_version, bool)
                or not isinstance(entry_version, int)
            ):
                raise CampaignIntegrityError(
                    "Invalid finalization journal version"
                )

            # A prepared successor is not a committed operation.
            if entry_version > committed_version:
                continue

            self._validate_finalization_identity(descriptor)
            self._verify_descriptor_evidence(descriptor)
            matches.append((entry, descriptor))

        if not matches:
            return None

        if len(matches) != 1:
            raise CampaignIntegrityError(
                "Conflicting finalization operations for this run"
            )

        entry, descriptor = matches[0]

        usage = self.existing_usage
        if usage is None:
            raise CampaignIntegrityError(
                "Committed finalization has no terminal usage"
            )

        if (
            usage.terminal_status != descriptor["terminal_status"]
            or usage.actual_units != descriptor["actual_units"]
            or usage.measurement_source
            != descriptor["measurement_source"]
        ):
            raise CampaignIntegrityError(
                "Committed finalization receipt differs from usage"
            )

        if (
            entry.get("record", {}).get("ledger_sha256")
            != entry.get("snapshot_sha256")
        ):
            raise CampaignIntegrityError(
                "Committed finalization journal binding mismatch"
            )

        committed_reader = getattr(
            self.accounting.anchor,
            "read_committed_allow_pending",
            None,
        )

        if not callable(committed_reader):
            raise CampaignIntegrityError(
                "Anchor cannot verify committed finalization"
            )

        committed = committed_reader(
            self.run_identity["campaign_id"]
        )

        if not isinstance(committed, dict):
            raise CampaignIntegrityError(
                "Cannot verify committed finalization head"
            )

        if committed.get("version", -1) < entry["record"]["version"]:
            raise CampaignIntegrityError(
                "Finalization is not present in committed head history"
            )

        self._finalization_usage = usage
        self._finalization_descriptor = descriptor

        return usage

    def _recover_committed_finalization(self):
        if self._closed:
            raise CampaignLifecycleError("Run session is closed")

        return self._find_committed_finalization()

    def prepare_finalization(
        self,
        terminal_status: str,
        *,
        evidence_manifest: dict | None = None,
        actual_units: int | None = None,
    ) -> ComputeUsage | None:
        """
        Prepare an identity-bound terminal usage operation.

        This method does not advance the durable committed head.
        Only commit_finalization() may perform that transition.
        """
        from lawless.optimization.campaign_accounting import (
            _ledger_hash,
            _ledger_payload,
        )

        if self._closed:
            raise CampaignLifecycleError("Run session is closed")

        if terminal_status not in TERMINAL_STATUSES:
            raise ValueError("Invalid terminal status")

        if terminal_status == "completed":
            normalized, manifest_digest, receipt = (
                _normalize_evidence_manifest(
                    Path(self.run_identity["run_root"]),
                    evidence_manifest,
                )
            )
        else:
            if evidence_manifest is not None:
                raise CampaignLifecycleError(
                    "Production evidence is accepted only for completed runs"
                )
            normalized = None
            manifest_digest = None
            receipt = None

        # A deferred session has not constructed CampaignAccounting yet.
        # It cannot have a committed usage visible through this session.
        if self.accounting is None:
            pending = self._read_pending_finalization()

            if pending is None:
                raise CampaignIntegrityError(
                    "Deferred finalization recovery has no pending operation"
                )

            descriptor = pending["descriptor"]

            if (
                descriptor["terminal_status"] != terminal_status
                or descriptor["manifest_sha256"] != manifest_digest
                or descriptor["evidence_receipt"] != receipt
            ):
                raise CampaignIntegrityError(
                    "Conflicting pending finalization intent"
                )

            self._prepared_finalization = pending
            self._finalization_descriptor = descriptor
            return None

        # An already committed operation is an idempotent retry only
        # when its intent is exactly the same.
        committed_usage = self._find_committed_finalization()

        if committed_usage is not None:
            descriptor = self._finalization_descriptor

            if (
                descriptor["terminal_status"] != terminal_status
                or descriptor["manifest_sha256"] != manifest_digest
                or descriptor["evidence_receipt"] != receipt
            ):
                raise CampaignIntegrityError(
                    "Different finalization intent for an already "
                    "finalized run"
                )

            return committed_usage

        # A pending prepared intent must be recovered exactly.
        pending = self._read_pending_finalization()

        if pending is not None:
            descriptor = pending["descriptor"]

            if (
                descriptor["terminal_status"] != terminal_status
                or descriptor["manifest_sha256"] != manifest_digest
                or descriptor["evidence_receipt"] != receipt
            ):
                raise CampaignIntegrityError(
                    "Conflicting pending finalization intent"
                )

            self._prepared_finalization = pending
            self._finalization_descriptor = descriptor
            return None

        if self.existing_usage is not None:
            raise CampaignIntegrityError(
                "Terminal usage already exists without a matching "
                "finalization receipt"
            )

        if actual_units is None:
            actual_units = self.elapsed_units()
            measurement_source = MEASUREMENT_SOURCE
        else:
            if (
                isinstance(actual_units, bool)
                or not isinstance(actual_units, int)
                or actual_units < 0
            ):
                raise ValueError(
                    "actual_units must be a nonnegative integer"
                )
            measurement_source = "explicit-unit-input"

        actual_units, measurement_source = _charge_usage(
            actual_units,
            self.reservation.allowance_units,
            measurement_source,
        )

        descriptor = {
            "schema": FINALIZATION_SCHEMA,
            "campaign_id": self.run_identity["campaign_id"],
            "run_id": self.run_identity["run_id"],
            "reservation_id": self.reservation.reservation_id,
            "terminal_status": terminal_status,
            "actual_units": actual_units,
            "measurement_source": measurement_source,
            "evidence_manifest": normalized,
            "manifest_sha256": manifest_digest,
            "evidence_receipt": receipt,
        }

        operation_id = _make_finalization_operation_id(descriptor)

        self.accounting.validate()

        current = self.accounting.ledger

        if self.accounting._has_durable_operation_protocol() is not True:
            raise CampaignLifecycleError(
                "Finalization requires the durable prepared-operation protocol"
            )

        committed = self.accounting.anchor.read_committed_allow_pending(
            self.run_identity["campaign_id"]
        )

        if not isinstance(committed, dict):
            raise CampaignIntegrityError(
                "Cannot read committed campaign head"
            )

        if (
            committed.get("version") != current.version
            or committed.get("ledger_sha256")
            != _ledger_hash(current)
        ):
            raise CampaignIntegrityError(
                "Finalization predecessor differs from committed head"
            )

        usage = ComputeUsage(
            reservation_id=self.reservation.reservation_id,
            actual_units=actual_units,
            terminal_status=terminal_status,
            measurement_source=measurement_source,
        )

        new_ledger = replace(
            current,
            version=current.version + 1,
            cumulative_actual_units=(
                current.cumulative_actual_units + actual_units
            ),
            usages=current.usages + (usage,),
            previous_hash=_ledger_hash(current),
        )

        self.accounting._validate_proposed(new_ledger)

        new_payload = _ledger_payload(new_ledger)

        record = {
            "campaign_id": self.run_identity["campaign_id"],
            "version": new_ledger.version,
            "ledger_sha256": _ledger_hash(new_ledger),
            "previous_anchor_sha256": _sha256(
                _canonical(committed)
            ),
            "cumulative_reserved_units": (
                new_ledger.cumulative_reserved_units
            ),
            "cumulative_actual_units": (
                new_ledger.cumulative_actual_units
            ),
            "cumulative_candidates": (
                new_ledger.cumulative_candidates
            ),
        }

        try:
            self.accounting.anchor.prepare_operation(
                operation_id,
                record,
                new_payload,
            )
        except Exception as exc:
            # A failed preparation is not assumed to be harmless.
            # Inspect durable state before deciding whether it can
            # be retried.
            pending = self._read_pending_finalization()

            if pending is None:
                raise CampaignLifecycleError(
                    "Finalization preparation could not be confirmed"
                ) from exc

            if (
                pending["operation_id"] != operation_id
                or pending["descriptor"] != descriptor
            ):
                raise CampaignIntegrityError(
                    "Preparation failure left a conflicting intent"
                ) from exc

            self._prepared_finalization = pending
            self._finalization_descriptor = descriptor
            return None

        self._prepared_finalization = {
            "operation_id": operation_id,
            "record": record,
            "ledger_payload": new_payload,
            "ledger": new_ledger,
            "descriptor": descriptor,
        }

        self._finalization_descriptor = descriptor

        return None

    def _commit_deferred_finalization(self) -> ComputeUsage:
        from lawless.optimization.campaign_accounting import (
            CampaignAccounting,
            _ledger_from_dict,
            _ledger_hash,
        )

        prepared = self._prepared_finalization or self._pending_recovery

        if prepared is None:
            raise CampaignLifecycleError(
                "No prepared finalization exists"
            )

        descriptor = prepared["descriptor"]
        self._validate_finalization_identity(descriptor)
        self._verify_descriptor_evidence(descriptor)

        factory = self._accounting_factory
        if not isinstance(factory, dict):
            raise CampaignLifecycleError(
                "Deferred recovery is missing accounting configuration"
            )

        anchor = factory["anchor"]
        baseline_ledger = factory["baseline_ledger"]

        if (
            prepared["ledger"].version != baseline_ledger.version + 1
            or prepared["ledger"].previous_hash != _ledger_hash(baseline_ledger)
        ):
            raise CampaignIntegrityError(
                "Prepared finalization does not extend the committed ledger"
            )

        try:
            accepted = anchor.complete_prepared_operation(
                prepared["operation_id"],
                baseline_ledger.version,
                prepared["record"],
                prepared["ledger_payload"],
            )
        except Exception as exc:
            # The head swap may have happened before the exception.
            # Reconcile only to verify the committed head; never promote
            # a still-pending operation through reconciliation.
            try:
                committed = anchor.read_committed_allow_pending(
                    self.run_identity["campaign_id"]
                )
            except Exception as inspect_exc:
                raise CampaignLifecycleError(
                    "Finalization completion is uncertain; "
                    "reopen and inspect the durable campaign state"
                ) from inspect_exc

            if (
                not isinstance(committed, dict)
                or committed.get("version")
                != prepared["record"]["version"]
                or committed.get("ledger_sha256")
                != prepared["record"]["ledger_sha256"]
            ):
                raise CampaignLifecycleError(
                    "Finalization completion could not be confirmed"
                ) from exc

            accepted = prepared["record"]

        if accepted != prepared["record"]:
            raise CampaignIntegrityError(
                "Finalization completion response mismatch"
            )

        committed = anchor.read_committed_allow_pending(
            self.run_identity["campaign_id"]
        )

        if (
            not isinstance(committed, dict)
            or committed.get("version") != prepared["record"]["version"]
            or committed.get("ledger_sha256")
            != prepared["record"]["ledger_sha256"]
        ):
            raise CampaignIntegrityError(
                "Finalization committed head verification failed"
            )

        self._verify_descriptor_evidence(descriptor)

        # Construct only after the durable head proves commitment.
        # Its normal reconciliation now republishes the committed snapshot.
        accounting = CampaignAccounting(
            ledger_path=factory["ledger_path"],
            anchor=anchor,
            campaign_id=factory["campaign_id"],
            manifest_sha256=factory["manifest_sha256"],
            schedule_sha256=factory["schedule_sha256"],
            compute_limit_units=factory["compute_limit_units"],
            candidate_limit=factory["candidate_limit"],
            create=False,
        )

        accounting.validate()

        self.accounting = accounting
        self._pending_recovery = None
        self._prepared_finalization = None

        usage = self.existing_usage

        if usage is None:
            raise CampaignIntegrityError(
                "Committed finalization has no published usage"
            )

        if (
            usage.terminal_status != descriptor["terminal_status"]
            or usage.actual_units != descriptor["actual_units"]
            or usage.measurement_source != descriptor["measurement_source"]
        ):
            raise CampaignIntegrityError(
                "Committed usage differs from finalization intent"
            )

        self._finalization_usage = usage
        self._finalization_descriptor = descriptor

        return usage

    def commit_finalization(self) -> ComputeUsage:
        """
        Complete the exact prepared operation.

        The durable anchor's head replacement is the commit point.
        Local ledger publication and marker cleanup follow commitment.
        """
        if self._closed:
            raise CampaignLifecycleError("Run session is closed")

        if self.accounting is None:
            return self._commit_deferred_finalization()

        existing = self._find_committed_finalization()

        if existing is not None:
            return existing

        prepared = self._prepared_finalization

        if prepared is None:
            prepared = self._read_pending_finalization()

        if prepared is None:
            raise CampaignLifecycleError(
                "No prepared finalization exists"
            )

        descriptor = prepared["descriptor"]

        self._validate_finalization_identity(descriptor)
        self._verify_descriptor_evidence(descriptor)

        current = self.accounting.ledger

        try:
            accepted = (
                self.accounting.anchor.complete_prepared_operation(
                    prepared["operation_id"],
                    current.version,
                    prepared["record"],
                    prepared["ledger_payload"],
                )
            )
        except Exception as exc:
            # A completion exception may occur after the head swap.
            # Reconcile before deciding whether the operation failed.
            try:
                recovered = self.accounting.anchor.reconcile_committed_head()
            except Exception:
                raise CampaignLifecycleError(
                    "Finalization completion is uncertain; "
                    "reopen and reconcile before retrying"
                ) from exc

            if not isinstance(recovered, dict):
                raise CampaignLifecycleError(
                    "Finalization reconciliation returned invalid data"
                ) from exc

            from lawless.optimization.campaign_accounting import (
                _ledger_from_dict,
                _ledger_hash,
            )

            recovered_ledger = _ledger_from_dict(recovered)

            if (
                recovered_ledger.version != prepared["ledger"].version
                or _ledger_hash(recovered_ledger)
                != prepared["record"]["ledger_sha256"]
            ):
                raise CampaignIntegrityError(
                    "Finalization did not commit the prepared successor"
                ) from exc

            accepted = prepared["record"]

        if accepted != prepared["record"]:
            raise CampaignIntegrityError(
                "Finalization completion response mismatch"
            )

        committed = self.accounting.anchor.read_committed_allow_pending(
            self.run_identity["campaign_id"]
        )

        if (
            not isinstance(committed, dict)
            or committed.get("version")
            != prepared["record"]["version"]
            or committed.get("ledger_sha256")
            != prepared["record"]["ledger_sha256"]
        ):
            raise CampaignIntegrityError(
                "Finalization committed head verification failed"
            )

        self._verify_descriptor_evidence(descriptor)

        from lawless.optimization.campaign_accounting import (
            _ledger_from_dict,
        )

        ledger = _ledger_from_dict(prepared["ledger_payload"])

        self.accounting._write_local(ledger)
        self.accounting.ledger = ledger
        self.accounting.validate()

        usage = self.existing_usage

        if usage is None:
            raise CampaignIntegrityError(
                "Committed finalization has no published usage"
            )

        if (
            usage.terminal_status != descriptor["terminal_status"]
            or usage.actual_units != descriptor["actual_units"]
            or usage.measurement_source != descriptor["measurement_source"]
        ):
            raise CampaignIntegrityError(
                "Committed usage differs from finalization intent"
            )

        self._finalization_usage = usage
        self._finalization_descriptor = descriptor
        self._prepared_finalization = None

        return usage

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._run_lock.release()

    def __enter__(self):
        if self._closed:
            raise CampaignLifecycleError("Run session is closed")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def prepare_campaign_run(
    *,
    repo_root: str | Path,
    authorization_path: str | Path,
    run_root: str | Path,
    campaign_root: str | Path,
    schedule: dict,
    candidate_budget: int,
    compute_limit_units: int,
    candidate_limit: int,
    reservation_allowance_units: int,
    now=None,
) -> CampaignRunSession:
    """
    Authorize, initialize/reopen, reserve, and lock one campaign run.

    campaign_root must be persistent and outside run_root. In Colab this
    should be on the user's existing persistent storage, not ephemeral
    runtime storage, if the campaign must survive runtime replacement.
    """
    from lawless.optimization.campaign_accounting import (
        _ledger_from_dict,
        _ledger_hash,
    )

    # Authorization is deliberately the first stateful-work gate.
    report = authorization_preflight(
        repo_root=repo_root,
        authorization_path=authorization_path,
        schedule=schedule,
        candidate_budget=candidate_budget,
        now=now,
    )

    candidate_budget = _positive_int(
        candidate_budget, "candidate_budget"
    )
    compute_limit_units = _positive_int(
        compute_limit_units, "compute_limit_units"
    )
    candidate_limit = _positive_int(candidate_limit, "candidate_limit")
    reservation_allowance_units = _positive_int(
        reservation_allowance_units,
        "reservation_allowance_units",
    )

    if candidate_budget > candidate_limit:
        raise CampaignLifecycleError(
            "Run candidate budget exceeds campaign candidate limit"
        )
    if reservation_allowance_units > compute_limit_units:
        raise CampaignLifecycleError(
            "Run allowance exceeds reserved allowance"
        )
    if "wall_seconds" in schedule:
        wall_units = elapsed_to_units(schedule["wall_seconds"])
        if reservation_allowance_units < wall_units:
            raise CampaignLifecycleError(
                "Run allowance is below the schedule wall budget"
            )

    manifest_sha256 = planned_identity()
    schedule_sha256 = schedule_identity(schedule, candidate_budget)

    identity = derive_campaign_identity(
        manifest_sha256=manifest_sha256,
        schedule_sha256=schedule_sha256,
        compute_limit_units=compute_limit_units,
        candidate_limit=candidate_limit,
    )

    resolved_run_root = _safe_resolved_path(run_root, "run_root")
    resolved_campaign_root = _safe_resolved_path(
        campaign_root, "campaign_root"
    )

    campaign_dir = resolved_campaign_root / identity["campaign_id"]
    campaign_dir = campaign_dir.resolve()

    if _is_within(campaign_dir, resolved_run_root):
        raise CampaignLifecycleError(
            "Campaign ledger/anchor must be outside run_root"
        )

    run_identity = derive_run_identity(
        identity["campaign_id"],
        resolved_run_root,
    )

    # Create the external campaign directory only after authorization.
    campaign_dir.mkdir(parents=True, exist_ok=True)

    run_lock_digest = _sha256(
        _canonical({"run_root": str(resolved_run_root)})
    )
    run_lock = _ProcessLock(
        resolved_campaign_root
        / ".run-locks"
        / f"{run_lock_digest}.lock",
        nonblocking=True,
    )
    run_lock.acquire()

    try:
        accounting = None
        reservation = None
        carried_units = 0
        pending_recovery = None
        accounting_factory = None

        with _ProcessLock(
            campaign_dir / "campaign-writer.lock",
            nonblocking=False,
        ):
            anchor = DurableCampaignAnchor(
                anchor_dir=campaign_dir / "anchor",
                campaign_id=identity["campaign_id"],
                manifest_sha256=manifest_sha256,
                schedule_sha256=schedule_sha256,
                compute_limit_units=compute_limit_units,
                candidate_limit=candidate_limit,
            )

            marker_reader = getattr(
                anchor,
                "_read_pending_marker",
                None,
            )

            try:
                marker = (
                    marker_reader()
                    if callable(marker_reader)
                    else None
                )
            except Exception as exc:
                raise CampaignIntegrityError(
                    "Cannot inspect pending campaign operation"
                ) from exc

            descriptor = None
            if marker is not None:
                if not isinstance(marker, dict):
                    raise CampaignIntegrityError(
                        "Pending campaign operation marker is malformed"
                    )

                descriptor = _decode_finalization_operation_id(
                    marker.get("operation_id")
                )

                if descriptor is not None:
                    journal = anchor._read_journal()
                    journal_has_operation = any(
                        isinstance(entry, dict)
                        and entry.get("operation_id")
                        == marker.get("operation_id")
                        for entry in journal
                    )

                    if not journal_has_operation:
                        head = anchor._read_head()
                        if (
                            marker.get("previous_journal_hash")
                            != head.get("journal_hash")
                        ):
                            raise CampaignIntegrityError(
                                "Orphan pending marker predecessor mismatch"
                            )

                        anchor._cleanup_pending_marker()
                        descriptor = None

            if descriptor is None:
                # No recognized finalization marker: preserve the strict
                # normal initialization/reopen behavior. In particular,
                # this does not promote an unrelated pending operation.
                accounting = _initialize_or_reopen(
                    ledger_path=campaign_dir / "ledger.json",
                    anchor=anchor,
                    campaign_id=identity["campaign_id"],
                    manifest_sha256=manifest_sha256,
                    schedule_sha256=schedule_sha256,
                    compute_limit_units=compute_limit_units,
                    candidate_limit=candidate_limit,
                )

                reservations = {
                    item.reservation_id: item
                    for item in accounting.ledger.reservations
                }
                reservation = reservations.get(
                    run_identity["reservation_id"]
                )

                if reservation is None:
                    reservation = accounting.reserve(
                        reservation_id=run_identity["reservation_id"],
                        allowance_units=reservation_allowance_units,
                        candidate_budget=candidate_budget,
                        run_id=run_identity["run_id"],
                    )
                else:
                    if (
                        reservation.allowance_units
                        != reservation_allowance_units
                        or reservation.candidate_budget != candidate_budget
                        or reservation.run_id != run_identity["run_id"]
                    ):
                        raise CampaignIntegrityError(
                            "Existing reservation does not match this run"
                        )

                accounting.validate()

                has_usage = any(
                    item.reservation_id == reservation.reservation_id
                    for item in accounting.ledger.usages
                )

                if not has_usage:
                    carried_units = _carried_units(
                        campaign_dir,
                        reservation.reservation_id,
                        run_identity["run_id"],
                        time.time(),
                    )
                    _write_session_record(
                        campaign_dir,
                        reservation.reservation_id,
                        run_identity["run_id"],
                        carried_units,
                        time.time(),
                    )

            else:
                # Validate the operation's identity before exposing a
                # recovery session. No prepared operation is completed here.
                if (
                    descriptor["campaign_id"] != identity["campaign_id"]
                    or descriptor["run_id"] != run_identity["run_id"]
                    or descriptor["reservation_id"]
                    != run_identity["reservation_id"]
                ):
                    raise CampaignIntegrityError(
                        "Pending finalization identity does not match this run"
                    )

                committed_reader = getattr(
                    anchor,
                    "read_committed_allow_pending",
                    None,
                )
                snapshot_reader = getattr(
                    anchor,
                    "_read_snapshot",
                    None,
                )

                if (
                    not callable(committed_reader)
                    or not callable(snapshot_reader)
                ):
                    raise CampaignIntegrityError(
                        "Anchor cannot inspect pending finalization safely"
                    )

                try:
                    committed_record = committed_reader(
                        identity["campaign_id"]
                    )
                    if not isinstance(committed_record, dict):
                        raise CampaignIntegrityError(
                            "Committed campaign head is unavailable"
                        )

                    prepared_payload = snapshot_reader(
                        marker["snapshot_sha256"]
                    )
                    if not isinstance(prepared_payload, dict):
                        raise CampaignIntegrityError(
                            "Pending finalization snapshot is malformed"
                        )

                    prepared_ledger = _ledger_from_dict(prepared_payload)

                    # A crash may occur after the durable head replacement
                    # but before pending-marker cleanup. In that state the
                    # committed head already names the prepared ledger.
                    head_already_prepared = (
                        committed_record.get("version")
                        == prepared_ledger.version
                        and committed_record.get("ledger_sha256")
                        == marker.get("snapshot_sha256")
                        and _ledger_hash(prepared_ledger)
                        == marker.get("snapshot_sha256")
                    )

                    if head_already_prepared:
                        # Validate the prepared ledger against its actual
                        # predecessor, not against itself as the current
                        # committed head.
                        predecessor_sha256 = prepared_ledger.previous_hash
                        if (
                            not isinstance(predecessor_sha256, str)
                            or len(predecessor_sha256) != 64
                        ):
                            raise CampaignIntegrityError(
                                "Committed finalization predecessor hash is malformed"
                            )

                        baseline_payload = snapshot_reader(
                            predecessor_sha256
                        )
                    else:
                        baseline_payload = snapshot_reader(
                            committed_record["ledger_sha256"]
                        )

                except CampaignIntegrityError:
                    raise
                except Exception as exc:
                    raise CampaignIntegrityError(
                        "Cannot read pending finalization snapshots"
                    ) from exc

                if (
                    not isinstance(baseline_payload, dict)
                    or not isinstance(prepared_payload, dict)
                ):
                    raise CampaignIntegrityError(
                        "Pending finalization snapshot is malformed"
                    )

                try:
                    baseline_ledger = _ledger_from_dict(baseline_payload)
                    prepared_ledger = _ledger_from_dict(prepared_payload)
                except Exception as exc:
                    raise CampaignIntegrityError(
                        "Pending finalization ledger is malformed"
                    ) from exc

                reservations = {
                    item.reservation_id: item
                    for item in baseline_ledger.reservations
                }
                reservation = reservations.get(
                    run_identity["reservation_id"]
                )

                if reservation is None:
                    raise CampaignIntegrityError(
                        "Pending finalization reservation is missing"
                    )

                if (
                    reservation.allowance_units
                    != reservation_allowance_units
                    or reservation.candidate_budget != candidate_budget
                    or reservation.run_id != run_identity["run_id"]
                ):
                    raise CampaignIntegrityError(
                        "Pending finalization reservation identity mismatch"
                    )

                if (
                    baseline_ledger.campaign_id != identity["campaign_id"]
                    or baseline_ledger.manifest_sha256 != manifest_sha256
                    or baseline_ledger.schedule_sha256 != schedule_sha256
                    or baseline_ledger.compute_limit_units
                    != compute_limit_units
                    or baseline_ledger.candidate_limit != candidate_limit
                ):
                    raise CampaignIntegrityError(
                        "Pending finalization baseline identity mismatch"
                    )

                record = marker.get("record")
                if not isinstance(record, dict):
                    raise CampaignIntegrityError(
                        "Pending finalization record is malformed"
                    )

                prepared_usage = [
                    item
                    for item in prepared_ledger.usages
                    if item.reservation_id == reservation.reservation_id
                ]

                if (
                    prepared_ledger.campaign_id != identity["campaign_id"]
                    or prepared_ledger.version != baseline_ledger.version + 1
                    or prepared_ledger.previous_hash
                    != _ledger_hash(baseline_ledger)
                    or prepared_ledger.reservations
                    != baseline_ledger.reservations
                    or prepared_ledger.usages[:-1]
                    != baseline_ledger.usages
                    or len(prepared_usage) != 1
                    or len(prepared_ledger.usages)
                    != len(baseline_ledger.usages) + 1
                ):
                    raise CampaignIntegrityError(
                        "Pending finalization is not the exact ledger successor"
                    )

                usage = prepared_ledger.usages[-1]

                if (
                    usage.reservation_id != reservation.reservation_id
                    or usage.terminal_status != descriptor["terminal_status"]
                    or usage.actual_units != descriptor["actual_units"]
                    or usage.measurement_source
                    != descriptor["measurement_source"]
                    or usage.actual_units > reservation.allowance_units
                    or prepared_ledger.cumulative_reserved_units
                    != baseline_ledger.cumulative_reserved_units
                    or prepared_ledger.cumulative_candidates
                    != baseline_ledger.cumulative_candidates
                    or prepared_ledger.cumulative_actual_units
                    != (
                        baseline_ledger.cumulative_actual_units
                        + usage.actual_units
                    )
                ):
                    raise CampaignIntegrityError(
                        "Pending finalization usage differs from its descriptor"
                    )

                if (
                    record.get("campaign_id") != identity["campaign_id"]
                    or record.get("version") != prepared_ledger.version
                    or record.get("ledger_sha256")
                    != marker.get("snapshot_sha256")
                    or record.get("ledger_sha256")
                    != _ledger_hash(prepared_ledger)
                    or record.get("cumulative_reserved_units")
                    != prepared_ledger.cumulative_reserved_units
                    or record.get("cumulative_actual_units")
                    != prepared_ledger.cumulative_actual_units
                    or record.get("cumulative_candidates")
                    != prepared_ledger.cumulative_candidates
                ):
                    raise CampaignIntegrityError(
                        "Pending finalization record binding mismatch"
                    )

                if head_already_prepared:
                    # The anchor head is already the exact prepared
                    # successor. Reopen through the normal accounting path:
                    # it validates/reconciles the committed head and may
                    # finish pending-marker cleanup. The session's
                    # committed-finalization recovery then reconstructs
                    # the original usage without trying to commit again.
                    accounting = _initialize_or_reopen(
                        ledger_path=campaign_dir / "ledger.json",
                        anchor=anchor,
                        campaign_id=identity["campaign_id"],
                        manifest_sha256=manifest_sha256,
                        schedule_sha256=schedule_sha256,
                        compute_limit_units=compute_limit_units,
                        candidate_limit=candidate_limit,
                    )

                    committed_reservations = {
                        item.reservation_id: item
                        for item in accounting.ledger.reservations
                    }
                    committed_reservation = committed_reservations.get(
                        run_identity["reservation_id"]
                    )

                    if committed_reservation != reservation:
                        raise CampaignIntegrityError(
                            "Committed finalization reservation differs from its predecessor"
                        )

                    accounting.validate()
                    reservation = committed_reservation
                    pending_recovery = None
                    accounting_factory = None

                else:
                    pending_recovery = {
                        "operation_id": marker["operation_id"],
                        "record": record,
                        "ledger_payload": prepared_payload,
                        "ledger": prepared_ledger,
                        "descriptor": descriptor,
                    }

                    accounting_factory = {
                        "ledger_path": campaign_dir / "ledger.json",
                        "anchor": anchor,
                        "campaign_id": identity["campaign_id"],
                        "manifest_sha256": manifest_sha256,
                        "schedule_sha256": schedule_sha256,
                        "compute_limit_units": compute_limit_units,
                        "candidate_limit": candidate_limit,
                        "baseline_ledger": baseline_ledger,
                    }

        session = CampaignRunSession(
            accounting=accounting,
            reservation=reservation,
            run_identity=run_identity,
            run_lock=run_lock,
            started_monotonic_ns=time.monotonic_ns(),
            carried_units=carried_units,
            campaign_dir=campaign_dir,
            pending_recovery=pending_recovery,
            accounting_factory=accounting_factory,
        )

        try:
            if pending_recovery is not None:
                session._validate_finalization_identity(
                    pending_recovery["descriptor"]
                )
                session._verify_descriptor_evidence(
                    pending_recovery["descriptor"]
                )
            else:
                # A committed finalization is reconstructed without
                # re-executing the pilot.
                session._recover_committed_finalization()
        except BaseException:
            session.close()
            raise

        return session

    except BaseException:
        run_lock.release()
        raise
