
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import time
from dataclasses import asdict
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
        accounting: CampaignAccounting,
        reservation: ComputeReservation,
        run_identity: dict,
        run_lock: _ProcessLock,
        started_monotonic_ns: int,
    ):
        self.accounting = accounting
        self.reservation = reservation
        self.run_identity = dict(run_identity)
        self._run_lock = run_lock
        self._started_monotonic_ns = started_monotonic_ns
        self._closed = False

    @property
    def already_terminal(self) -> bool:
        return any(
            item.reservation_id == self.reservation.reservation_id
            for item in self.accounting.ledger.usages
        )

    @property
    def existing_usage(self) -> ComputeUsage | None:
        for item in self.accounting.ledger.usages:
            if item.reservation_id == self.reservation.reservation_id:
                return item
        return None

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

        if actual_units > self.reservation.allowance_units:
            raise CampaignIntegrityError(
                "Measured usage exceeds reserved allowance; "
                "reservation remains charged and no usage is committed"
            )

        return self.accounting.record_usage(
            reservation_id=self.reservation.reservation_id,
            actual_units=actual_units,
            terminal_status=terminal_status,
            measurement_source=measurement_source,
        )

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
            "Run allowance exceeds campaign compute limit"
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

    # The run lock is held through execution. Campaign setup and reservation
    # use a separate short lock so distinct runs serialize ledger creation
    # and reservation without blocking one another during execution.
    # Lock identity is based on the resolved run path, not campaign_id.
    # Thus even a changed campaign identity cannot create a second lock
    # for the same run when using the same persistent campaign root.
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
            existing = reservations.get(run_identity["reservation_id"])

            if existing is None:
                reservation = accounting.reserve(
                    reservation_id=run_identity["reservation_id"],
                    allowance_units=reservation_allowance_units,
                    candidate_budget=candidate_budget,
                    run_id=run_identity["run_id"],
                )
            else:
                # Idempotent resume: reuse only an exact identity match.
                if (
                    existing.allowance_units
                    != reservation_allowance_units
                    or existing.candidate_budget != candidate_budget
                    or existing.run_id != run_identity["run_id"]
                ):
                    raise CampaignIntegrityError(
                        "Existing reservation does not match this run"
                    )
                reservation = existing

            # Revalidate after reserve/replay before exposing the session.
            accounting.validate()

        return CampaignRunSession(
            accounting=accounting,
            reservation=reservation,
            run_identity=run_identity,
            run_lock=run_lock,
            started_monotonic_ns=time.monotonic_ns(),
        )

    except BaseException:
        run_lock.release()
        raise
