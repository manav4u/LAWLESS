from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Protocol


SCHEMA_VERSION = 1


class CampaignIntegrityError(RuntimeError):
    """Campaign state is missing, inconsistent, stale, or unverifiable."""


class CampaignBudgetError(RuntimeError):
    """A requested reservation exceeds the remaining campaign budget."""


class CampaignAnchorError(CampaignIntegrityError):
    """The trusted anchor rejected or could not verify an update."""


@dataclass(frozen=True)
class ComputeReservation:
    reservation_id: str
    allowance_units: int
    candidate_budget: int
    run_id: str
    sequence: int


@dataclass(frozen=True)
class ComputeUsage:
    reservation_id: str
    actual_units: int
    terminal_status: str
    measurement_source: str


@dataclass(frozen=True)
class CampaignLedger:
    campaign_id: str
    manifest_sha256: str
    schedule_sha256: str
    compute_limit_units: int
    candidate_limit: int
    version: int
    cumulative_reserved_units: int
    cumulative_actual_units: int
    cumulative_candidates: int
    reservations: tuple[ComputeReservation, ...]
    usages: tuple[ComputeUsage, ...]
    previous_hash: str | None


@dataclass(frozen=True)
class AnchorRecord:
    campaign_id: str
    version: int
    ledger_sha256: str
    previous_anchor_sha256: str | None
    cumulative_reserved_units: int
    cumulative_actual_units: int
    cumulative_candidates: int


class CampaignAnchor(Protocol):
    """Anchor implementation must live outside the campaign rollback domain."""

    def read(self, campaign_id: str) -> AnchorRecord | None:
        ...

    def compare_and_swap(
        self,
        campaign_id: str,
        expected_version: int | None,
        new_record: AnchorRecord,
    ) -> AnchorRecord:
        ...


class MemoryCampaignAnchor:
    """
    Deterministic test anchor.

    NOT a production anchor. Its state is process-local and can be lost.
    """

    def __init__(self):
        self._records: dict[str, AnchorRecord] = {}

    def read(self, campaign_id: str) -> AnchorRecord | None:
        return self._records.get(campaign_id)

    def compare_and_swap(
        self,
        campaign_id: str,
        expected_version: int | None,
        new_record: AnchorRecord,
    ) -> AnchorRecord:
        current = self._records.get(campaign_id)
        actual_version = None if current is None else current.version

        if actual_version != expected_version:
            raise CampaignAnchorError("Anchor version conflict")

        if new_record.campaign_id != campaign_id:
            raise CampaignAnchorError("Anchor campaign identity mismatch")

        expected_new_version = (
            0 if expected_version is None else expected_version + 1
        )
        if new_record.version != expected_new_version:
            raise CampaignAnchorError("Invalid anchor version transition")

        self._records[campaign_id] = new_record
        return new_record

    def read_committed_allow_pending(self, campaign_id: str):
        """
        Return the committed record through the common anchor interface.

        The in-memory anchor has no prepared journal entries or pending
        operation state, so its ordinary read is already authoritative.
        """
        return self.read(campaign_id)


def _canonical(value) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _ledger_payload(ledger: CampaignLedger) -> dict:
    return asdict(ledger)


def _ledger_hash(ledger: CampaignLedger) -> str:
    return _sha256(_canonical(_ledger_payload(ledger)))


def _positive_int(value, label: str, allow_zero=False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer")
    if value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"{label} must be positive")
    return value


def _valid_sha256(value: str, label: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(c not in "0123456789abcdef" for c in value)
    ):
        raise ValueError(f"Invalid {label} SHA-256")


def _reservation_from_dict(value: dict) -> ComputeReservation:
    return ComputeReservation(**value)


def _usage_from_dict(value: dict) -> ComputeUsage:
    return ComputeUsage(**value)


def _ledger_from_dict(value: dict) -> CampaignLedger:
    data = dict(value)
    data["reservations"] = tuple(
        _reservation_from_dict(item) for item in data["reservations"]
    )
    data["usages"] = tuple(
        _usage_from_dict(item) for item in data["usages"]
    )
    return CampaignLedger(**data)


class CampaignAccounting:
    """
    Monotonic campaign compute accounting.

    A reservation is charged in full before execution. Actual compute is
    recorded separately and never refunds a reservation.

    The local ledger is not a trusted anchor. Operations require its hash
    and counters to match the independently supplied CampaignAnchor.
    """

    def __init__(
        self,
        ledger_path: str | Path,
        anchor: CampaignAnchor,
        campaign_id: str,
        manifest_sha256: str,
        schedule_sha256: str,
        compute_limit_units: int,
        candidate_limit: int,
        create: bool = False,
    ):
        self.path = Path(ledger_path)
        self.anchor = anchor
        self.campaign_id = campaign_id

        if not campaign_id:
            raise ValueError("campaign_id is required")
        _valid_sha256(manifest_sha256, "manifest")
        _valid_sha256(schedule_sha256, "schedule")
        _positive_int(compute_limit_units, "compute_limit_units")
        _positive_int(candidate_limit, "candidate_limit")

        if create:
            if self.path.exists() or anchor.read(campaign_id) is not None:
                raise CampaignIntegrityError("Campaign already exists")

            initial = CampaignLedger(
                campaign_id=campaign_id,
                manifest_sha256=manifest_sha256,
                schedule_sha256=schedule_sha256,
                compute_limit_units=compute_limit_units,
                candidate_limit=candidate_limit,
                version=0,
                cumulative_reserved_units=0,
                cumulative_actual_units=0,
                cumulative_candidates=0,
                reservations=(),
                usages=(),
                previous_hash=None,
            )
            record = AnchorRecord(
                campaign_id=campaign_id,
                version=0,
                ledger_sha256=_ledger_hash(initial),
                previous_anchor_sha256=None,
                cumulative_reserved_units=0,
                cumulative_actual_units=0,
                cumulative_candidates=0,
            )
            accepted = anchor.compare_and_swap(campaign_id, None, record)
            if accepted != record:
                raise CampaignAnchorError("Initial anchor response mismatch")
            self._write_local(initial)
            self.ledger = initial
        else:
            durable_recovery = getattr(
                anchor, "reconcile_committed_head", None
            )
            if callable(durable_recovery):
                recovered = durable_recovery()
                if not isinstance(recovered, dict):
                    raise CampaignAnchorError(
                        "Durable reconciliation returned invalid ledger"
                    )
                self.ledger = _ledger_from_dict(recovered)
                self._write_local(self.ledger)
            else:
                self.ledger = self._read_local()

            self._validate_identity(
                manifest_sha256,
                schedule_sha256,
                compute_limit_units,
                candidate_limit,
            )
            self.validate()

    @property
    def remaining_reserved_budget(self) -> int:
        return (
            self.ledger.compute_limit_units
            - self.ledger.cumulative_reserved_units
        )

    @property
    def remaining_candidate_budget(self) -> int:
        return (
            self.ledger.candidate_limit
            - self.ledger.cumulative_candidates
        )

    def _validate_identity(
        self,
        manifest_sha256,
        schedule_sha256,
        compute_limit_units,
        candidate_limit,
    ):
        ledger = self.ledger
        if (
            ledger.campaign_id != self.campaign_id
            or ledger.manifest_sha256 != manifest_sha256
            or ledger.schedule_sha256 != schedule_sha256
            or ledger.compute_limit_units != compute_limit_units
            or ledger.candidate_limit != candidate_limit
        ):
            raise CampaignIntegrityError("Campaign identity mismatch")

    def _read_local(self) -> CampaignLedger:
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
            if value.get("schema_version") != SCHEMA_VERSION:
                raise CampaignIntegrityError("Unsupported ledger schema")
            return _ledger_from_dict(value["ledger"])
        except CampaignIntegrityError:
            raise
        except Exception as exc:
            raise CampaignIntegrityError(
                "Cannot read campaign ledger"
            ) from exc

    def _write_local(self, ledger: CampaignLedger) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = _canonical({
            "schema_version": SCHEMA_VERSION,
            "ledger": _ledger_payload(ledger),
        })

        fd, temporary = tempfile.mkstemp(
            prefix=f".{self.path.name}.",
            dir=str(self.path.parent),
        )
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
            directory_fd = os.open(self.path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except Exception:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
            raise

    def validate(self) -> None:
        ledger = self.ledger

        _positive_int(ledger.compute_limit_units, "compute limit")
        _positive_int(ledger.candidate_limit, "candidate limit")
        _positive_int(ledger.version, "ledger version", allow_zero=True)

        reservation_ids = [r.reservation_id for r in ledger.reservations]
        if len(reservation_ids) != len(set(reservation_ids)):
            raise CampaignIntegrityError("Duplicate reservation ID")

        usage_ids = [u.reservation_id for u in ledger.usages]
        if len(usage_ids) != len(set(usage_ids)):
            raise CampaignIntegrityError("Duplicate usage record")

        reservations = {r.reservation_id: r for r in ledger.reservations}
        if not set(usage_ids).issubset(reservations):
            raise CampaignIntegrityError("Usage without reservation")

        reserved = sum(r.allowance_units for r in ledger.reservations)
        candidates = sum(r.candidate_budget for r in ledger.reservations)
        actual = sum(u.actual_units for u in ledger.usages)

        if reserved != ledger.cumulative_reserved_units:
            raise CampaignIntegrityError("Reserved compute total mismatch")
        if candidates != ledger.cumulative_candidates:
            raise CampaignIntegrityError("Candidate total mismatch")
        if actual != ledger.cumulative_actual_units:
            raise CampaignIntegrityError("Actual compute total mismatch")
        if actual > reserved:
            raise CampaignIntegrityError("Actual compute exceeds reservations")
        if reserved > ledger.compute_limit_units:
            raise CampaignIntegrityError("Compute budget exceeded")
        if candidates > ledger.candidate_limit:
            raise CampaignIntegrityError("Candidate budget exceeded")

        for reservation in ledger.reservations:
            _positive_int(reservation.allowance_units, "reservation allowance")
            _positive_int(reservation.candidate_budget, "candidate budget")
            if not reservation.reservation_id or not reservation.run_id:
                raise CampaignIntegrityError("Incomplete reservation identity")

        for usage in ledger.usages:
            _positive_int(usage.actual_units, "actual usage", allow_zero=True)
            reservation = reservations[usage.reservation_id]
            if usage.actual_units > reservation.allowance_units:
                raise CampaignIntegrityError("Usage exceeds reservation")
            if not usage.terminal_status or not usage.measurement_source:
                raise CampaignIntegrityError("Incomplete usage record")

        anchor = self.anchor.read_committed_allow_pending(
            self.campaign_id
        )
        if anchor is None:
            raise CampaignAnchorError("Trusted anchor is missing")

        # Normalize the supported committed-record representations.
        if isinstance(anchor, dict):
            anchor_fields = anchor
        elif isinstance(anchor, AnchorRecord):
            anchor_fields = asdict(anchor)
        else:
            raise CampaignAnchorError(
                "Trusted anchor returned an invalid record"
            )

        if (
            anchor_fields.get("campaign_id") != ledger.campaign_id
            or anchor_fields.get("version") != ledger.version
            or anchor_fields.get("ledger_sha256") != _ledger_hash(ledger)
            or anchor_fields.get("cumulative_reserved_units") != reserved
            or anchor_fields.get("cumulative_actual_units") != actual
            or anchor_fields.get("cumulative_candidates") != candidates
        ):
            raise CampaignAnchorError(
                "Ledger differs from trusted anchor"
            )
    def _validate_proposed(self, ledger: CampaignLedger) -> None:
        reservations = {
            item.reservation_id: item
            for item in ledger.reservations
        }
        usages = {
            item.reservation_id: item
            for item in ledger.usages
        }

        if len(reservations) != len(ledger.reservations):
            raise CampaignIntegrityError("Duplicate reservation ID")
        if len(usages) != len(ledger.usages):
            raise CampaignIntegrityError("Duplicate usage record")
        if not set(usages).issubset(reservations):
            raise CampaignIntegrityError("Usage without reservation")

        reserved = sum(
            item.allowance_units for item in ledger.reservations
        )
        candidates = sum(
            item.candidate_budget for item in ledger.reservations
        )
        actual = sum(
            item.actual_units for item in ledger.usages
        )

        if reserved != ledger.cumulative_reserved_units:
            raise CampaignIntegrityError("Proposed reserved total mismatch")
        if candidates != ledger.cumulative_candidates:
            raise CampaignIntegrityError("Proposed candidate total mismatch")
        if actual != ledger.cumulative_actual_units:
            raise CampaignIntegrityError("Proposed actual total mismatch")
        if actual > reserved:
            raise CampaignIntegrityError("Proposed actual exceeds reserved")
        if reserved > ledger.compute_limit_units:
            raise CampaignIntegrityError("Proposed compute budget exceeded")
        if candidates > ledger.candidate_limit:
            raise CampaignIntegrityError("Proposed candidate budget exceeded")

    def _has_durable_operation_protocol(self) -> bool:
        return all(
            callable(getattr(self.anchor, name, None))
            for name in (
                "prepare_operation",
                "complete_prepared_operation",
                "reconcile_committed_head",
            )
        )

    def _commit(self, new_ledger: CampaignLedger) -> None:
        self.validate()
        current = self.ledger
        if new_ledger.version != current.version + 1:
            raise CampaignIntegrityError(
                "Invalid ledger version transition"
            )

        self._validate_proposed(new_ledger)

        if self._has_durable_operation_protocol():
            self._commit_durable(current, new_ledger)
            return

        previous_anchor = self.anchor.read(self.campaign_id)
        if previous_anchor is None:
            raise CampaignAnchorError("Trusted anchor is missing")

        anchor_record = AnchorRecord(
            campaign_id=self.campaign_id,
            version=new_ledger.version,
            ledger_sha256=_ledger_hash(new_ledger),
            previous_anchor_sha256=_sha256(
                _canonical(asdict(previous_anchor))
            ),
            cumulative_reserved_units=new_ledger.cumulative_reserved_units,
            cumulative_actual_units=new_ledger.cumulative_actual_units,
            cumulative_candidates=new_ledger.cumulative_candidates,
        )

        accepted = self.anchor.compare_and_swap(
            self.campaign_id,
            current.version,
            anchor_record,
        )
        if accepted != anchor_record:
            raise CampaignAnchorError("Anchor update was not confirmed")

        self._write_local(new_ledger)
        self.ledger = new_ledger

    def _commit_durable(
        self,
        current: CampaignLedger,
        new_ledger: CampaignLedger,
    ) -> None:
        committed = self.anchor.read_committed_allow_pending(
            self.campaign_id
        )
        if committed is None:
            raise CampaignAnchorError("Trusted anchor is missing")

        if (
            committed["campaign_id"] != current.campaign_id
            or committed["version"] != current.version
            or committed["ledger_sha256"] != _ledger_hash(current)
            or committed["cumulative_reserved_units"]
            != current.cumulative_reserved_units
            or committed["cumulative_actual_units"]
            != current.cumulative_actual_units
            or committed["cumulative_candidates"]
            != current.cumulative_candidates
        ):
            raise CampaignAnchorError(
                "Local ledger differs from committed head"
            )

        record = AnchorRecord(
            campaign_id=self.campaign_id,
            version=new_ledger.version,
            ledger_sha256=_ledger_hash(new_ledger),
            previous_anchor_sha256=_sha256(
                _canonical(committed)
            ),
            cumulative_reserved_units=(
                new_ledger.cumulative_reserved_units
            ),
            cumulative_actual_units=(
                new_ledger.cumulative_actual_units
            ),
            cumulative_candidates=(
                new_ledger.cumulative_candidates
            ),
        )

        new_record = asdict(record)
        new_payload = _ledger_payload(new_ledger)

        operation_id = (
            "campaign-accounting-v1-"
            + _sha256(
                _canonical({
                    "campaign_id": self.campaign_id,
                    "record": new_record,
                    "ledger": new_payload,
                })
            )
        )

        prepare_error = None

        try:
            self.anchor.prepare_operation(
                operation_id,
                new_record,
                new_payload,
            )
        except Exception as exc:
            prepare_error = exc

        try:
            accepted = self.anchor.complete_prepared_operation(
                operation_id,
                current.version,
                new_record,
                new_payload,
            )
        except Exception as completion_error:
            if prepare_error is not None:
                raise CampaignAnchorError(
                    "Preparation failed and identity-bound completion "
                    "could not be confirmed; prepare failure: "
                    f"{type(prepare_error).__name__}: {prepare_error}"
                ) from completion_error

            raise

        if accepted != new_record:
            raise CampaignAnchorError(
                "Durable completion was not confirmed"
            )

        # Publication follows the durable head advancement.
        # A failure here leaves the commit intact and is recoverable
        # through reconcile_committed_head() on the next reopen.
        self._write_local(new_ledger)
        self.ledger = new_ledger

    def reserve(
        self,
        reservation_id: str,
        allowance_units: int,
        candidate_budget: int,
        run_id: str,
    ) -> ComputeReservation:
        self.validate()
        _positive_int(allowance_units, "allowance_units")
        _positive_int(candidate_budget, "candidate_budget")

        if not reservation_id or not run_id:
            raise ValueError("reservation_id and run_id are required")

        if any(
            r.reservation_id == reservation_id
            for r in self.ledger.reservations
        ):
            raise CampaignIntegrityError("Reservation ID replay")

        if allowance_units > self.remaining_reserved_budget:
            raise CampaignBudgetError("Insufficient compute budget")

        if candidate_budget > self.remaining_candidate_budget:
            raise CampaignBudgetError("Insufficient candidate budget")

        reservation = ComputeReservation(
            reservation_id=reservation_id,
            allowance_units=allowance_units,
            candidate_budget=candidate_budget,
            run_id=run_id,
            sequence=self.ledger.version + 1,
        )
        old = self.ledger
        new = replace(
            old,
            version=old.version + 1,
            cumulative_reserved_units=(
                old.cumulative_reserved_units + allowance_units
            ),
            cumulative_candidates=(
                old.cumulative_candidates + candidate_budget
            ),
            reservations=old.reservations + (reservation,),
            previous_hash=_ledger_hash(old),
        )
        self._commit(new)
        return reservation

    def record_usage(
        self,
        reservation_id: str,
        actual_units: int,
        terminal_status: str,
        measurement_source: str,
    ) -> ComputeUsage:
        self.validate()
        _positive_int(actual_units, "actual_units", allow_zero=True)

        reservations = {
            r.reservation_id: r for r in self.ledger.reservations
        }
        reservation = reservations.get(reservation_id)
        if reservation is None:
            raise CampaignIntegrityError("Unknown reservation")

        if any(
            u.reservation_id == reservation_id
            for u in self.ledger.usages
        ):
            raise CampaignIntegrityError("Usage record replay")

        if actual_units > reservation.allowance_units:
            raise CampaignIntegrityError("Usage exceeds reservation")

        if not terminal_status or not measurement_source:
            raise ValueError(
                "Terminal status and measurement source required"
            )

        usage = ComputeUsage(
            reservation_id=reservation_id,
            actual_units=actual_units,
            terminal_status=terminal_status,
            measurement_source=measurement_source,
        )
        old = self.ledger
        new = replace(
            old,
            version=old.version + 1,
            cumulative_actual_units=(
                old.cumulative_actual_units + actual_units
            ),
            usages=old.usages + (usage,),
            previous_hash=_ledger_hash(old),
        )
        self._commit(new)
        return usage
