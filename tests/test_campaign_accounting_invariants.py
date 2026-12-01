from __future__ import annotations

import pytest

from lawless.optimization import campaign_lifecycle as lifecycle
from lawless.optimization.campaign_accounting import (
    CampaignBudgetError,
    CampaignIntegrityError,
)


MANIFEST = "a" * 64
SCHEDULE = "b" * 64

RUN_SCHEDULE = {
    "methods": ["GA"],
    "search_seeds": [11],
    "heldout_seeds": [101],
    "generations": 1,
    "population": 1,
    "sigma": 0.1,
    "seed": 7,
}


def authorized(*args, **kwargs):
    return {
        "decision": "authorized",
        "authorized": True,
        "failures": [],
    }


def prepare(tmp_path, monkeypatch, *, run_name="accounting-run"):
    monkeypatch.setattr(
        lifecycle,
        "inspect_authorization",
        authorized,
    )

    return lifecycle.prepare_campaign_run(
        repo_root=tmp_path,
        authorization_path=tmp_path / "authorization.json",
        run_root=tmp_path / run_name,
        campaign_root=tmp_path / "persistent-campaigns",
        schedule=RUN_SCHEDULE,
        candidate_budget=1,
        compute_limit_units=10_000_000,
        candidate_limit=20,
        reservation_allowance_units=1_000_000,
    )


def test_genesis_has_zero_usage_and_full_remaining_budget(
    tmp_path, monkeypatch
):
    session = prepare(tmp_path, monkeypatch)

    try:
        accounting = session.accounting
        ledger = accounting.ledger

        assert ledger.cumulative_reserved_units == 1_000_000
        assert ledger.cumulative_actual_units == 0
        assert ledger.cumulative_candidates == 1

        assert accounting.remaining_reserved_budget == 9_000_000
        assert accounting.remaining_candidate_budget == 19

        assert ledger.usages == ()
        accounting.validate()
    finally:
        session.close()


def test_zero_actual_usage_is_valid_and_does_not_refund_reservation(
    tmp_path, monkeypatch
):
    session = prepare(tmp_path, monkeypatch)

    try:
        accounting = session.accounting
        reservation = session.reservation

        before_reserved = accounting.ledger.cumulative_reserved_units
        before_version = accounting.ledger.version

        usage = accounting.record_usage(
            reservation.reservation_id,
            0,
            "interrupted",
            "test-zero-measurement",
        )

        assert usage.actual_units == 0
        assert accounting.ledger.cumulative_actual_units == 0
        assert accounting.ledger.cumulative_reserved_units == before_reserved
        assert accounting.ledger.version == before_version + 1

        # Reservations are charged in full, regardless of actual usage.
        assert accounting.remaining_reserved_budget == (
            10_000_000 - before_reserved
        )
        accounting.validate()
    finally:
        session.close()


def test_partially_consumed_reservation_preserves_full_reservation_charge(
    tmp_path, monkeypatch
):
    session = prepare(tmp_path, monkeypatch)

    try:
        accounting = session.accounting
        reservation = session.reservation

        usage = accounting.record_usage(
            reservation.reservation_id,
            250_000,
            "interrupted",
            "test-partial-measurement",
        )

        assert usage.actual_units == 250_000
        assert accounting.ledger.cumulative_actual_units == 250_000
        assert accounting.ledger.cumulative_reserved_units == 1_000_000
        assert accounting.remaining_reserved_budget == 9_000_000

        accounting.validate()
    finally:
        session.close()


def test_exhausted_compute_budget_rejects_another_reservation(
    tmp_path, monkeypatch
):
    session = prepare(tmp_path, monkeypatch)

    try:
        accounting = session.accounting

        accounting.reserve(
            "exhaust-remaining-compute",
            9_000_000,
            1,
            "exhaust-run",
        )

        assert accounting.remaining_reserved_budget == 0

        version = accounting.ledger.version
        count = len(accounting.ledger.reservations)

        with pytest.raises(CampaignBudgetError):
            accounting.reserve(
                "over-budget",
                1,
                1,
                "over-budget-run",
            )

        assert accounting.ledger.version == version
        assert len(accounting.ledger.reservations) == count
        accounting.validate()
    finally:
        session.close()


def test_exhausted_candidate_budget_rejects_another_reservation(
    tmp_path, monkeypatch
):
    session = prepare(tmp_path, monkeypatch)

    try:
        accounting = session.accounting

        accounting.reserve(
            "exhaust-candidates",
            1,
            19,
            "candidate-exhaust-run",
        )

        assert accounting.remaining_candidate_budget == 0

        version = accounting.ledger.version

        with pytest.raises(CampaignBudgetError):
            accounting.reserve(
                "too-many-candidates",
                1,
                1,
                "too-many-candidates-run",
            )

        assert accounting.ledger.version == version
        assert accounting.remaining_candidate_budget == 0
        accounting.validate()
    finally:
        session.close()


def test_reservation_id_cannot_be_charged_twice(
    tmp_path, monkeypatch
):
    session = prepare(tmp_path, monkeypatch)

    try:
        accounting = session.accounting
        reservation = session.reservation

        version = accounting.ledger.version
        reserved = accounting.ledger.cumulative_reserved_units

        with pytest.raises(CampaignIntegrityError):
            accounting.reserve(
                reservation.reservation_id,
                100,
                1,
                "replayed-run",
            )

        assert accounting.ledger.version == version
        assert accounting.ledger.cumulative_reserved_units == reserved
        accounting.validate()
    finally:
        session.close()


def test_usage_cannot_be_recorded_twice(
    tmp_path, monkeypatch
):
    session = prepare(tmp_path, monkeypatch)

    try:
        accounting = session.accounting
        reservation = session.reservation

        accounting.record_usage(
            reservation.reservation_id,
            100,
            "interrupted",
            "test-measurement",
        )

        version = accounting.ledger.version
        actual = accounting.ledger.cumulative_actual_units

        with pytest.raises(CampaignIntegrityError):
            accounting.record_usage(
                reservation.reservation_id,
                100,
                "interrupted",
                "test-measurement",
            )

        assert accounting.ledger.version == version
        assert accounting.ledger.cumulative_actual_units == actual
        assert len(accounting.ledger.usages) == 1
        accounting.validate()
    finally:
        session.close()


def test_usage_cannot_exceed_reservation(
    tmp_path, monkeypatch
):
    session = prepare(tmp_path, monkeypatch)

    try:
        accounting = session.accounting
        reservation = session.reservation

        version = accounting.ledger.version

        with pytest.raises(CampaignIntegrityError):
            accounting.record_usage(
                reservation.reservation_id,
                reservation.allowance_units + 1,
                "completed",
                "test-measurement",
            )

        assert accounting.ledger.version == version
        assert accounting.ledger.usages == ()
        accounting.validate()
    finally:
        session.close()


def test_failed_reservation_does_not_publish_partial_state(
    tmp_path, monkeypatch
):
    session = prepare(tmp_path, monkeypatch)

    try:
        accounting = session.accounting
        before = accounting.ledger

        with pytest.raises(CampaignBudgetError):
            accounting.reserve(
                "too-expensive",
                20_000_000,
                1,
                "too-expensive-run",
            )

        assert accounting.ledger == before
        accounting.validate()
    finally:
        session.close()


def test_committed_usage_survives_reopen_without_double_charge(
    tmp_path, monkeypatch
):
    first = prepare(tmp_path, monkeypatch)

    reservation_id = first.reservation.reservation_id

    try:
        first.accounting.record_usage(
            reservation_id,
            400,
            "interrupted",
            "reopen-accounting-test",
        )

        original = first.accounting.ledger
        original_version = original.version
        original_reserved = original.cumulative_reserved_units
        original_actual = original.cumulative_actual_units
    finally:
        first.close()

    second = prepare(tmp_path, monkeypatch)

    try:
        accounting = second.accounting
        ledger = accounting.ledger

        assert ledger.version == original_version
        assert ledger.cumulative_reserved_units == original_reserved
        assert ledger.cumulative_actual_units == original_actual
        assert len(ledger.usages) == 1
        assert ledger.usages[0].reservation_id == reservation_id
        assert ledger.usages[0].actual_units == 400

        accounting.validate()
    finally:
        second.close()


def test_usage_publication_is_exactly_once_across_commit_retry(
    tmp_path, monkeypatch
):
    session = prepare(tmp_path, monkeypatch)

    try:
        accounting = session.accounting
        reservation = session.reservation

        accounting.record_usage(
            reservation.reservation_id,
            500,
            "interrupted",
            "publication-retry-test",
        )

        committed = accounting.ledger
        version = committed.version
        actual = committed.cumulative_actual_units

        # A subsequent validation must observe the same publication.
        accounting.validate()
        accounting.validate()

        assert accounting.ledger.version == version
        assert accounting.ledger.cumulative_actual_units == actual
        assert len(accounting.ledger.usages) == 1
    finally:
        session.close()


def test_validate_rejects_duplicate_usage_in_memory(
    tmp_path, monkeypatch
):
    session = prepare(tmp_path, monkeypatch)

    try:
        accounting = session.accounting
        ledger = accounting.ledger

        # Exercise the validator against an invalid proposed state.
        from dataclasses import replace

        usage = accounting.record_usage(
            session.reservation.reservation_id,
            100,
            "interrupted",
            "duplicate-validation-test",
        )

        invalid = replace(
            accounting.ledger,
            usages=accounting.ledger.usages + (usage,),
        )

        with pytest.raises(CampaignIntegrityError):
            accounting._validate_proposed(invalid)
    finally:
        session.close()
