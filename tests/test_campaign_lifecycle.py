
from __future__ import annotations

import multiprocessing
import time

import pytest

from lawless.optimization import campaign_lifecycle as lifecycle
from lawless.optimization.campaign_accounting import (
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


def prepare(tmp_path, monkeypatch, *, run_name="run-a", **overrides):
    monkeypatch.setattr(
        lifecycle,
        "inspect_authorization",
        authorized,
    )
    values = {
        "repo_root": tmp_path,
        "authorization_path": tmp_path / "authorization.json",
        "run_root": tmp_path / run_name,
        "campaign_root": tmp_path / "persistent-campaigns",
        "schedule": RUN_SCHEDULE,
        "candidate_budget": 1,
        "compute_limit_units": 10_000_000,
        "candidate_limit": 20,
        "reservation_allowance_units": 1_000_000,
    }
    values.update(overrides)
    return lifecycle.prepare_campaign_run(**values)


def test_authorization_denial_creates_no_campaign_state(
    tmp_path, monkeypatch
):
    def denied(*args, **kwargs):
        return {
            "decision": "denied",
            "authorized": False,
            "failures": [{"code": "denied", "detail": "not approved"}],
        }

    monkeypatch.setattr(lifecycle, "inspect_authorization", denied)

    campaign_root = tmp_path / "persistent-campaigns"

    with pytest.raises(lifecycle.CampaignAuthorizationError):
        lifecycle.prepare_campaign_run(
            repo_root=tmp_path,
            authorization_path=tmp_path / "approval.json",
            run_root=tmp_path / "run",
            campaign_root=campaign_root,
            schedule=RUN_SCHEDULE,
            candidate_budget=1,
            compute_limit_units=10_000_000,
            candidate_limit=20,
            reservation_allowance_units=1_000_000,
        )

    assert not campaign_root.exists()


def test_campaign_identity_is_deterministic():
    first = lifecycle.derive_campaign_identity(
        manifest_sha256=MANIFEST,
        schedule_sha256=SCHEDULE,
        compute_limit_units=1000,
        candidate_limit=20,
    )
    second = lifecycle.derive_campaign_identity(
        manifest_sha256=MANIFEST,
        schedule_sha256=SCHEDULE,
        compute_limit_units=1000,
        candidate_limit=20,
    )
    assert first == second

    changed = lifecycle.derive_campaign_identity(
        manifest_sha256=MANIFEST,
        schedule_sha256=SCHEDULE,
        compute_limit_units=1001,
        candidate_limit=20,
    )
    assert changed["campaign_id"] != first["campaign_id"]


def test_run_identity_is_bound_to_resolved_run_path(tmp_path):
    first = lifecycle.derive_run_identity(
        "campaign-x", tmp_path / "run-a"
    )
    same = lifecycle.derive_run_identity(
        "campaign-x", tmp_path / "." / "run-a"
    )
    other = lifecycle.derive_run_identity(
        "campaign-x", tmp_path / "run-b"
    )

    assert first == same
    assert first["run_id"] != other["run_id"]
    assert first["reservation_id"] != other["reservation_id"]


def test_durable_genesis_and_reservation_are_created(
    tmp_path, monkeypatch
):
    session = prepare(tmp_path, monkeypatch)
    try:
        assert session.reservation.allowance_units == 1_000_000
        assert session.reservation.candidate_budget == 1
        assert session.accounting.ledger.version == 1
        assert session.accounting.ledger.cumulative_reserved_units == 1_000_000
        assert session.accounting.ledger.cumulative_actual_units == 0
    finally:
        session.close()


def test_resume_reuses_exact_reservation_without_double_charge(
    tmp_path, monkeypatch
):
    first = prepare(tmp_path, monkeypatch)
    first_id = first.reservation.reservation_id
    first.close()

    second = prepare(tmp_path, monkeypatch)
    try:
        assert second.reservation.reservation_id == first_id
        assert len(second.accounting.ledger.reservations) == 1
        assert second.accounting.ledger.cumulative_reserved_units == 1_000_000
    finally:
        second.close()


def test_resume_rejects_changed_reservation_parameters(
    tmp_path, monkeypatch
):
    first = prepare(tmp_path, monkeypatch)
    first.close()

    with pytest.raises(CampaignIntegrityError):
        prepare(
            tmp_path,
            monkeypatch,
            reservation_allowance_units=900_000,
        )


def test_terminal_usage_is_recorded_once_and_reservation_not_refunded(
    tmp_path, monkeypatch
):
    session = prepare(tmp_path, monkeypatch)
    try:
        usage = session.finish("completed", actual_units=250_000)
        repeated = session.finish("completed", actual_units=999_999)

        assert repeated == usage
        assert usage.actual_units == 250_000
        assert usage.terminal_status == "completed"
        assert usage.measurement_source == "explicit-unit-input"
        assert session.accounting.ledger.cumulative_reserved_units == 1_000_000
        assert session.accounting.ledger.cumulative_actual_units == 250_000
        assert len(session.accounting.ledger.usages) == 1
    finally:
        session.close()


@pytest.mark.parametrize(
    "status",
    ["completed", "interrupted", "timed_out", "failed"],
)
def test_all_terminal_statuses_are_supported(
    tmp_path, monkeypatch, status
):
    session = prepare(tmp_path, monkeypatch)
    try:
        usage = session.finish(status, actual_units=0)
        assert usage.terminal_status == status
    finally:
        session.close()


def test_invalid_terminal_status_is_rejected(tmp_path, monkeypatch):
    session = prepare(tmp_path, monkeypatch)
    try:
        with pytest.raises(ValueError):
            session.finish("running", actual_units=1)
        assert not session.already_terminal
    finally:
        session.close()


def test_usage_over_allowance_is_capped_and_flagged(tmp_path, monkeypatch):
    session = prepare(tmp_path, monkeypatch)
    try:
        allowance = session.reservation.allowance_units
        measured = allowance + 1
        usage = session.finish("failed", actual_units=measured)
        assert usage.actual_units == allowance
        assert usage.terminal_status == "failed"
        assert usage.measurement_source.endswith(
            ":overrun:measured_units=" + str(measured)
        )
        ledger = session.accounting.ledger
        assert ledger.cumulative_actual_units == allowance
        assert ledger.cumulative_reserved_units == 1_000_000
        assert len(ledger.usages) == 1
    finally:
        session.close()


def test_terminal_resume_does_not_create_second_usage(
    tmp_path, monkeypatch
):
    first = prepare(tmp_path, monkeypatch)
    first.finish("interrupted", actual_units=100)
    first.close()

    second = prepare(tmp_path, monkeypatch)
    try:
        assert second.already_terminal
        assert second.existing_usage.terminal_status == "interrupted"
        assert len(second.accounting.ledger.usages) == 1
    finally:
        second.close()


def test_same_run_concurrent_lock_is_rejected(
    tmp_path, monkeypatch
):
    first = prepare(tmp_path, monkeypatch)
    try:
        with pytest.raises(lifecycle.CampaignRunLocked):
            prepare(tmp_path, monkeypatch)
    finally:
        first.close()

    # The lock is released on close and can be reacquired.
    second = prepare(tmp_path, monkeypatch)
    second.close()


def test_campaign_storage_must_be_outside_run_root(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        lifecycle,
        "inspect_authorization",
        authorized,
    )
    run_root = tmp_path / "run"
    campaign_root = run_root / "campaigns"

    with pytest.raises(lifecycle.CampaignLifecycleError):
        lifecycle.prepare_campaign_run(
            repo_root=tmp_path,
            authorization_path=tmp_path / "approval.json",
            run_root=run_root,
            campaign_root=campaign_root,
            schedule=RUN_SCHEDULE,
            candidate_budget=1,
            compute_limit_units=10_000_000,
            candidate_limit=20,
            reservation_allowance_units=1_000_000,
        )


def test_elapsed_usage_uses_monotonic_clock(
    tmp_path, monkeypatch
):
    session = prepare(tmp_path, monkeypatch)
    try:
        time.sleep(0.002)
        units = session.elapsed_units()
        assert isinstance(units, int)
        assert units > 0
    finally:
        session.close()


def test_closed_session_cannot_record_usage(
    tmp_path, monkeypatch
):
    session = prepare(tmp_path, monkeypatch)
    session.close()

    with pytest.raises(lifecycle.CampaignLifecycleError):
        session.finish("completed", actual_units=0)


def test_reopen_reconciles_committed_anchor_after_local_ledger_loss(
    tmp_path, monkeypatch
):
    first = prepare(tmp_path, monkeypatch)
    ledger_path = first.accounting.path
    first.finish("completed", actual_units=100)
    first.close()

    ledger_path.unlink()

    second = prepare(tmp_path, monkeypatch)
    try:
        assert second.already_terminal
        assert second.accounting.ledger.cumulative_reserved_units == 1_000_000
        assert second.accounting.ledger.cumulative_actual_units == 100
        assert ledger_path.exists()
    finally:
        second.close()


def test_same_run_lock_survives_campaign_identity_change(
    tmp_path, monkeypatch
):
    first = prepare(tmp_path, monkeypatch)
    try:
        changed_schedule = {
            **RUN_SCHEDULE,
            "sigma": 0.2,
        }
        with pytest.raises(lifecycle.CampaignRunLocked):
            prepare(
                tmp_path,
                monkeypatch,
                schedule=changed_schedule,
            )
    finally:
        first.close()


import hashlib


def _evidence_for(run_root, name="evidence.json", content=b'{"ok":true}'):
    path = run_root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)

    return {
        "files": [{
            "path": name,
            "sha256": hashlib.sha256(content).hexdigest(),
        }]
    }


def test_completed_finalization_commits_verified_evidence(
    tmp_path, monkeypatch
):
    session = prepare(tmp_path, monkeypatch)

    try:
        run_root = tmp_path / "run-a"
        manifest = _evidence_for(run_root)

        session.prepare_finalization(
            "completed",
            evidence_manifest=manifest,
            actual_units=100,
        )

        assert session.existing_usage is None

        usage = session.commit_finalization()

        assert usage.terminal_status == "completed"
        assert usage.actual_units == 100
        assert session.existing_usage == usage
        assert session._finalization_descriptor["evidence_receipt"]
    finally:
        session.close()


def test_completed_finalization_rejects_changed_evidence(
    tmp_path, monkeypatch
):
    session = prepare(tmp_path, monkeypatch)

    try:
        run_root = tmp_path / "run-a"
        manifest = _evidence_for(run_root)

        session.prepare_finalization(
            "completed",
            evidence_manifest=manifest,
            actual_units=100,
        )

        (run_root / "evidence.json").write_bytes(b'{"ok":false}')

        with pytest.raises(
            lifecycle.CampaignLifecycleError,
            match="digest mismatch",
        ):
            session.commit_finalization()

        assert session.existing_usage is None
    finally:
        session.close()


def test_completed_finalization_rejects_missing_evidence(
    tmp_path, monkeypatch
):
    session = prepare(tmp_path, monkeypatch)

    try:
        run_root = tmp_path / "run-a"
        manifest = _evidence_for(run_root)

        (run_root / "evidence.json").unlink()

        with pytest.raises(lifecycle.CampaignLifecycleError):
            session.prepare_finalization(
                "completed",
                evidence_manifest=manifest,
                actual_units=100,
            )

        assert session.existing_usage is None
    finally:
        session.close()


def test_interrupted_finalization_commits_usage_without_receipt(
    tmp_path, monkeypatch
):
    session = prepare(tmp_path, monkeypatch)

    try:
        session.prepare_finalization(
            "interrupted",
            actual_units=50,
        )

        usage = session.commit_finalization()

        assert usage.terminal_status == "interrupted"
        assert usage.actual_units == 50
        assert session._finalization_descriptor[
            "evidence_receipt"
        ] is None
    finally:
        session.close()


def test_non_completed_finalization_rejects_production_evidence(
    tmp_path, monkeypatch
):
    session = prepare(tmp_path, monkeypatch)

    try:
        manifest = _evidence_for(tmp_path / "run-a")

        with pytest.raises(lifecycle.CampaignLifecycleError):
            session.prepare_finalization(
                "failed",
                evidence_manifest=manifest,
                actual_units=50,
            )

        assert session.existing_usage is None
    finally:
        session.close()


def test_pending_finalization_rolls_forward_after_reopen(
    tmp_path, monkeypatch
):
    first = prepare(tmp_path, monkeypatch)

    run_root = tmp_path / "run-a"
    manifest = _evidence_for(run_root)

    first.prepare_finalization(
        "completed",
        evidence_manifest=manifest,
        actual_units=100,
    )

    # Simulate process loss after durable preparation, before head swap.
    first.close()

    second = prepare(tmp_path, monkeypatch)

    try:
        second.prepare_finalization(
            "completed",
            evidence_manifest=manifest,
            actual_units=999,
        )

        # Recovery must use the exact original prepared operation,
        # not the newly supplied elapsed measurement.
        usage = second.commit_finalization()

        assert usage.terminal_status == "completed"
        assert usage.actual_units == 100
        assert second.existing_usage == usage
    finally:
        second.close()


def test_pending_finalization_rejects_different_intent(
    tmp_path, monkeypatch
):
    first = prepare(tmp_path, monkeypatch)

    run_root = tmp_path / "run-a"
    manifest = _evidence_for(run_root)

    first.prepare_finalization(
        "completed",
        evidence_manifest=manifest,
        actual_units=100,
    )
    first.close()

    second = prepare(tmp_path, monkeypatch)

    try:
        with pytest.raises(CampaignIntegrityError):
            second.prepare_finalization(
                "interrupted",
                actual_units=100,
            )

        assert second.existing_usage is None
    finally:
        second.close()


def test_committed_finalization_recovers_without_reexecution(
    tmp_path, monkeypatch
):
    first = prepare(tmp_path, monkeypatch)

    run_root = tmp_path / "run-a"
    manifest = _evidence_for(run_root)

    first.prepare_finalization(
        "completed",
        evidence_manifest=manifest,
        actual_units=100,
    )

    original_usage = first.commit_finalization()
    first.close()

    second = prepare(tmp_path, monkeypatch)

    try:
        assert second.already_terminal
        assert second.existing_usage == original_usage
        assert second._finalization_usage == original_usage

        # The exact same intent is an idempotent retry.
        result = second.prepare_finalization(
            "completed",
            evidence_manifest=manifest,
            actual_units=999,
        )

        assert result == original_usage
        assert second.commit_finalization() == original_usage
    finally:
        second.close()


def test_committed_finalization_rejects_conflicting_intent(
    tmp_path, monkeypatch
):
    first = prepare(tmp_path, monkeypatch)

    run_root = tmp_path / "run-a"
    manifest = _evidence_for(run_root)

    first.prepare_finalization(
        "completed",
        evidence_manifest=manifest,
        actual_units=100,
    )
    first.commit_finalization()
    first.close()

    second = prepare(tmp_path, monkeypatch)

    try:
        with pytest.raises(CampaignIntegrityError):
            second.prepare_finalization(
                "interrupted",
                actual_units=100,
            )
    finally:
        second.close()


def test_finalization_manifest_path_traversal_fails_closed(
    tmp_path, monkeypatch
):
    session = prepare(tmp_path, monkeypatch)

    try:
        outside = tmp_path / "outside.json"
        outside.write_bytes(b"outside")

        manifest = {
            "files": [{
                "path": "../outside.json",
                "sha256": hashlib.sha256(
                    b"outside"
                ).hexdigest(),
            }]
        }

        with pytest.raises(lifecycle.CampaignLifecycleError):
            session.prepare_finalization(
                "completed",
                evidence_manifest=manifest,
                actual_units=100,
            )
    finally:
        session.close()


def test_orphan_finalization_marker_is_discarded_and_run_can_finish(
    tmp_path, monkeypatch
):
    from lawless.optimization.durable_campaign_anchor import (
        DurableCampaignAnchor,
    )

    session = prepare(tmp_path, monkeypatch)
    original_append = DurableCampaignAnchor._append_journal

    def interrupt_finalization(self, *args, **kwargs):
        raise KeyboardInterrupt("simulated crash before journal append")

    monkeypatch.setattr(
        DurableCampaignAnchor,
        "_append_journal",
        interrupt_finalization,
    )

    try:
        with pytest.raises(KeyboardInterrupt):
            session.prepare_finalization("failed", actual_units=250_000)
        assert session.accounting.anchor.pending_path.exists()
    finally:
        monkeypatch.setattr(
            DurableCampaignAnchor,
            "_append_journal",
            original_append,
        )
        session.close()

    reopened = prepare(tmp_path, monkeypatch)
    try:
        assert reopened.accounting is not None
        assert reopened.accounting.anchor is not None
        assert not reopened.accounting.anchor.pending_path.exists()
        reopened.finish("failed", actual_units=250_000)
        ledger = reopened.accounting.ledger
        assert len(ledger.usages) == 1
        assert ledger.usages[0].actual_units == 250_000
        assert ledger.cumulative_actual_units == 250_000
        assert ledger.cumulative_reserved_units == 1_000_000
        assert not reopened.accounting.anchor.pending_path.exists()
    finally:
        reopened.close()


def test_reopened_session_charges_the_abandoned_session(tmp_path, monkeypatch):
    monkeypatch.setattr(lifecycle, "inspect_authorization", authorized)
    clock = {"now": 1_000_000.0}
    monkeypatch.setattr(lifecycle.time, "time", lambda: clock["now"])

    session = prepare(tmp_path, monkeypatch, run_name="run-a")
    clock["now"] += 5.0
    session.close()

    reopened = prepare(tmp_path, monkeypatch, run_name="run-a")
    usage = reopened.finish("completed")
    reopened.close()

    assert usage.actual_units == reopened.reservation.allowance_units
    assert "overrun" in usage.measurement_source
    assert "carried_units=5000000" in usage.measurement_source


def test_carried_units_accumulate_across_repeated_crashes(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(lifecycle, "inspect_authorization", authorized)
    clock = {"now": 2_000_000.0}
    monkeypatch.setattr(lifecycle.time, "time", lambda: clock["now"])

    first = prepare(
        tmp_path,
        monkeypatch,
        run_name="run-a",
        reservation_allowance_units=10_000_000,
    )
    clock["now"] += 1.0
    first.close()

    second = prepare(
        tmp_path,
        monkeypatch,
        run_name="run-a",
        reservation_allowance_units=10_000_000,
    )
    clock["now"] += 2.0
    second.close()

    third = prepare(
        tmp_path,
        monkeypatch,
        run_name="run-a",
        reservation_allowance_units=10_000_000,
    )
    usage = third.finish("completed")
    third.close()

    assert 3_000_000 <= usage.actual_units < 3_100_000
    assert "carried_units=3000000" in usage.measurement_source
    assert "overrun" not in usage.measurement_source


def test_clean_session_leaves_no_session_record(tmp_path, monkeypatch):
    session = prepare(tmp_path, monkeypatch, run_name="run-a")
    usage = session.finish("completed")
    session.close()

    assert "carried_units" not in usage.measurement_source
    assert list(
        (tmp_path / "persistent-campaigns").rglob("session-starts/*.json")
    ) == []
