from __future__ import annotations

import hashlib

import pytest

from lawless.optimization import campaign_lifecycle as lifecycle
from lawless.optimization.campaign_accounting import CampaignIntegrityError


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


class SimulatedProcessDeath(BaseException):
    """Bypass ordinary Exception recovery to simulate process termination."""


def authorized(*args, **kwargs):
    return {
        "decision": "authorized",
        "authorized": True,
        "failures": [],
    }


def prepare(tmp_path, monkeypatch, *, run_name="run-a"):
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


def evidence_for(run_root):
    content = b'{"qualification":"valid"}'
    path = run_root / "evidence.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)

    return {
        "files": [{
            "path": "evidence.json",
            "sha256": hashlib.sha256(content).hexdigest(),
        }]
    }


def prepare_interrupted(session, units=100):
    session.prepare_finalization(
        "interrupted",
        actual_units=units,
    )


def test_crash_before_head_replacement_recovers_pending_operation(
    tmp_path, monkeypatch
):
    first = prepare(tmp_path, monkeypatch)

    try:
        prepare_interrupted(first, 100)

        anchor = first.accounting.anchor
        original_write_head = anchor._write_head

        def crash_before_write(head):
            raise SimulatedProcessDeath()

        monkeypatch.setattr(
            anchor,
            "_write_head",
            crash_before_write,
        )

        with pytest.raises(SimulatedProcessDeath):
            first.commit_finalization()

        # The durable commit point was not crossed.
        monkeypatch.setattr(
            anchor,
            "_write_head",
            original_write_head,
        )
    finally:
        first.close()

    second = prepare(tmp_path, monkeypatch)

    try:
        assert second.existing_usage is None

        # Recovery must complete the exact prepared operation.
        second.prepare_finalization(
            "interrupted",
            actual_units=999,
        )
        usage = second.commit_finalization()

        assert usage.terminal_status == "interrupted"
        assert usage.actual_units == 100
        assert len(second.accounting.ledger.usages) == 1
        assert second.accounting.ledger.cumulative_actual_units == 100
    finally:
        second.close()


def test_crash_immediately_after_head_replacement_recovers_commit(
    tmp_path, monkeypatch
):
    first = prepare(tmp_path, monkeypatch)

    try:
        prepare_interrupted(first, 125)

        anchor = first.accounting.anchor
        original_write_head = anchor._write_head
        calls = {"count": 0}

        def write_then_crash(head):
            original_write_head(head)
            calls["count"] += 1
            raise SimulatedProcessDeath()

        monkeypatch.setattr(
            anchor,
            "_write_head",
            write_then_crash,
        )

        with pytest.raises(SimulatedProcessDeath):
            first.commit_finalization()

        assert calls["count"] == 1
    finally:
        first.close()

    # Reopening must recognize the advanced head as the commit point.
    second = prepare(tmp_path, monkeypatch)

    try:
        assert second.already_terminal
        assert second.existing_usage is not None
        assert second.existing_usage.actual_units == 125
        assert second.existing_usage.terminal_status == "interrupted"
        assert len(second.accounting.ledger.usages) == 1

        assert second.commit_finalization() == second.existing_usage
    finally:
        second.close()


def test_crash_after_ledger_publication_before_marker_cleanup(
    tmp_path, monkeypatch
):
    first = prepare(tmp_path, monkeypatch)

    try:
        prepare_interrupted(first, 150)

        anchor = first.accounting.anchor
        original_cleanup = anchor._cleanup_pending_marker

        def cleanup_then_crash():
            original_cleanup()
            raise SimulatedProcessDeath()

        monkeypatch.setattr(
            anchor,
            "_cleanup_pending_marker",
            cleanup_then_crash,
        )

        with pytest.raises(SimulatedProcessDeath):
            first.commit_finalization()
    finally:
        first.close()

    second = prepare(tmp_path, monkeypatch)

    try:
        assert second.already_terminal
        assert second.existing_usage.actual_units == 150
        assert len(second.accounting.ledger.usages) == 1

        assert second.commit_finalization() == second.existing_usage
    finally:
        second.close()


def test_prepare_journal_append_crash_never_advances_committed_head(
    tmp_path, monkeypatch
):
    first = prepare(tmp_path, monkeypatch)

    try:
        anchor = first.accounting.anchor
        initial_version = first.accounting.ledger.version

        def crash_before_journal_append(entry):
            raise SimulatedProcessDeath()

        monkeypatch.setattr(
            anchor,
            "_append_journal",
            crash_before_journal_append,
        )

        with pytest.raises(SimulatedProcessDeath):
            prepare_interrupted(first, 175)

        # Inspect the actual durable head, not a mocked representation.
        head = anchor._read_head()

        assert head["record"]["version"] == initial_version
    finally:
        first.close()

    # An orphan marker must never be mistaken for a committed operation.
    # The lifecycle discards a marker whose operation never reached the
    # journal, so the campaign stays open rather than wedging. The head,
    # the journal and the ledger must be untouched: recovery may never
    # invent usage.
    reopened = prepare(tmp_path, monkeypatch)

    try:
        assert reopened.accounting is not None
        assert reopened.accounting.anchor is not None
        assert not reopened.accounting.anchor.pending_path.exists()
        assert reopened.accounting.ledger.version == initial_version
        assert reopened.accounting.ledger.usages == ()
        assert reopened.accounting.ledger.cumulative_actual_units == 0
        assert (
            reopened.accounting.ledger.cumulative_reserved_units
            == 1_000_000
        )

        reopened.finish("interrupted", actual_units=175)

        ledger = reopened.accounting.ledger
        assert len(ledger.usages) == 1
        assert ledger.usages[0].actual_units == 175
        assert ledger.cumulative_actual_units == 175
        assert ledger.cumulative_reserved_units == 1_000_000
    finally:
        reopened.close()


def test_commit_retry_does_not_duplicate_accounting(tmp_path, monkeypatch):
    session = prepare(tmp_path, monkeypatch)
    v0 = session.accounting.ledger.version

    prepare_interrupted(session, units=200)
    first = session.commit_finalization()
    second = session.commit_finalization()

    assert second == first
    assert session.accounting.ledger.version == v0 + 1
    assert len(session.accounting.ledger.usages) == 1
    assert session.accounting.ledger.usages[0].actual_units == 200


def test_recovery_is_idempotent_across_multiple_reopens(
    tmp_path, monkeypatch
):
    first = prepare(tmp_path, monkeypatch)

    try:
        prepare_interrupted(first, 225)
        first.close()

        second = prepare(tmp_path, monkeypatch)

        try:
            second.prepare_finalization(
                "interrupted",
                actual_units=999,
            )
            usage = second.commit_finalization()
            assert usage.actual_units == 225
        finally:
            second.close()

        third = prepare(tmp_path, monkeypatch)

        try:
            assert third.already_terminal
            assert third.existing_usage.actual_units == 225
            assert len(third.accounting.ledger.usages) == 1
            assert third.commit_finalization() == usage
        finally:
            third.close()
    finally:
        if not first._closed:
            first.close()


def test_committed_completed_evidence_is_reverified_on_retry(
    tmp_path, monkeypatch
):
    first = prepare(tmp_path, monkeypatch)

    try:
        manifest = evidence_for(tmp_path / "run-a")

        first.prepare_finalization(
            "completed",
            evidence_manifest=manifest,
            actual_units=250,
        )

        usage = first.commit_finalization()
        assert usage.actual_units == 250
    finally:
        first.close()

    second = prepare(tmp_path, monkeypatch)

    try:
        assert second.already_terminal

        # Evidence corruption must not permit a successful retry.
        (tmp_path / "run-a" / "evidence.json").write_bytes(
            b'{"qualification":"tampered"}'
        )

        with pytest.raises(lifecycle.CampaignLifecycleError):
            second.prepare_finalization(
                "completed",
                evidence_manifest=manifest,
                actual_units=999,
            )

        # The original committed accounting must remain unchanged.
        assert second.existing_usage.actual_units == 250
        assert len(second.accounting.ledger.usages) == 1
    finally:
        second.close()


def test_pending_completed_finalization_rejects_evidence_tampering(
    tmp_path, monkeypatch
):
    first = prepare(tmp_path, monkeypatch)

    manifest = evidence_for(tmp_path / "run-a")

    try:
        first.prepare_finalization(
            "completed",
            evidence_manifest=manifest,
            actual_units=275,
        )
    finally:
        first.close()

    (tmp_path / "run-a" / "evidence.json").write_bytes(
        b'{"qualification":"tampered"}'
    )

    with pytest.raises(Exception):
        prepare(tmp_path, monkeypatch)


def test_pending_operation_rejects_conflicting_terminal_intent(
    tmp_path, monkeypatch
):
    first = prepare(tmp_path, monkeypatch)

    try:
        prepare_interrupted(first, 300)
    finally:
        first.close()

    second = prepare(tmp_path, monkeypatch)

    try:
        with pytest.raises(CampaignIntegrityError):
            second.prepare_finalization(
                "failed",
                actual_units=300,
            )

        assert second.existing_usage is None
    finally:
        second.close()


def test_committed_finalization_rejects_conflicting_retry(
    tmp_path, monkeypatch
):
    first = prepare(tmp_path, monkeypatch)

    try:
        prepare_interrupted(first, 325)
        original_usage = first.commit_finalization()
    finally:
        first.close()

    second = prepare(tmp_path, monkeypatch)

    try:
        with pytest.raises(CampaignIntegrityError):
            second.prepare_finalization(
                "failed",
                actual_units=325,
            )

        assert second.existing_usage == original_usage
        assert len(second.accounting.ledger.usages) == 1
    finally:
        second.close()
