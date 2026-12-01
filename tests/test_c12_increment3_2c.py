from __future__ import annotations

import json

import pytest

from lawless.optimization.campaign_accounting import (
    CampaignAccounting,
    CampaignAnchorError,
)
from lawless.optimization.durable_campaign_anchor import (
    DurableAnchorError,
    DurableCampaignAnchor,
    PendingOperationError,
    canonical,
    record_hash,
    sha256_bytes,
)

import multiprocessing

from lawless.optimization.campaign_accounting import (
    CampaignBudgetError,
    CampaignIntegrityError,
)


MANIFEST = "a" * 64
SCHEDULE = "b" * 64
CAMPAIGN = "c12-2c-test"
LIMIT = 10_000_000
CANDIDATE_LIMIT = 100


def anchor_for(path):
    return DurableCampaignAnchor(
        path,
        CAMPAIGN,
        MANIFEST,
        SCHEDULE,
        LIMIT,
        CANDIDATE_LIMIT,
    )


def create_accounting(tmp_path):
    anchor = anchor_for(tmp_path / "anchor")
    anchor.initialize(make_genesis())

    accounting = CampaignAccounting(
        ledger_path=tmp_path / "local" / "ledger.json",
        anchor=anchor,
        campaign_id=CAMPAIGN,
        manifest_sha256=MANIFEST,
        schedule_sha256=SCHEDULE,
        compute_limit_units=LIMIT,
        candidate_limit=CANDIDATE_LIMIT,
        create=False,
    )
    return accounting, anchor


def create_accounting_for_existing(tmp_path):
    anchor = anchor_for(tmp_path / "anchor")

    accounting = CampaignAccounting(
        ledger_path=tmp_path / "local" / "ledger.json",
        anchor=anchor,
        campaign_id=CAMPAIGN,
        manifest_sha256=MANIFEST,
        schedule_sha256=SCHEDULE,
        compute_limit_units=LIMIT,
        candidate_limit=CANDIDATE_LIMIT,
        create=False,
    )
    return accounting, anchor


def make_successor(anchor, reserved=5, candidates=1):
    current = anchor.read_committed_allow_pending(CAMPAIGN)
    new = {
        "campaign_id": CAMPAIGN,
        "manifest_sha256": MANIFEST,
        "schedule_sha256": SCHEDULE,
        "compute_limit_units": LIMIT,
        "candidate_limit": CANDIDATE_LIMIT,
        "version": 1,
        "cumulative_reserved_units": reserved,
        "cumulative_actual_units": 0,
        "cumulative_candidates": candidates,
        "reservations": [],
        "usages": [],
        "previous_hash": None,
    }
    digest = sha256_bytes(canonical(new))
    proposed = {
        "campaign_id": CAMPAIGN,
        "version": 1,
        "ledger_sha256": digest,
        "previous_anchor_sha256": record_hash(current),
        "cumulative_reserved_units": reserved,
        "cumulative_actual_units": 0,
        "cumulative_candidates": candidates,
    }
    return proposed, new


def test_2c_marker_binds_pending_journal_entry(tmp_path):
    a = anchor_for(tmp_path)
    a.initialize(make_genesis())
    proposed, new = make_successor(a)

    a.prepare_operation("marker-bind", proposed, new)

    marker = json.loads(a.pending_path.read_bytes())
    entry = a._read_journal()[-1]

    for field in (
        "schema_version",
        "campaign_id",
        "operation_id",
        "operation_hash",
        "record",
        "snapshot_sha256",
        "previous_journal_hash",
        "entry_hash",
    ):
        assert marker[field] == entry[field]


def make_genesis():
    return {
        "campaign_id": CAMPAIGN,
        "manifest_sha256": MANIFEST,
        "schedule_sha256": SCHEDULE,
        "compute_limit_units": LIMIT,
        "candidate_limit": CANDIDATE_LIMIT,
        "version": 0,
        "cumulative_reserved_units": 0,
        "cumulative_actual_units": 0,
        "cumulative_candidates": 0,
        "reservations": [],
        "usages": [],
        "previous_hash": None,
    }


def test_2c_marker_only_state_fails_closed(tmp_path):
    a = anchor_for(tmp_path)
    a.initialize(make_genesis())
    proposed, new = make_successor(a)

    a.prepare_operation("marker-only", proposed, new)
    lines = a.journal_path.read_bytes().splitlines(keepends=True)
    a.journal_path.write_bytes(b"".join(lines[:-1]))

    fresh = anchor_for(tmp_path)

    for method in (
        "read",
        "read_committed_allow_pending",
        "reconcile_committed_head",
    ):
        with pytest.raises(DurableAnchorError):
            if method == "reconcile_committed_head":
                getattr(fresh, method)()
            else:
                getattr(fresh, method)(CAMPAIGN)


def test_2c_journal_only_pending_fails_closed(tmp_path):
    a = anchor_for(tmp_path)
    a.initialize(make_genesis())
    proposed, new = make_successor(a)

    a.prepare_operation("journal-only", proposed, new)
    a.pending_path.unlink()

    fresh = anchor_for(tmp_path)

    with pytest.raises((DurableAnchorError, PendingOperationError)):
        fresh.read(CAMPAIGN)

    with pytest.raises((DurableAnchorError, PendingOperationError)):
        fresh.read_committed_allow_pending(CAMPAIGN)


def test_2c_stale_matching_marker_cleanup_only(tmp_path):
    a = anchor_for(tmp_path)
    a.initialize(make_genesis())
    proposed, new = make_successor(a)

    a.prepare_operation("stale-marker", proposed, new)
    marker_bytes = a.pending_path.read_bytes()

    a.complete_prepared_operation("stale-marker", 0, proposed, new)
    committed_head = a._read_head()

    a.pending_path.write_bytes(marker_bytes)

    fresh = anchor_for(tmp_path)
    result = fresh.read(CAMPAIGN)

    assert result["version"] == 1
    assert result["cumulative_reserved_units"] == 5
    assert fresh._read_head() == committed_head
    assert not fresh.pending_path.exists()


def test_2c_cleanup_failure_does_not_undo_commit(tmp_path):
    a = anchor_for(tmp_path)
    a.initialize(make_genesis())
    proposed, new = make_successor(a)

    a.prepare_operation("cleanup-failure", proposed, new)

    def fail_cleanup():
        raise OSError("injected cleanup failure")

    a._cleanup_pending_marker = fail_cleanup

    result = a.complete_prepared_operation(
        "cleanup-failure", 0, proposed, new
    )

    assert result["version"] == 1
    assert a._read_head()["record"]["version"] == 1
    assert a.pending_path.exists()

    fresh = anchor_for(tmp_path)
    recovered = fresh.read(CAMPAIGN)

    assert recovered["version"] == 1
    assert recovered["cumulative_reserved_units"] == 5
    assert not fresh.pending_path.exists()


def test_2c_prepare_failure_without_pending_does_not_commit(
    tmp_path, monkeypatch
):
    accounting, anchor = create_accounting(tmp_path)
    original_prepare = anchor.prepare_operation

    def fail_before_persistence(*args, **kwargs):
        raise DurableAnchorError("injected pre-persistence failure")

    monkeypatch.setattr(
        anchor, "prepare_operation", fail_before_persistence
    )

    with pytest.raises(CampaignAnchorError):
        accounting.reserve("r1", 300, 4, "run1")

    assert anchor._read_head()["record"]["version"] == 0
    assert anchor._read_head()["record"]["cumulative_reserved_units"] == 0
    assert accounting.ledger.version == 0
    assert accounting.ledger.cumulative_reserved_units == 0

    monkeypatch.setattr(anchor, "prepare_operation", original_prepare)

    accounting.reserve("r1", 300, 4, "run1")
    assert accounting.ledger.version == 1
    assert accounting.ledger.cumulative_reserved_units == 300


def test_2c_prepare_raises_after_persist_exact_successor_recovered(
    tmp_path, monkeypatch
):
    accounting, anchor = create_accounting(tmp_path)
    original_prepare = anchor.prepare_operation

    def persist_then_raise(*args, **kwargs):
        original_prepare(*args, **kwargs)
        raise OSError("injected post-persistence failure")

    monkeypatch.setattr(
        anchor, "prepare_operation", persist_then_raise
    )

    result = accounting.reserve("r1", 300, 4, "run1")

    assert result.allowance_units == 300
    assert anchor._read_head()["record"]["version"] == 1
    assert anchor._read_head()["record"]["cumulative_reserved_units"] == 300
    assert accounting.ledger.version == 1
    assert accounting.ledger.cumulative_reserved_units == 300


def test_2c_prepare_failure_and_rejected_completion_fail_closed(
    tmp_path, monkeypatch
):
    accounting, anchor = create_accounting(tmp_path)

    def fail_prepare(*args, **kwargs):
        raise DurableAnchorError("injected prepare rejection")

    monkeypatch.setattr(anchor, "prepare_operation", fail_prepare)

    with pytest.raises(CampaignAnchorError):
        accounting.reserve("r1", 300, 4, "run1")

    assert anchor._read_head()["record"]["version"] == 0
    assert accounting.ledger.version == 0
    assert accounting.ledger.cumulative_reserved_units == 0


def test_2c_prepare_retry_does_not_accept_conflicting_pending(
    tmp_path, monkeypatch
):
    accounting, anchor = create_accounting(tmp_path)
    original_prepare = anchor.prepare_operation

    def conflicting_prepare(*args, **kwargs):
        original_prepare(*args, **kwargs)

        # A conflict is deliberately introduced by rejecting completion
        # of the operation that accounting is attempting to commit.
        raise DurableAnchorError("injected preparation failure")

    monkeypatch.setattr(
        anchor, "prepare_operation", conflicting_prepare
    )

    original_complete = anchor.complete_prepared_operation

    def reject_completion(*args, **kwargs):
        raise DurableAnchorError("injected identity-bound rejection")

    monkeypatch.setattr(
        anchor, "complete_prepared_operation", reject_completion
    )

    with pytest.raises(CampaignAnchorError):
        accounting.reserve("r1", 300, 4, "run1")

    assert anchor._read_head()["record"]["version"] == 0
    assert accounting.ledger.version == 0
    assert accounting.ledger.cumulative_reserved_units == 0

    # The pending operation is not passively promoted.
    fresh = anchor_for(anchor.directory)
    with pytest.raises(PendingOperationError):
        fresh.read(CAMPAIGN)


def test_2c_durable_reserve_reopen_and_usage_reopen(tmp_path):
    accounting, anchor = create_accounting(tmp_path)

    accounting.reserve("r1", 300, 4, "run1")

    reopened, reopened_anchor = create_accounting_for_existing(tmp_path)

    assert reopened.ledger.version == 1
    assert reopened.ledger.cumulative_reserved_units == 300
    assert reopened.ledger.cumulative_candidates == 4
    assert len(reopened.ledger.reservations) == 1

    reopened.record_usage("r1", 250, "completed", "test-meter")

    reopened_again, _ = create_accounting_for_existing(tmp_path)

    assert reopened_again.ledger.version == 2
    assert reopened_again.ledger.cumulative_actual_units == 250
    assert len(reopened_again.ledger.usages) == 1
    assert reopened_again.ledger.usages[0].reservation_id == "r1"
    assert reopened_again.ledger.usages[0].actual_units == 250


def test_2c_crash_after_head_advancement_reconciles_and_no_double_count(
    tmp_path, monkeypatch
):
    accounting, anchor = create_accounting(tmp_path)

    original_write_local = accounting._write_local

    def fail_local_publication(ledger):
        raise OSError("injected local publication crash")

    monkeypatch.setattr(
        accounting, "_write_local", fail_local_publication
    )

    with pytest.raises(OSError, match="injected local publication crash"):
        accounting.reserve("r1", 300, 4, "run1")

    head = anchor._read_head()

    assert head["record"]["version"] == 1
    assert head["record"]["cumulative_reserved_units"] == 300

    # The durable head is committed, while the local ledger is stale.
    assert accounting.ledger.version == 0

    recovered, fresh_anchor = create_accounting_for_existing(tmp_path)

    assert recovered.ledger.version == 1
    assert recovered.ledger.cumulative_reserved_units == 300
    assert recovered.ledger.cumulative_candidates == 4
    assert len(recovered.ledger.reservations) == 1

    assert fresh_anchor._read_head()["record"]["version"] == 1

    # Recovery is idempotent; reopening again does not double-count.
    recovered_again, _ = create_accounting_for_existing(tmp_path)

    assert recovered_again.ledger.version == 1
    assert recovered_again.ledger.cumulative_reserved_units == 300
    assert recovered_again.ledger.cumulative_candidates == 4
    assert len(recovered_again.ledger.reservations) == 1


def test_2c_pending_refuses_passive_promotion_and_exact_retry_succeeds(
    tmp_path,
):
    a = anchor_for(tmp_path / "anchor")
    a.initialize(make_genesis())

    proposed, new = make_successor(a)

    a.prepare_operation("pending-exact", proposed, new)

    fresh = anchor_for(tmp_path / "anchor")

    with pytest.raises(PendingOperationError):
        fresh.read(CAMPAIGN)

    accepted = fresh.complete_prepared_operation(
        "pending-exact", 0, proposed, new
    )

    assert accepted == proposed
    assert fresh._read_head()["record"]["version"] == 1
    assert not fresh.pending_path.exists()

    reopened = anchor_for(tmp_path / "anchor")

    result = reopened.read(CAMPAIGN)

    assert result["version"] == 1
    assert result["cumulative_reserved_units"] == 5


def test_2c_marker_precedes_journal_append_crash(tmp_path, monkeypatch):
    a = anchor_for(tmp_path / "anchor")
    a.initialize(make_genesis())

    proposed, new = make_successor(a)

    original_append = a._append_journal

    def fail_append(entry):
        raise OSError("injected journal append failure")

    monkeypatch.setattr(a, "_append_journal", fail_append)

    with pytest.raises(OSError, match="injected journal append failure"):
        a.prepare_operation("marker-before-journal", proposed, new)

    assert a.pending_path.exists()

    entries = a._read_journal()
    assert len(entries) == 1
    assert entries[0]["record"]["version"] == 0

    fresh = anchor_for(tmp_path / "anchor")

    with pytest.raises(DurableAnchorError):
        fresh.read(CAMPAIGN)

    monkeypatch.setattr(a, "_append_journal", original_append)


def test_2c_same_operation_id_different_payload_rejected(tmp_path):
    a = anchor_for(tmp_path / "anchor")
    a.initialize(make_genesis())

    proposed, new = make_successor(a)

    a.prepare_operation("same-id", proposed, new)

    conflicting_record = dict(proposed)
    conflicting_record["cumulative_reserved_units"] = 6

    conflicting_ledger = dict(new)
    conflicting_ledger["cumulative_reserved_units"] = 6

    conflicting_digest = sha256_bytes(canonical(conflicting_ledger))
    conflicting_record["ledger_sha256"] = conflicting_digest

    with pytest.raises(DurableAnchorError):
        a.prepare_operation(
            "same-id", conflicting_record, conflicting_ledger
        )


def test_2c_different_operation_rejected_while_pending(tmp_path):
    a = anchor_for(tmp_path / "anchor")
    a.initialize(make_genesis())

    proposed, new = make_successor(a)

    a.prepare_operation("first-operation", proposed, new)

    second_record, second_ledger = make_successor(a)

    with pytest.raises(DurableAnchorError):
        a.prepare_operation(
            "second-operation", second_record, second_ledger
        )

    entries = a._read_journal()

    assert len(entries) == 2
    assert entries[0]["record"]["version"] == 0
    assert entries[1]["operation_id"] == "first-operation"

    marker = json.loads(a.pending_path.read_bytes())
    assert marker["operation_id"] == "first-operation"


def test_2c_durable_compute_and_candidate_budget_rejections(tmp_path):
    compute_root = tmp_path / "compute"
    accounting, anchor = create_accounting(compute_root)

    accounting.reserve("r1", LIMIT, 1, "run1")

    committed_head = anchor._read_head()

    with pytest.raises(CampaignBudgetError):
        accounting.reserve("r2", 1, 1, "run2")

    assert anchor._read_head() == committed_head
    assert accounting.ledger.version == 1
    assert accounting.ledger.cumulative_reserved_units == LIMIT

    candidate_root = tmp_path / "candidate"
    accounting2, anchor2 = create_accounting(candidate_root)

    accounting2.reserve("r1", 1, CANDIDATE_LIMIT, "run1")

    committed_head2 = anchor2._read_head()

    with pytest.raises(CampaignBudgetError):
        accounting2.reserve("r2", 1, 1, "run2")

    assert anchor2._read_head() == committed_head2
    assert accounting2.ledger.version == 1
    assert accounting2.ledger.cumulative_candidates == CANDIDATE_LIMIT


def test_2c_durable_reservation_and_usage_replay_rejected(tmp_path):
    accounting, anchor = create_accounting(tmp_path)

    accounting.reserve("r1", 300, 4, "run1")

    committed_head = anchor._read_head()

    with pytest.raises(CampaignIntegrityError):
        accounting.reserve("r1", 300, 4, "run1")

    assert anchor._read_head() == committed_head
    assert accounting.ledger.version == 1

    accounting.record_usage("r1", 250, "completed", "test-meter")

    committed_head_after_usage = anchor._read_head()

    with pytest.raises(CampaignIntegrityError):
        accounting.record_usage("r1", 250, "completed", "test-meter")

    assert anchor._read_head() == committed_head_after_usage
    assert accounting.ledger.version == 2
    assert len(accounting.ledger.usages) == 1


def test_2c_durable_usage_exceeding_reservation_rejected(tmp_path):
    accounting, anchor = create_accounting(tmp_path)

    accounting.reserve("r1", 300, 4, "run1")

    committed_head = anchor._read_head()

    with pytest.raises(CampaignIntegrityError):
        accounting.record_usage(
            "r1", 301, "completed", "test-meter"
        )

    assert anchor._read_head() == committed_head
    assert accounting.ledger.version == 1
    assert accounting.ledger.cumulative_actual_units == 0
    assert len(accounting.ledger.usages) == 0


def _competing_prepare_worker(
    root,
    operation_id,
    proposed,
    new_ledger,
    barrier,
    result_queue,
):
    try:
        anchor = anchor_for(root)

        barrier.wait(timeout=15)

        anchor.prepare_operation(
            operation_id,
            proposed,
            new_ledger,
        )

        result_queue.put(("accepted", operation_id, None))

    except Exception as exc:
        result_queue.put(
            ("rejected", operation_id, type(exc).__name__)
        )


def test_2c_competing_prepare_processes_one_winner_no_fork(tmp_path):
    a = anchor_for(tmp_path / "anchor")
    a.initialize(make_genesis())

    proposed, new_ledger = make_successor(a)

    # Both independent processes receive the same successor payload,
    # constructed against the same genesis head.
    operation_ids = ("race-a", "race-b")

    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(2)
    result_queue = ctx.Queue()

    processes = [
        ctx.Process(
            target=_competing_prepare_worker,
            args=(
                str(tmp_path / "anchor"),
                operation_id,
                proposed,
                new_ledger,
                barrier,
                result_queue,
            ),
        )
        for operation_id in operation_ids
    ]

    for process in processes:
        process.start()

    for process in processes:
        process.join(timeout=30)

    for process in processes:
        if process.is_alive():
            process.terminate()
            process.join()
            pytest.fail("Competing prepare process timed out")

    assert all(process.exitcode == 0 for process in processes)

    results = [
        result_queue.get(timeout=5)
        for _ in processes
    ]

    accepted = [result for result in results if result[0] == "accepted"]
    rejected = [result for result in results if result[0] == "rejected"]

    assert len(accepted) == 1
    assert len(rejected) == 1

    winning_operation_id = accepted[0][1]
    losing_operation_id = rejected[0][1]

    assert winning_operation_id != losing_operation_id

    # The shared journal has exactly genesis and one pending successor.
    entries = a._read_journal()

    assert len(entries) == 2
    assert entries[0]["record"]["version"] == 0
    assert entries[1]["record"]["version"] == 1
    assert entries[1]["operation_id"] == winning_operation_id
    assert entries[1]["previous_journal_hash"] == entries[0]["entry_hash"]

    marker = json.loads(a.pending_path.read_bytes())

    assert marker["operation_id"] == winning_operation_id
    assert marker["entry_hash"] == entries[1]["entry_hash"]

    head = a._read_head()

    committed, pending = a._validate_chain(entries, head)

    assert committed == entries[0]
    assert len(pending) == 1
    assert pending[0] == entries[1]

    # The head remains at genesis: preparation is not commitment.
    assert head["record"]["version"] == 0
    assert head["record"]["cumulative_reserved_units"] == 0
