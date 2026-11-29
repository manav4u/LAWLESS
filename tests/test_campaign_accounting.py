import json

import pytest

from lawless.optimization.campaign_accounting import (
    CampaignAccounting,
    CampaignAnchorError,
    CampaignBudgetError,
    CampaignIntegrityError,
    MemoryCampaignAnchor,
)


MANIFEST = "a" * 64
SCHEDULE = "b" * 64


def create_campaign(tmp_path, anchor=None):
    anchor = anchor or MemoryCampaignAnchor()
    path = tmp_path / "campaign" / "ledger.json"
    accounting = CampaignAccounting(
        ledger_path=path,
        anchor=anchor,
        campaign_id="test-campaign",
        manifest_sha256=MANIFEST,
        schedule_sha256=SCHEDULE,
        compute_limit_units=1000,
        candidate_limit=20,
        create=True,
    )
    return accounting, anchor, path


def reopen(path, anchor):
    return CampaignAccounting(
        ledger_path=path,
        anchor=anchor,
        campaign_id="test-campaign",
        manifest_sha256=MANIFEST,
        schedule_sha256=SCHEDULE,
        compute_limit_units=1000,
        candidate_limit=20,
    )


def test_reservation_is_charged_before_execution(tmp_path):
    accounting, _, _ = create_campaign(tmp_path)

    reservation = accounting.reserve("r1", 300, 4, "run1")

    assert reservation.allowance_units == 300
    assert accounting.remaining_reserved_budget == 700
    assert accounting.ledger.cumulative_reserved_units == 300
    assert accounting.ledger.cumulative_actual_units == 0


def test_actual_usage_does_not_refund_reservation(tmp_path):
    accounting, _, _ = create_campaign(tmp_path)

    accounting.reserve("r1", 300, 4, "run1")
    accounting.record_usage("r1", 100, "completed", "test-clock")

    assert accounting.ledger.cumulative_reserved_units == 300
    assert accounting.ledger.cumulative_actual_units == 100
    assert accounting.remaining_reserved_budget == 700


def test_abrupt_death_leaves_full_reservation_charged(tmp_path):
    accounting, anchor, path = create_campaign(tmp_path)

    accounting.reserve("r1", 300, 4, "run1")

    # No usage record: the process died before recording completion.
    resumed = reopen(path, anchor)

    assert resumed.remaining_reserved_budget == 700
    assert resumed.ledger.cumulative_actual_units == 0


def test_duplicate_reservation_replay_rejected(tmp_path):
    accounting, _, _ = create_campaign(tmp_path)
    accounting.reserve("r1", 300, 4, "run1")

    with pytest.raises(CampaignIntegrityError):
        accounting.reserve("r1", 100, 1, "run2")


def test_duplicate_usage_replay_rejected(tmp_path):
    accounting, _, _ = create_campaign(tmp_path)
    accounting.reserve("r1", 300, 4, "run1")
    accounting.record_usage("r1", 100, "completed", "test-clock")

    with pytest.raises(CampaignIntegrityError):
        accounting.record_usage("r1", 100, "completed", "test-clock")


def test_compute_budget_cannot_be_exceeded(tmp_path):
    accounting, _, _ = create_campaign(tmp_path)
    accounting.reserve("r1", 700, 4, "run1")

    with pytest.raises(CampaignBudgetError):
        accounting.reserve("r2", 301, 1, "run2")


def test_candidate_budget_cannot_be_exceeded(tmp_path):
    accounting, _, _ = create_campaign(tmp_path)
    accounting.reserve("r1", 100, 18, "run1")

    with pytest.raises(CampaignBudgetError):
        accounting.reserve("r2", 100, 3, "run2")


def test_usage_cannot_exceed_its_reservation(tmp_path):
    accounting, _, _ = create_campaign(tmp_path)
    accounting.reserve("r1", 100, 2, "run1")

    with pytest.raises(CampaignIntegrityError):
        accounting.record_usage("r1", 101, "completed", "test-clock")


def test_checkpoint_or_local_ledger_substitution_detected(tmp_path):
    accounting, anchor, path = create_campaign(tmp_path)
    accounting.reserve("r1", 300, 4, "run1")

    value = json.loads(path.read_text())
    value["ledger"]["cumulative_reserved_units"] = 0
    path.write_text(json.dumps(value))

    with pytest.raises(CampaignIntegrityError):
        reopen(path, anchor)


def test_local_rollback_detected(tmp_path):
    accounting, anchor, path = create_campaign(tmp_path)
    initial = json.loads(path.read_text())

    accounting.reserve("r1", 300, 4, "run1")
    path.write_text(json.dumps(initial))

    with pytest.raises(CampaignAnchorError):
        reopen(path, anchor)


def test_missing_anchor_fails_closed(tmp_path):
    accounting, anchor, path = create_campaign(tmp_path)
    accounting.reserve("r1", 300, 4, "run1")

    anchor._records.clear()

    with pytest.raises(CampaignAnchorError):
        reopen(path, anchor)


def test_campaign_identity_substitution_rejected(tmp_path):
    accounting, anchor, path = create_campaign(tmp_path)
    accounting.reserve("r1", 300, 4, "run1")

    with pytest.raises(CampaignIntegrityError):
        CampaignAccounting(
            ledger_path=path,
            anchor=anchor,
            campaign_id="test-campaign",
            manifest_sha256="c" * 64,
            schedule_sha256=SCHEDULE,
            compute_limit_units=1000,
            candidate_limit=20,
        )


def test_anchor_compare_and_swap_conflict_fails_closed(tmp_path):
    accounting, anchor, _ = create_campaign(tmp_path)

    original = anchor.compare_and_swap

    def reject(*args, **kwargs):
        raise CampaignAnchorError("simulated concurrent update")

    anchor.compare_and_swap = reject

    with pytest.raises(CampaignAnchorError):
        accounting.reserve("r1", 300, 4, "run1")

    anchor.compare_and_swap = original

    assert accounting.ledger.cumulative_reserved_units == 0


def test_reservation_survives_restart_and_usage_is_separate(tmp_path):
    accounting, anchor, path = create_campaign(tmp_path)
    accounting.reserve("r1", 400, 5, "run1")

    resumed = reopen(path, anchor)
    resumed.record_usage("r1", 250, "completed", "test-clock")

    final = reopen(path, anchor)

    assert final.ledger.cumulative_reserved_units == 400
    assert final.ledger.cumulative_actual_units == 250
    assert final.remaining_reserved_budget == 600
    assert final.remaining_candidate_budget == 15

def test_memory_anchor_supports_committed_read_interface(tmp_path):
    accounting, anchor, _ = create_campaign(tmp_path)

    accounting.reserve("r1", 300, 4, "run1")

    assert (
        anchor.read_committed_allow_pending("test-campaign")
        == anchor.read("test-campaign")
    )

    accounting.validate()
