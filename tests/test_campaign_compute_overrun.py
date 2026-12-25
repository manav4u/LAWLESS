import pytest

from lawless.optimization import campaign_lifecycle as lifecycle


RUN_SCHEDULE = dict(
    methods=["GA"],
    search_seeds=[11],
    heldout_seeds=[101],
    generations=1,
    population=1,
    sigma=0.1,
    seed=7,
)


def authorized(*args, **kwargs):
    return dict(
        decision="authorized",
        authorized=True,
        failures=[],
    )


def prepare(tmp_path, monkeypatch, **overrides):
    monkeypatch.setattr(
        lifecycle, "inspect_authorization", authorized
    )
    values = dict(
        repo_root=tmp_path,
        authorization_path=tmp_path / "authorization.json",
        run_root=tmp_path / "run-a",
        campaign_root=tmp_path / "persistent-campaigns",
        schedule=RUN_SCHEDULE,
        candidate_budget=1,
        compute_limit_units=10_000_000,
        candidate_limit=20,
        reservation_allowance_units=1_000_000,
    )
    values.update(overrides)
    return lifecycle.prepare_campaign_run(**values)


def test_underfunded_wall_budget_writes_no_state(tmp_path, monkeypatch):
    schedule = RUN_SCHEDULE.copy()
    schedule.update(wall_seconds=2)
    with pytest.raises(
        lifecycle.CampaignLifecycleError,
        match="below the schedule wall budget",
    ):
        prepare(tmp_path, monkeypatch, schedule=schedule)
    assert not (tmp_path / "persistent-campaigns").exists()
    assert not (tmp_path / "run-a").exists()


def test_finish_caps_charge_and_preserves_measurement(tmp_path, monkeypatch):
    session = prepare(tmp_path, monkeypatch)
    try:
        allowance = session.reservation.allowance_units
        reserved_before = session.accounting.ledger.cumulative_reserved_units
        measured = allowance + 250_450
        usage = session.finish("completed", actual_units=measured)
        assert usage.actual_units == allowance
        assert usage.terminal_status == "completed"
        assert usage.measurement_source == (
            "explicit-unit-input:overrun:measured_units=" + str(measured)
        )
        ledger = session.accounting.ledger
        assert ledger.cumulative_actual_units == allowance
        assert ledger.cumulative_reserved_units == reserved_before
        assert reserved_before == allowance
        assert len(ledger.usages) == 1
    finally:
        session.close()
