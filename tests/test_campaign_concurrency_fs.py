from __future__ import annotations

import hashlib
import json
import os

import pytest

from lawless.optimization import campaign_lifecycle as lifecycle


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


def make_manifest(run_root, relative_path="evidence.json"):
    content = b'{"evidence":"valid"}'
    path = run_root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)

    return {
        "files": [{
            "path": relative_path,
            "sha256": hashlib.sha256(content).hexdigest(),
        }]
    }


def test_competing_sessions_for_same_run_are_locked(
    tmp_path, monkeypatch
):
    first = prepare(tmp_path, monkeypatch)

    try:
        with pytest.raises(lifecycle.CampaignRunLocked):
            prepare(tmp_path, monkeypatch)

        assert not first._closed
        first.accounting.validate()
    finally:
        first.close()


def test_lock_is_released_after_normal_close(
    tmp_path, monkeypatch
):
    first = prepare(tmp_path, monkeypatch)
    first.close()

    second = prepare(tmp_path, monkeypatch)

    try:
        assert second is not None
        second.accounting.validate()
    finally:
        second.close()


def test_lock_is_released_after_context_manager_exit(
    tmp_path, monkeypatch
):
    with prepare(tmp_path, monkeypatch) as first:
        assert first.accounting is not None

    second = prepare(tmp_path, monkeypatch)

    try:
        assert second.accounting is not None
    finally:
        second.close()



def test_different_run_roots_can_have_independent_sessions(
    tmp_path, monkeypatch
):
    first = prepare(tmp_path, monkeypatch, run_name="run-a")

    try:
        first_run_id = first.run_identity["run_id"]

        second = prepare(tmp_path, monkeypatch, run_name="run-b")

        try:
            assert first_run_id != second.run_identity["run_id"]

            # Both sessions share the campaign's durable accounting.
            # The second reservation advances the committed head.
            second.accounting.validate()

            # The first session's in-memory ledger is intentionally
            # not treated as a live synchronized view of that head.
            assert first.accounting.ledger.version < (
                second.accounting.ledger.version
            )
        finally:
            second.close()
    finally:
        first.close()

    # Reopen the first run after the second session has closed.
    reopened = prepare(tmp_path, monkeypatch, run_name="run-a")

    try:
        reopened.accounting.validate()

        assert reopened.accounting.ledger.version >= 2
        assert len(reopened.accounting.ledger.reservations) == 2
    finally:
        reopened.close()


def test_truncated_local_ledger_is_recovered_from_durable_anchor(
    tmp_path, monkeypatch
):
    first = prepare(tmp_path, monkeypatch)

    try:
        ledger_path = first.accounting.path

        first.accounting.reserve(
            "before-truncation",
            100,
            1,
            "truncation-test",
        )

        expected_version = first.accounting.ledger.version
        ledger_path.write_bytes(b'{"schema_version":')

    finally:
        first.close()

    second = prepare(tmp_path, monkeypatch)

    try:
        # The independently committed anchor remains authoritative.
        assert second.accounting.ledger.version == expected_version
        assert any(
            item.reservation_id == "before-truncation"
            for item in second.accounting.ledger.reservations
        )
        second.accounting.validate()
    finally:
        second.close()


def test_malformed_local_ledger_does_not_create_replacement_genesis(
    tmp_path, monkeypatch
):
    first = prepare(tmp_path, monkeypatch)

    ledger_path = first.accounting.path

    try:
        first.accounting.reserve(
            "durable-before-corruption",
            100,
            1,
            "corruption-test",
        )
    finally:
        first.close()

    # A corrupt local cache must not authorize a new campaign identity.
    ledger_path.write_text(
        json.dumps({"schema_version": 999, "ledger": {}}),
        encoding="utf-8",
    )

    second = prepare(tmp_path, monkeypatch)

    try:
        assert any(
            item.reservation_id == "durable-before-corruption"
            for item in second.accounting.ledger.reservations
        )
        second.accounting.validate()
    finally:
        second.close()


def test_evidence_manifest_rejects_parent_traversal(
    tmp_path, monkeypatch
):
    session = prepare(tmp_path, monkeypatch)

    try:
        run_root = tmp_path / "run-a"
        outside = tmp_path / "outside-evidence.json"
        outside.write_bytes(b"outside")

        digest = hashlib.sha256(
            outside.read_bytes()
        ).hexdigest()

        manifest = {
            "files": [{
                "path": "../outside-evidence.json",
                "sha256": digest,
            }]
        }

        with pytest.raises(
            lifecycle.CampaignLifecycleError
        ):
            session.prepare_finalization(
                "completed",
                evidence_manifest=manifest,
                actual_units=100,
            )

        assert outside.read_bytes() == b"outside"
        assert session.existing_usage is None
    finally:
        session.close()


def test_evidence_manifest_rejects_absolute_path(
    tmp_path, monkeypatch
):
    session = prepare(tmp_path, monkeypatch)

    try:
        outside = tmp_path / "absolute-evidence.json"
        outside.write_bytes(b"outside")
        digest = hashlib.sha256(outside.read_bytes()).hexdigest()

        manifest = {
            "files": [{
                "path": str(outside.resolve()),
                "sha256": digest,
            }]
        }

        with pytest.raises(Exception):
            session.prepare_finalization(
                "completed",
                evidence_manifest=manifest,
                actual_units=100,
            )

        assert session.existing_usage is None
    finally:
        session.close()


def test_evidence_manifest_rejects_symlink_outside_run_root(
    tmp_path, monkeypatch
):
    session = prepare(tmp_path, monkeypatch)

    try:
        run_root = tmp_path / "run-a"
        run_root.mkdir(parents=True, exist_ok=True)

        outside = tmp_path / "outside-secret.json"
        outside.write_bytes(b"must-not-be-read-as-evidence")

        link = run_root / "linked-evidence.json"

        try:
            link.symlink_to(outside)
        except (OSError, NotImplementedError):
            pytest.skip("Symlinks are unavailable on this platform")

        manifest = {
            "files": [{
                "path": "linked-evidence.json",
                "sha256": hashlib.sha256(
                    outside.read_bytes()
                ).hexdigest(),
            }]
        }

        with pytest.raises(Exception):
            session.prepare_finalization(
                "completed",
                evidence_manifest=manifest,
                actual_units=100,
            )

        assert outside.read_bytes() == b"must-not-be-read-as-evidence"
        assert session.existing_usage is None
    finally:
        session.close()


def test_evidence_manifest_rejects_digest_mismatch(
    tmp_path, monkeypatch
):
    session = prepare(tmp_path, monkeypatch)

    try:
        run_root = tmp_path / "run-a"
        manifest = make_manifest(run_root)

        manifest["files"][0]["sha256"] = "0" * 64

        with pytest.raises(Exception):
            session.prepare_finalization(
                "completed",
                evidence_manifest=manifest,
                actual_units=100,
            )

        assert session.existing_usage is None
    finally:
        session.close()



def test_valid_evidence_manifest_is_accepted(
    tmp_path, monkeypatch
):
    session = prepare(tmp_path, monkeypatch)

    try:
        manifest = make_manifest(tmp_path / "run-a")
        original_version = session.accounting.ledger.version

        result = session.prepare_finalization(
            "completed",
            evidence_manifest=manifest,
            actual_units=100,
        )

        # Preparation must not publish a committed usage.
        assert result is None
        assert session.existing_usage is None
        assert session.accounting.ledger.version == original_version
        assert session.accounting.ledger.usages == ()

        # Explicit completion performs the durable commit.
        usage = session.commit_finalization()

        assert usage is not None
        assert usage.terminal_status == "completed"
        assert usage.actual_units == 100
        assert len(session.accounting.ledger.usages) == 1
        session.accounting.validate()
    finally:
        session.close()


def test_evidence_validation_does_not_modify_outside_files(
    tmp_path, monkeypatch
):
    session = prepare(tmp_path, monkeypatch)

    try:
        outside = tmp_path / "outside-preservation.txt"
        original = b"preserve this file"
        outside.write_bytes(original)

        manifest = {
            "files": [{
                "path": "../../outside-preservation.txt",
                "sha256": hashlib.sha256(original).hexdigest(),
            }]
        }

        with pytest.raises(Exception):
            session.prepare_finalization(
                "completed",
                evidence_manifest=manifest,
                actual_units=100,
            )

        assert outside.read_bytes() == original
    finally:
        session.close()


def test_campaign_root_is_not_inside_run_root(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        lifecycle,
        "inspect_authorization",
        authorized,
    )

    run_root = tmp_path / "run-a"
    campaign_root = run_root / "nested-campaign"

    with pytest.raises(Exception):
        lifecycle.prepare_campaign_run(
            repo_root=tmp_path,
            authorization_path=tmp_path / "authorization.json",
            run_root=run_root,
            campaign_root=campaign_root,
            schedule=RUN_SCHEDULE,
            candidate_budget=1,
            compute_limit_units=10_000_000,
            candidate_limit=20,
            reservation_allowance_units=1_000_000,
        )


def test_campaign_root_is_not_deleted_when_run_closes(
    tmp_path, monkeypatch
):
    session = prepare(tmp_path, monkeypatch)

    try:
        campaign_root = tmp_path / "persistent-campaigns"
        assert campaign_root.exists()
    finally:
        session.close()

    assert campaign_root.exists()


def test_outside_sentinel_survives_failed_evidence_finalization(
    tmp_path, monkeypatch
):
    session = prepare(tmp_path, monkeypatch)

    try:
        outside = tmp_path / "do-not-delete.txt"
        outside.write_bytes(b"sentinel")

        manifest = {
            "files": [{
                "path": "../../do-not-delete.txt",
                "sha256": hashlib.sha256(
                    b"sentinel"
                ).hexdigest(),
            }]
        }

        with pytest.raises(Exception):
            session.prepare_finalization(
                "completed",
                evidence_manifest=manifest,
                actual_units=100,
            )

        assert outside.exists()
        assert outside.read_bytes() == b"sentinel"
    finally:
        session.close()
