from copy import deepcopy

import pytest

from scripts.colab_full_run import _checkpoint_relation


def _method(
    *,
    generation=0,
    candidate_index=0,
    status="running",
    optimizer="initial",
):
    return {
        "generation": generation,
        "candidate_index": candidate_index,
        "status": status,
        "optimizer": optimizer,
    }


def _payload(
    *,
    receipts=None,
    generation=0,
    candidate_index=0,
    status="running",
    optimizer="initial",
    identity=None,
):
    return {
        "schema_version": 1,
        "identity": identity or {
            "experiment_id": "test-experiment",
            "schedule_manifest_sha256": "schedule-hash",
        },
        "schedule": {
            "methods": ["GA"],
            "generations": 10,
            "population": 6,
        },
        "methods": {
            "GA": _method(
                generation=generation,
                candidate_index=candidate_index,
                status=status,
                optimizer=optimizer,
            ),
        },
        "receipts": [] if receipts is None else receipts,
    }


def _receipt(seed):
    return {
        "method": "GA",
        "phase": "search",
        "generation": 0,
        "candidate_index": 0,
        "seed": seed,
        "success": True,
        "steps": 100,
    }


def test_identical_payloads_are_equal():
    payload = _payload(receipts=[_receipt(11)])

    assert _checkpoint_relation(payload, deepcopy(payload)) == "equal"


def test_strict_receipt_extension_is_ahead():
    earlier = _payload(receipts=[_receipt(11)])
    later = _payload(receipts=[_receipt(11), _receipt(23)])

    assert _checkpoint_relation(later, earlier) == "local_ahead"
    assert _checkpoint_relation(earlier, later) == "drive_ahead"


def test_method_progress_can_establish_ahead_without_new_receipts():
    earlier = _payload(
        generation=1,
        candidate_index=2,
        optimizer="generation-1",
    )
    later = _payload(
        generation=1,
        candidate_index=3,
        optimizer="generation-1",
    )

    assert _checkpoint_relation(later, earlier) == "local_ahead"
    assert _checkpoint_relation(earlier, later) == "drive_ahead"


def test_generation_advance_is_ahead_when_candidate_index_resets():
    earlier = _payload(
        generation=1,
        candidate_index=5,
        optimizer="generation-1",
    )
    later = _payload(
        generation=2,
        candidate_index=0,
        optimizer="generation-2",
    )

    assert _checkpoint_relation(later, earlier) == "local_ahead"


def test_divergent_receipt_histories_are_conflict():
    local = _payload(receipts=[_receipt(11), _receipt(23)])
    drive = _payload(receipts=[_receipt(11), _receipt(37)])

    assert _checkpoint_relation(local, drive) == "conflict"


@pytest.mark.parametrize(
    "identity",
    [
        {
            "experiment_id": "different-experiment",
            "schedule_manifest_sha256": "schedule-hash",
        },
        {
            "experiment_id": "test-experiment",
            "schedule_manifest_sha256": "different-schedule",
        },
    ],
)
def test_identity_mismatch_is_conflict(identity):
    local = _payload()
    drive = _payload(identity=identity)

    assert _checkpoint_relation(local, drive) == "conflict"


def test_schedule_mismatch_is_conflict():
    local = _payload()
    drive = deepcopy(local)
    drive["schedule"]["population"] = 10

    assert _checkpoint_relation(local, drive) == "conflict"


def test_same_progress_with_different_optimizer_state_is_conflict():
    local = _payload(optimizer="optimizer-A")
    drive = _payload(optimizer="optimizer-B")

    assert _checkpoint_relation(local, drive) == "conflict"


def test_progress_ahead_in_different_methods_is_conflict():
    local = _payload()
    drive = deepcopy(local)

    local["methods"]["GA"]["generation"] = 2
    drive["methods"]["GA"]["generation"] = 1

    local["methods"]["GA"]["candidate_index"] = 0
    drive["methods"]["GA"]["candidate_index"] = 5

    # This test is extended to two methods so progress can diverge in
    # opposite directions rather than merely compare one method.
    local["methods"]["ES"] = _method(generation=1, candidate_index=5)
    drive["methods"]["ES"] = _method(generation=2, candidate_index=0)

    assert _checkpoint_relation(local, drive) == "conflict"


def test_failed_method_cannot_be_ordered_against_running_method():
    local = _payload(status="failed")
    drive = _payload(status="running")

    assert _checkpoint_relation(local, drive) == "conflict"


def test_identical_failed_method_states_can_be_equal():
    payload = _payload(status="failed")

    assert _checkpoint_relation(payload, deepcopy(payload)) == "equal"


@pytest.mark.parametrize(
    "local,drive",
    [
        (None, {}),
        ({}, None),
        (_payload(receipts="not-a-list"), _payload()),
        (_payload(), _payload(receipts="not-a-list")),
    ],
)
def test_malformed_payloads_are_conflicts(local, drive):
    assert _checkpoint_relation(local, drive) == "conflict"


@pytest.mark.parametrize(
    "bad_receipts",
    [
        "not-a-list",
        {"not": "a-list"},
        [None],
        ["not-a-receipt"],
        [{"method": "UNKNOWN"}],
        [{
            "method": "GA",
            "phase": "search",
            "generation": True,
            "candidate_index": 0,
            "seed": 11,
            "success": True,
            "steps": 100,
        }],
    ],
)
def test_malformed_local_receipts_are_conflict(bad_receipts):
    local = _payload(receipts=bad_receipts)
    drive = _payload(receipts=[_receipt(11)])

    assert _checkpoint_relation(local, drive) == "conflict"


@pytest.mark.parametrize(
    "bad_receipts",
    [
        "not-a-list",
        {"not": "a-list"},
        [None],
        ["not-a-receipt"],
        [{"method": "UNKNOWN"}],
    ],
)
def test_malformed_drive_receipts_are_conflict(bad_receipts):
    local = _payload(receipts=[_receipt(11)])
    drive = _payload(receipts=bad_receipts)

    assert _checkpoint_relation(local, drive) == "conflict"



import importlib
import threading

from lawless.optimization.pilot_recovery import (
    atomic_write_checkpoint,
    read_checkpoint,
)


def _make_mirror(tmp_path, monkeypatch):
    module = importlib.import_module("scripts.colab_full_run")

    local_root = tmp_path / "local"
    drive_root = tmp_path / "drive"
    local_root.mkdir()
    drive_root.mkdir()

    monkeypatch.setattr(module, "DRIVE_CHECKPOINT_ROOT", drive_root)

    mirror = module.DriveCheckpointMirror.__new__(
        module.DriveCheckpointMirror
    )
    mirror.run_root = local_root
    mirror.mirror_root = drive_root
    mirror.enabled = True
    mirror.lock = threading.RLock()

    return module, mirror, local_root, drive_root


def _write_stage_checkpoint(root, stage, payload):
    path = root / stage / "evidence" / "checkpoint.json"
    atomic_write_checkpoint(path, payload)
    return path


def test_restore_reconciles_stages_independently(tmp_path, monkeypatch):
    _, mirror, local_root, drive_root = _make_mirror(
        tmp_path,
        monkeypatch,
    )

    # Local S0 is stale; Drive S0 is more complete.
    _write_stage_checkpoint(
        local_root,
        "S0",
        _payload(receipts=[_receipt(11)]),
    )
    _write_stage_checkpoint(
        drive_root,
        "S0",
        _payload(receipts=[_receipt(11), _receipt(23)]),
    )

    # Local S0's existence must not prevent restoration of Drive S1.
    s1_drive_payload = _payload(receipts=[_receipt(11), _receipt(23)])
    _write_stage_checkpoint(drive_root, "S1", s1_drive_payload)

    restored = mirror.restore_if_local_empty()

    assert restored == 2
    assert read_checkpoint(
        local_root / "S0" / "evidence" / "checkpoint.json"
    ) == read_checkpoint(
        drive_root / "S0" / "evidence" / "checkpoint.json"
    )
    assert read_checkpoint(
        local_root / "S1" / "evidence" / "checkpoint.json"
    ) == s1_drive_payload


def test_sync_file_refuses_conflicting_checkpoint(tmp_path, monkeypatch):
    _, mirror, local_root, drive_root = _make_mirror(
        tmp_path,
        monkeypatch,
    )

    local_path = _write_stage_checkpoint(
        local_root,
        "S1",
        _payload(receipts=[_receipt(11), _receipt(23)]),
    )
    drive_path = _write_stage_checkpoint(
        drive_root,
        "S1",
        _payload(receipts=[_receipt(11), _receipt(37)]),
    )
    drive_before = drive_path.read_bytes()

    with pytest.raises(RuntimeError, match="conflict"):
        mirror.sync_file(local_path)

    assert drive_path.read_bytes() == drive_before


def test_sync_file_restores_drive_ahead_before_stopping(
    tmp_path,
    monkeypatch,
):
    _, mirror, local_root, drive_root = _make_mirror(
        tmp_path,
        monkeypatch,
    )

    local_path = _write_stage_checkpoint(
        local_root,
        "S1",
        _payload(receipts=[_receipt(11)]),
    )
    drive_path = _write_stage_checkpoint(
        drive_root,
        "S1",
        _payload(receipts=[_receipt(11), _receipt(23)]),
    )
    expected = read_checkpoint(drive_path)

    with pytest.raises(RuntimeError, match="Drive checkpoint is ahead"):
        mirror.sync_file(local_path)

    assert read_checkpoint(local_path) == expected
    assert read_checkpoint(drive_path) == expected


def test_sync_tree_cannot_overwrite_newer_drive_checkpoint(
    tmp_path,
    monkeypatch,
):
    _, mirror, local_root, drive_root = _make_mirror(
        tmp_path,
        monkeypatch,
    )

    local_path = _write_stage_checkpoint(
        local_root,
        "S0",
        _payload(receipts=[_receipt(11)]),
    )
    drive_path = _write_stage_checkpoint(
        drive_root,
        "S0",
        _payload(receipts=[_receipt(11), _receipt(23)]),
    )
    expected = read_checkpoint(drive_path)

    with pytest.raises(RuntimeError, match="Drive checkpoint is ahead"):
        mirror.sync_tree(reason="test")

    assert read_checkpoint(drive_path) == expected
    assert read_checkpoint(local_path) == expected


def test_sync_tree_still_copies_non_checkpoint_files(
    tmp_path,
    monkeypatch,
):
    _, mirror, local_root, drive_root = _make_mirror(
        tmp_path,
        monkeypatch,
    )

    source = local_root / "report" / "summary.json"
    source.parent.mkdir(parents=True)
    source.write_text('{"ok": true}', encoding="utf-8")

    mirror.sync_tree(reason="test")

    destination = drive_root / "report" / "summary.json"
    assert destination.read_text(encoding="utf-8") == '{"ok": true}'


def test_s1_preflight_refuses_missing_local_checkpoint(
    tmp_path,
    monkeypatch,
):
    module, mirror, local_root, drive_root = _make_mirror(
        tmp_path,
        monkeypatch,
    )

    _write_stage_checkpoint(
        drive_root,
        "S1",
        _payload(receipts=[_receipt(11)]),
    )

    with pytest.raises(RuntimeError, match="resume=False"):
        module.require_s1_resume_if_drive_checkpoint_exists(
            mirror,
            local_root,
        )


def test_s1_preflight_requires_equal_reconciled_checkpoints(
    tmp_path,
    monkeypatch,
):
    module, mirror, local_root, drive_root = _make_mirror(
        tmp_path,
        monkeypatch,
    )

    _write_stage_checkpoint(
        local_root,
        "S1",
        _payload(receipts=[_receipt(11)]),
    )
    _write_stage_checkpoint(
        drive_root,
        "S1",
        _payload(receipts=[_receipt(11), _receipt(23)]),
    )

    with pytest.raises(RuntimeError, match="not reconciled"):
        module.require_s1_resume_if_drive_checkpoint_exists(
            mirror,
            local_root,
        )


def test_s1_preflight_accepts_equal_reconciled_checkpoints(
    tmp_path,
    monkeypatch,
):
    module, mirror, local_root, drive_root = _make_mirror(
        tmp_path,
        monkeypatch,
    )

    payload = _payload(receipts=[_receipt(11), _receipt(23)])
    _write_stage_checkpoint(local_root, "S1", payload)
    _write_stage_checkpoint(drive_root, "S1", payload)

    module.require_s1_resume_if_drive_checkpoint_exists(
        mirror,
        local_root,
    )


def test_checkpoint_hook_propagates_mirror_failure(monkeypatch):
    from lawless.optimization import comparison_orchestrator
    from scripts.colab_full_run import install_drive_checkpoint_hook

    original = comparison_orchestrator.atomic_write_checkpoint
    calls = []

    def local_writer(path, payload):
        calls.append(("local", path, payload))
        return "payload-hash"

    class FailingMirror:
        def sync_file(self, path):
            calls.append(("mirror", path))
            raise RuntimeError("mirror safety failure")

    monkeypatch.setattr(
        comparison_orchestrator,
        "atomic_write_checkpoint",
        local_writer,
    )

    try:
        install_drive_checkpoint_hook(FailingMirror())

        with pytest.raises(RuntimeError, match="mirror safety failure"):
            comparison_orchestrator.atomic_write_checkpoint(
                "checkpoint.json",
                {"generation": 1},
            )

        assert calls[0][0] == "local"
        assert calls[1][0] == "mirror"
    finally:
        comparison_orchestrator.atomic_write_checkpoint = original


def test_sync_file_mirrors_verified_local_extension(
    tmp_path,
    monkeypatch,
):
    _, mirror, local_root, drive_root = _make_mirror(
        tmp_path,
        monkeypatch,
    )

    _write_stage_checkpoint(
        drive_root,
        "S1",
        _payload(receipts=[_receipt(11)]),
    )
    local_payload = _payload(
        receipts=[_receipt(11), _receipt(23)]
    )
    local_path = _write_stage_checkpoint(
        local_root,
        "S1",
        local_payload,
    )

    mirror.sync_file(local_path)

    assert read_checkpoint(
        drive_root / "S1" / "evidence" / "checkpoint.json"
    ) == local_payload


def test_restore_refuses_corrupt_drive_checkpoint(
    tmp_path,
    monkeypatch,
):
    _, mirror, local_root, drive_root = _make_mirror(
        tmp_path,
        monkeypatch,
    )

    drive_path = (
        drive_root / "S1" / "evidence" / "checkpoint.json"
    )
    drive_path.parent.mkdir(parents=True)
    drive_path.write_text("{broken", encoding="utf-8")

    with pytest.raises(ValueError, match="Checkpoint unreadable"):
        mirror.restore_if_local_empty()

    assert not (
        local_root / "S1" / "evidence" / "checkpoint.json"
    ).exists()


def test_sync_file_refuses_corrupt_local_checkpoint(
    tmp_path,
    monkeypatch,
):
    _, mirror, local_root, drive_root = _make_mirror(
        tmp_path,
        monkeypatch,
    )

    local_path = (
        local_root / "S1" / "evidence" / "checkpoint.json"
    )
    local_path.parent.mkdir(parents=True)
    local_path.write_text("{broken", encoding="utf-8")

    drive_path = _write_stage_checkpoint(
        drive_root,
        "S1",
        _payload(receipts=[_receipt(11)]),
    )
    drive_before = drive_path.read_bytes()

    with pytest.raises(ValueError, match="Checkpoint unreadable"):
        mirror.sync_file(local_path)

    assert drive_path.read_bytes() == drive_before


def test_connect_mount_failure_is_fatal(
    tmp_path,
    monkeypatch,
):
    import builtins

    module = importlib.import_module("scripts.colab_full_run")

    monkeypatch.delenv("DRIVE_MIRROR_TEST_ENV", raising=False)
    original_import = builtins.__import__

    def failing_import(name, *args, **kwargs):
        if name == "google.colab" or name.startswith("google.colab."):
            raise ImportError("simulated Colab mount environment failure")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", failing_import)

    mirror = module.DriveCheckpointMirror.__new__(
        module.DriveCheckpointMirror
    )

    with pytest.raises(RuntimeError, match="Refusing to start or resume"):
        mirror.connect(tmp_path)