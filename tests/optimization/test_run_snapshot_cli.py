from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import run_snapshot


def _read_output(capsys) -> dict:
    captured = capsys.readouterr()
    assert captured.err == ""
    return json.loads(captured.out)


def test_create_dispatches_arguments_and_reports_paths(
    monkeypatch,
    capsys,
    tmp_path,
):
    run_root = tmp_path / "run"
    out_dir = tmp_path / "snapshots"
    archive = out_dir / "snapshot-000001.tar.gz"
    manifest = out_dir / "snapshot-000001.manifest.json"

    calls = []

    def fake_create_snapshot(
        actual_run_root,
        actual_out_dir,
        *,
        app_commit,
        runner_sha256,
    ):
        calls.append(
            (
                actual_run_root,
                actual_out_dir,
                app_commit,
                runner_sha256,
            )
        )
        return archive, manifest

    monkeypatch.setattr(
        run_snapshot,
        "create_snapshot",
        fake_create_snapshot,
    )

    result = run_snapshot.main(
        [
            "create",
            str(run_root),
            str(out_dir),
            "--app-commit",
            "abc123",
            "--runner-sha256",
            "a" * 64,
        ]
    )

    assert result == 0
    assert calls == [(run_root, out_dir, "abc123", "a" * 64)]

    output = _read_output(capsys)
    assert output == {
        "status": "created",
        "archive": str(archive),
        "manifest": str(manifest),
    }


def test_verify_dispatches_paths_and_reports_manifest(
    monkeypatch,
    capsys,
    tmp_path,
):
    archive = tmp_path / "snapshot.tar.gz"
    manifest_path = tmp_path / "snapshot.manifest.json"
    expected_manifest = {
        "snapshot_id": "snapshot-000001",
        "format_version": 1,
        "checkpoint_sha256": "b" * 64,
    }

    calls = []

    def fake_verify(actual_archive, actual_manifest):
        calls.append((actual_archive, actual_manifest))
        return expected_manifest

    monkeypatch.setattr(
        run_snapshot,
        "verify_snapshot",
        fake_verify,
    )

    result = run_snapshot.main(
        ["verify", str(archive), str(manifest_path)]
    )

    assert result == 0
    assert calls == [(archive, manifest_path)]

    output = _read_output(capsys)
    assert output == {
        "status": "verified",
        "snapshot": expected_manifest,
    }


def test_restore_dispatches_paths_and_reports_staging_directory(
    monkeypatch,
    capsys,
    tmp_path,
):
    archive = tmp_path / "snapshot.tar.gz"
    manifest = tmp_path / "snapshot.manifest.json"
    staging_dir = tmp_path / "restored-run"

    calls = []

    def fake_restore(actual_archive, actual_manifest, actual_staging):
        calls.append(
            (actual_archive, actual_manifest, actual_staging)
        )
        return actual_staging

    monkeypatch.setattr(
        run_snapshot,
        "restore_snapshot",
        fake_restore,
    )

    result = run_snapshot.main(
        [
            "restore",
            str(archive),
            str(manifest),
            str(staging_dir),
        ]
    )

    assert result == 0
    assert calls == [(archive, manifest, staging_dir)]

    output = _read_output(capsys)
    assert output == {
        "status": "restored",
        "staging_dir": str(staging_dir),
    }


def test_create_reports_snapshot_errors_without_success_output(
    monkeypatch,
    capsys,
    tmp_path,
):
    def fake_create_snapshot(*args, **kwargs):
        raise ValueError("checkpoint validation failed")

    monkeypatch.setattr(
        run_snapshot,
        "create_snapshot",
        fake_create_snapshot,
    )

    result = run_snapshot.main(
        [
            "create",
            str(tmp_path / "run"),
            str(tmp_path / "snapshots"),
            "--app-commit",
            "abc123",
            "--runner-sha256",
            "a" * 64,
        ]
    )

    captured = capsys.readouterr()
    assert result == 1
    assert captured.out == ""
    assert "checkpoint validation failed" in captured.err


def test_verify_reports_snapshot_errors_without_success_output(
    monkeypatch,
    capsys,
    tmp_path,
):
    def fake_verify(*args, **kwargs):
        raise ValueError("archive hash mismatch")

    monkeypatch.setattr(
        run_snapshot,
        "verify_snapshot",
        fake_verify,
    )

    result = run_snapshot.main(
        [
            "verify",
            str(tmp_path / "snapshot.tar.gz"),
            str(tmp_path / "snapshot.manifest.json"),
        ]
    )

    captured = capsys.readouterr()
    assert result == 1
    assert captured.out == ""
    assert "archive hash mismatch" in captured.err


def test_restore_reports_snapshot_errors_without_success_output(
    monkeypatch,
    capsys,
    tmp_path,
):
    def fake_restore(*args, **kwargs):
        raise RuntimeError("staging directory is not empty")

    monkeypatch.setattr(
        run_snapshot,
        "restore_snapshot",
        fake_restore,
    )

    result = run_snapshot.main(
        [
            "restore",
            str(tmp_path / "snapshot.tar.gz"),
            str(tmp_path / "snapshot.manifest.json"),
            str(tmp_path / "staging"),
        ]
    )

    captured = capsys.readouterr()
    assert result == 1
    assert captured.out == ""
    assert "staging directory is not empty" in captured.err


def test_create_requires_explicit_source_identity(capsys, tmp_path):
    with pytest.raises(SystemExit) as exc_info:
        run_snapshot.main(
            [
                "create",
                str(tmp_path / "run"),
                str(tmp_path / "snapshots"),
            ]
        )

    assert exc_info.value.code == 2
    captured = capsys.readouterr()
    assert "--app-commit" in captured.err
    assert "--runner-sha256" in captured.err


def test_unknown_subcommand_is_rejected(capsys):
    with pytest.raises(SystemExit) as exc_info:
        run_snapshot.main(["launch"])

    assert exc_info.value.code == 2
    assert "invalid choice" in capsys.readouterr().err
