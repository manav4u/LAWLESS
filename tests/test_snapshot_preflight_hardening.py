import hashlib
import json
import os
import tarfile
from pathlib import Path

import pytest

from lawless.optimization.pilot_recovery import (
    canonical_bytes,
    make_checkpoint,
)
from lawless.optimization.run_snapshot import (
    create_snapshot,
    restore_snapshot,
    verify_snapshot,
)
from lawless.optimization.resume_preflight import (
    preflight_resume,
    main as preflight_main,
)

APP_COMMIT = "b" * 40
RUNNER_SHA = "a" * 64


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _checkpoint_bytes():
    return canonical_bytes(make_checkpoint({}))


def _write_checkpoint(root):
    path = root / "S1/evidence/checkpoint.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_checkpoint_bytes())
    return path


def _valid_snapshot(tmp_path):
    run_root = tmp_path / "run"
    out_dir = tmp_path / "snapshot"
    run_root.mkdir()
    _write_checkpoint(run_root)
    archive, manifest = create_snapshot(
        run_root,
        out_dir,
        app_commit=APP_COMMIT,
        runner_sha256=RUNNER_SHA,
    )
    return archive, manifest


def _write_bundle(
    tmp_path, files, archive_names=None, extra_member=None,
    checkpoint_sha_override=None,
):
    archive = tmp_path / "crafted.tar.gz"
    manifest_path = tmp_path / "crafted.json"
    names = list(files) if archive_names is None else archive_names

    with tarfile.open(archive, "w:gz") as tar:
        for name in names:
            data = files[name]
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o644
            import io
            tar.addfile(info, io.BytesIO(data))
        if extra_member is not None:
            tar.addfile(extra_member)
    inventory = [
        {
            "path": name,
            "size": len(data),
            "sha256": _sha(data),
            "mode": 0o644,
        }
        for name, data in files.items()
    ]
    checkpoint = "S1/evidence/checkpoint.json"
    checkpoint_sha = _sha(files[checkpoint])
    if checkpoint_sha_override is not None:
        checkpoint_sha = checkpoint_sha_override
    manifest = {
        "format_version": 1,
        "archive_name": archive.name,
        "archive_size": archive.stat().st_size,
        "archive_sha256": _sha(archive.read_bytes()),
        "app_commit": APP_COMMIT,
        "runner_sha256": RUNNER_SHA,
        "files": inventory,
        "checkpoint_path": checkpoint,
        "checkpoint_sha256": checkpoint_sha,
    }
    manifest_path.write_text(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )
    return archive, manifest_path


def _base_files():
    return {
        "S1/evidence/checkpoint.json": _checkpoint_bytes(),
    }


def test_verify_rejects_tampered_archive_bytes(tmp_path):
    archive, manifest = _valid_snapshot(tmp_path)
    with archive.open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises((ValueError, RuntimeError, OSError)):
        verify_snapshot(archive, manifest)


def test_verify_rejects_tampered_manifest_field(tmp_path):
    archive, manifest_path = _valid_snapshot(tmp_path)
    manifest = json.loads(manifest_path.read_text())
    manifest["archive_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises((ValueError, RuntimeError, OSError)):
        verify_snapshot(archive, manifest_path)


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("evil-link", "symlink"),
        ("evil-hardlink", "hardlink"),
        ("../escape", "file"),
        ("/absolute-entry", "file"),
    ],
)


def test_verify_rejects_malicious_archive_members(
    tmp_path, name, kind
):
    info = tarfile.TarInfo(name)
    if kind == "symlink":
        info.type = tarfile.SYMTYPE
        info.linkname = "S1/evidence/checkpoint.json"
    elif kind == "hardlink":
        info.type = tarfile.LNKTYPE
        info.linkname = "S1/evidence/checkpoint.json"
    archive, manifest = _write_bundle(
        tmp_path,
        _base_files(),
        extra_member=info,
    )
    with pytest.raises((ValueError, RuntimeError, OSError)):
        verify_snapshot(archive, manifest)


def test_verify_rejects_extra_archive_member(tmp_path):
    files = _base_files()
    archive, manifest = _write_bundle(
        tmp_path,
        files,
        extra_member=tarfile.TarInfo("unexpected.bin"),
    )
    with pytest.raises((ValueError, RuntimeError, OSError)):
        verify_snapshot(archive, manifest)


def test_verify_rejects_missing_archive_member(tmp_path):
    files = _base_files()
    files["required.bin"] = b"required"
    archive, manifest = _write_bundle(
        tmp_path,
        files,
        archive_names=["S1/evidence/checkpoint.json"],
    )
    with pytest.raises((ValueError, RuntimeError, OSError)):
        verify_snapshot(archive, manifest)


def test_verify_rejects_wrong_checkpoint_sha256(tmp_path):
    archive, manifest = _write_bundle(
        tmp_path,
        _base_files(),
        checkpoint_sha_override="0" * 64,
    )
    with pytest.raises((ValueError, RuntimeError, OSError)):
        verify_snapshot(archive, manifest)


def test_restore_refuses_nonempty_staging_without_touching_it(
    tmp_path,
):
    archive, manifest = _valid_snapshot(tmp_path)
    staging = tmp_path / "staging"
    staging.mkdir()
    sentinel = staging / "keep.txt"
    sentinel.write_text("untouched")
    with pytest.raises((ValueError, RuntimeError, OSError)):
        restore_snapshot(archive, manifest, staging)
    assert sentinel.read_text() == "untouched"
    assert sorted(p.name for p in staging.iterdir()) == ["keep.txt"]


def test_failed_restore_removes_created_staging_tree(tmp_path):
    files = _base_files()
    files["a"] = b"file"
    files["a/b"] = b"nested"
    archive, manifest = _write_bundle(tmp_path, files)
    staging = tmp_path / "new-staging"
    with pytest.raises((ValueError, RuntimeError, OSError)):
        restore_snapshot(archive, manifest, staging)
    assert not staging.exists()


@pytest.mark.parametrize("root_kind", ["symlink", "empty"])
def test_create_refuses_symlink_or_empty_run_root(
    tmp_path, root_kind
):
    target = tmp_path / "target"
    target.mkdir()
    run_root = tmp_path / "run-root"
    if root_kind == "symlink":
        run_root.symlink_to(target, target_is_directory=True)
    else:
        run_root.mkdir()
    with pytest.raises((ValueError, RuntimeError, OSError)):
        create_snapshot(
            run_root,
            tmp_path / "out",
            app_commit=APP_COMMIT,
            runner_sha256=RUNNER_SHA,
        )


def test_preflight_reports_failed_checks_for_wrong_commit(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    checkpoint = _write_checkpoint(root)
    (root / ".checkout_commit").write_text("c" * 40)
    report = preflight_resume(
        root,
        expected_app_commit=APP_COMMIT,
        expected_checkpoint_sha256=_sha(checkpoint.read_bytes()),
    )


@pytest.mark.parametrize(
    "case",
    [
        "wrong_commit", "wrong_sha", "missing_checkpoint",
        "symlink_component", "absent_present",
    ],
)


def test_preflight_cli_returns_one_for_failed_checks(tmp_path, case):
    root = tmp_path / "run"
    root.mkdir()
    checkpoint = _write_checkpoint(root)
    marker = root / ".checkout_commit"
    marker.write_text("c" * 40 if case == "wrong_commit" else APP_COMMIT)
    expected_sha = _sha(checkpoint.read_bytes())
    args = [
        str(root),
        "--expected-app-commit", APP_COMMIT,
        "--expected-checkpoint-sha256", expected_sha,
    ]
    if case == "wrong_sha":
        args[-1] = "0" * 64
    elif case == "missing_checkpoint":
        checkpoint.unlink()
    elif case == "symlink_component":
        (root / "linked").symlink_to(tmp_path, target_is_directory=True)
        args.extend(["--expect-file", "linked/child"])
    elif case == "absent_present":
        (root / "already-there").write_text("present")
        args.extend(["--expect-absent", "already-there"])

    assert preflight_main(args) == 1
