"""Adversarial tests for snapshot file-mode verification.

``verify_snapshot`` documents that it validates the manifest inventory against
the archive it hashes. File modes are part of that inventory and
``restore_snapshot`` applies them with ``chmod``, so a mode disagreement
between the manifest and the archive must fail verification instead of
reaching the restored tree.
"""

from __future__ import annotations

import hashlib
import json
import os
import tarfile
from io import BytesIO
from pathlib import Path

import pytest

from lawless.optimization.pilot_recovery import atomic_write_checkpoint
from lawless.optimization.run_snapshot import (
    create_snapshot,
    restore_snapshot,
    verify_snapshot,
)


APP_COMMIT = "4949c1531d156ad7d1425af184b18aecb263833f"
RUNNER_SHA256 = hashlib.sha256(b"runner source fixture").hexdigest()
NOTES = "S1/evidence/notes.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_run_root(tmp_path: Path) -> Path:
    root = tmp_path / "run"
    evidence = root / "S1" / "evidence"
    evidence.mkdir(parents=True)

    atomic_write_checkpoint(
        evidence / "checkpoint.json",
        {
            "experiment_id": "snapshot-mode-test",
            "checkout_commit": APP_COMMIT,
            "generation": 1,
            "receipts": [],
        },
    )
    (root / ".checkout_commit").write_text(APP_COMMIT + "\n", encoding="utf-8")
    (evidence / "notes.json").write_text('{"note": 1}\n', encoding="utf-8")
    os.chmod(evidence / "notes.json", 0o640)
    return root


def build_snapshot(tmp_path: Path) -> tuple[Path, Path]:
    root = make_run_root(tmp_path)
    return create_snapshot(
        root,
        tmp_path / "out",
        app_commit=APP_COMMIT,
        runner_sha256=RUNNER_SHA256,
    )


def read_manifest(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_manifest(path: Path, record: dict) -> None:
    path.write_text(
        json.dumps(record, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )


def manifest_entry(record: dict, relative: str) -> dict:
    matches = [item for item in record["files"] if item["path"] == relative]
    assert len(matches) == 1
    return matches[0]


def set_manifest_mode(manifest: Path, relative: str, mode: int) -> None:
    record = read_manifest(manifest)
    manifest_entry(record, relative)["mode"] = mode
    write_manifest(manifest, record)


def rewrite_archive_mode(archive: Path, manifest: Path, relative: str, mode: int) -> None:
    """Rebuild the archive with one member mode changed and refresh its hashes."""
    record = read_manifest(manifest)

    with tarfile.open(archive, "r:gz") as tar:
        entries = [
            (member, tar.extractfile(member).read())
            for member in tar.getmembers()
        ]

    rebuilt = archive.with_name(archive.name + ".rebuilt")
    with tarfile.open(rebuilt, "w:gz", format=tarfile.PAX_FORMAT) as out:
        for member, data in entries:
            info = tarfile.TarInfo(member.name)
            info.size = len(data)
            info.mtime = member.mtime
            info.mode = mode if member.name == relative else member.mode & 0o777
            out.addfile(info, BytesIO(data))

    os.replace(rebuilt, archive)

    record["archive_size"] = archive.stat().st_size
    record["archive_sha256"] = sha256_file(archive)
    write_manifest(manifest, record)


def test_untampered_snapshot_verifies(tmp_path: Path) -> None:
    archive, manifest = build_snapshot(tmp_path)

    record = verify_snapshot(archive, manifest)

    assert record["archive_sha256"] == sha256_file(archive)


def test_verify_rejects_manifest_mode_disagreement(tmp_path: Path) -> None:
    archive, manifest = build_snapshot(tmp_path)
    set_manifest_mode(manifest, NOTES, 0o777)

    with pytest.raises(ValueError, match="mode mismatch"):
        verify_snapshot(archive, manifest)


def test_verify_rejects_archive_mode_disagreement(tmp_path: Path) -> None:
    archive, manifest = build_snapshot(tmp_path)
    # The archive still matches the manifest's own archive hash, so only the
    # per-file mode comparison can detect the disagreement.
    rewrite_archive_mode(archive, manifest, NOTES, 0o777)

    with pytest.raises(ValueError, match="mode mismatch"):
        verify_snapshot(archive, manifest)


def test_restore_refuses_mode_tamper_and_writes_nothing(tmp_path: Path) -> None:
    archive, manifest = build_snapshot(tmp_path)
    set_manifest_mode(manifest, NOTES, 0o777)
    staging = tmp_path / "restore"

    with pytest.raises(ValueError, match="mode mismatch"):
        restore_snapshot(archive, manifest, staging)

    assert not staging.exists()


def test_restore_preserves_exact_modes(tmp_path: Path) -> None:
    root = make_run_root(tmp_path)
    evidence = root / "S1" / "evidence"
    for name, mode in (("a600.bin", 0o600), ("a640.bin", 0o640), ("a755.bin", 0o755)):
        path = evidence / name
        path.write_text("x\n", encoding="utf-8")
        os.chmod(path, mode)

    archive, manifest = create_snapshot(
        root,
        tmp_path / "out",
        app_commit=APP_COMMIT,
        runner_sha256=RUNNER_SHA256,
    )
    staging = tmp_path / "restore"

    restore_snapshot(archive, manifest, staging)

    for relative, mode in (
        (NOTES, 0o640),
        ("S1/evidence/a600.bin", 0o600),
        ("S1/evidence/a640.bin", 0o640),
        ("S1/evidence/a755.bin", 0o755),
    ):
        restored = staging / relative
        assert restored.stat().st_mode & 0o777 == mode
