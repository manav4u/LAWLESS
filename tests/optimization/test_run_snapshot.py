from __future__ import annotations

import hashlib
import json
import tarfile
from pathlib import Path
from io import BytesIO

import pytest

from lawless.optimization.pilot_recovery import atomic_write_checkpoint
from lawless.optimization.run_snapshot import (
    create_snapshot,
    restore_snapshot,
    verify_snapshot,
)


APP_COMMIT = "4949c1531d156ad7d1425af184b18aecb263833f"
RUNNER_SHA256 = hashlib.sha256(b"runner source fixture").hexdigest()
CHECKPOINT_RELATIVE = "S1/evidence/checkpoint.json"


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
            "experiment_id": "snapshot-test",
            "checkout_commit": APP_COMMIT,
            "generation": 4,
            "receipts": [
                {
                    "method": "GA",
                    "generation": 3,
                    "candidate_index": 0,
                    "seed": 7,
                    "success": True,
                    "steps": 2400,
                }
            ],
        },
    )

    (root / ".checkout_commit").write_text(
        APP_COMMIT + "\n",
        encoding="utf-8",
    )
    (evidence / "notes.json").write_text(
        '{"status":"fixture"}',
        encoding="utf-8",
    )
    return root


def create_fixture_snapshot(tmp_path: Path):
    run_root = make_run_root(tmp_path)
    out_dir = tmp_path / "snapshots"

    archive, manifest = create_snapshot(
        run_root,
        out_dir,
        app_commit=APP_COMMIT,
        runner_sha256=RUNNER_SHA256,
    )
    return run_root, archive, manifest


def load_manifest(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_manifest(path: Path, manifest: dict) -> None:
    path.write_text(
        json.dumps(
            manifest,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def rewrite_tar_member(
    archive: Path,
    member_to_replace: str,
    replacement_bytes: bytes | None = None,
    *,
    extra_member: tarfile.TarInfo | None = None,
    extra_bytes: bytes | None = None,
) -> None:
    temporary = archive.with_suffix(".rewritten.tar.gz")

    with tarfile.open(archive, "r:gz") as source:
        members = source.getmembers()
        with tarfile.open(temporary, "w:gz") as target:
            for member in members:
                if member.name == member_to_replace and replacement_bytes is not None:
                    info = tarfile.TarInfo(member.name)
                    info.size = len(replacement_bytes)
                    info.mode = member.mode
                    target.addfile(info, BytesIO(replacement_bytes))
                else:
                    stream = source.extractfile(member)
                    if stream is None:
                        raise AssertionError(
                            f"Could not read fixture member {member.name}"
                        )
                    target.addfile(member, stream)

            if extra_member is not None:
                data = extra_bytes or b""
                extra_member.size = len(data)
                target.addfile(extra_member, BytesIO(data))

    temporary.replace(archive)


def refresh_archive_integrity_fields(
    archive: Path,
    manifest_path: Path,
) -> dict:
    manifest = load_manifest(manifest_path)
    manifest["archive_size"] = archive.stat().st_size
    manifest["archive_sha256"] = sha256_file(archive)
    write_manifest(manifest_path, manifest)
    return manifest


def test_create_verify_and_restore_happy_path(tmp_path):
    run_root, archive, manifest_path = create_fixture_snapshot(tmp_path)

    assert archive.is_file()
    assert manifest_path.is_file()

    manifest = verify_snapshot(archive, manifest_path)
    assert manifest["app_commit"] == APP_COMMIT
    assert manifest["runner_sha256"] == RUNNER_SHA256
    assert manifest["checkpoint_path"] == CHECKPOINT_RELATIVE
    assert manifest["checkpoint_sha256"] == sha256_file(
        run_root / CHECKPOINT_RELATIVE
    )
    assert manifest["archive_sha256"] == sha256_file(archive)

    inventory = {item["path"]: item for item in manifest["files"]}
    assert ".checkout_commit" in inventory
    assert CHECKPOINT_RELATIVE in inventory
    assert "S1/evidence/notes.json" in inventory

    restored = tmp_path / "restored-run"
    result = restore_snapshot(archive, manifest_path, restored)

    assert result == restored
    assert (restored / ".checkout_commit").read_text(encoding="utf-8") == (
        APP_COMMIT + "\n"
    )
    assert sha256_file(restored / CHECKPOINT_RELATIVE) == (
        manifest["checkpoint_sha256"]
    )
    assert (restored / "S1/evidence/notes.json").read_text(
        encoding="utf-8"
    ) == '{"status":"fixture"}'


def test_snapshot_versioning_never_overwrites(tmp_path):
    run_root = make_run_root(tmp_path)
    out_dir = tmp_path / "snapshots"

    first = create_snapshot(
        run_root,
        out_dir,
        app_commit=APP_COMMIT,
        runner_sha256=RUNNER_SHA256,
    )
    first_archive_bytes = first[0].read_bytes()

    second = create_snapshot(
        run_root,
        out_dir,
        app_commit=APP_COMMIT,
        runner_sha256=RUNNER_SHA256,
    )

    assert first[0].name == "snapshot-000001.tar.gz"
    assert second[0].name == "snapshot-000002.tar.gz"
    assert first[0].read_bytes() == first_archive_bytes
    assert first[1].is_file()
    assert second[1].is_file()


def test_tampered_archive_is_rejected(tmp_path):
    _, archive, manifest = create_fixture_snapshot(tmp_path)

    data = bytearray(archive.read_bytes())
    data[len(data) // 2] ^= 0x01
    archive.write_bytes(data)

    with pytest.raises(ValueError, match="Archive"):
        verify_snapshot(archive, manifest)


def test_tampered_file_is_rejected_even_if_archive_hash_is_refreshed(tmp_path):
    _, archive, manifest_path = create_fixture_snapshot(tmp_path)

    target = "S1/evidence/notes.json"

    # Same byte length as the original '{"status":"fixture"}'.
    # This passes the archive member size check and exercises SHA-256.
    replacement = b'{"status":"changed"}'
    assert len(replacement) == len(b'{"status":"fixture"}')

    rewrite_tar_member(
        archive,
        target,
        replacement_bytes=replacement,
    )
    refresh_archive_integrity_fields(archive, manifest_path)

    with pytest.raises(ValueError, match="File SHA-256 mismatch"):
        verify_snapshot(archive, manifest_path)


def test_path_traversal_member_is_rejected(tmp_path):
    _, archive, manifest_path = create_fixture_snapshot(tmp_path)

    manifest = load_manifest(manifest_path)
    traversal_name = "../escape.txt"
    traversal_bytes = b"escape"

    manifest["files"].append(
        {
            "path": traversal_name,
            "size": len(traversal_bytes),
            "sha256": hashlib.sha256(traversal_bytes).hexdigest(),
            "mode": 0o644,
        }
    )

    info = tarfile.TarInfo(traversal_name)
    rewrite_tar_member(
        archive,
        member_to_replace="",
        extra_member=info,
        extra_bytes=traversal_bytes,
    )

    manifest["archive_size"] = archive.stat().st_size
    manifest["archive_sha256"] = sha256_file(archive)
    write_manifest(manifest_path, manifest)

    with pytest.raises(ValueError, match="Unsafe snapshot path"):
        verify_snapshot(archive, manifest_path)


def test_symlink_member_is_rejected(tmp_path):
    _, archive, manifest_path = create_fixture_snapshot(tmp_path)

    link_name = "S1/evidence/link.json"
    manifest = load_manifest(manifest_path)
    manifest["files"].append(
        {
            "path": link_name,
            "size": 0,
            "sha256": hashlib.sha256(b"").hexdigest(),
            "mode": 0o777,
        }
    )

    link = tarfile.TarInfo(link_name)
    link.type = tarfile.SYMTYPE
    link.linkname = "../../outside.json"

    rewrite_tar_member(
        archive,
        member_to_replace="",
        extra_member=link,
    )

    manifest["archive_size"] = archive.stat().st_size
    manifest["archive_sha256"] = sha256_file(archive)
    write_manifest(manifest_path, manifest)

    with pytest.raises(ValueError, match="Non-regular archive member rejected"):
        verify_snapshot(archive, manifest_path)


def test_restore_refuses_non_empty_existing_target(tmp_path):
    _, archive, manifest = create_fixture_snapshot(tmp_path)

    target = tmp_path / "existing-run"
    target.mkdir()
    sentinel = target / "do-not-touch.txt"
    sentinel.write_text("preserve me", encoding="utf-8")

    with pytest.raises(ValueError, match="non-empty"):
        restore_snapshot(archive, manifest, target)

    assert sentinel.read_text(encoding="utf-8") == "preserve me"


def test_missing_checkpoint_is_rejected_during_creation(tmp_path):
    run_root = tmp_path / "run"
    run_root.mkdir()
    (run_root / ".checkout_commit").write_text(
        APP_COMMIT + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Expected exactly one checkpoint"):
        create_snapshot(
            run_root,
            tmp_path / "snapshots",
            app_commit=APP_COMMIT,
            runner_sha256=RUNNER_SHA256,
        )


def test_invalid_checkpoint_payload_is_rejected_during_creation(tmp_path):
    run_root = make_run_root(tmp_path)
    checkpoint = run_root / CHECKPOINT_RELATIVE
    checkpoint.write_text(
        '{"schema_version":1,"payload":{},"payload_sha256":"bad"}',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Checkpoint integrity mismatch"):
        create_snapshot(
            run_root,
            tmp_path / "snapshots",
            app_commit=APP_COMMIT,
            runner_sha256=RUNNER_SHA256,
        )


def test_run_root_symlink_is_rejected(tmp_path):
    real_root = make_run_root(tmp_path)
    symlink_root = tmp_path / "run-link"
    symlink_root.symlink_to(real_root, target_is_directory=True)

    with pytest.raises(ValueError, match="run_root"):
        create_snapshot(
            symlink_root,
            tmp_path / "snapshots",
            app_commit=APP_COMMIT,
            runner_sha256=RUNNER_SHA256,
        )


def test_symlink_inside_run_root_is_rejected(tmp_path):
    run_root = make_run_root(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    (run_root / "external-link").symlink_to(outside)

    with pytest.raises(ValueError, match="Symlink rejected"):
        create_snapshot(
            run_root,
            tmp_path / "snapshots",
            app_commit=APP_COMMIT,
            runner_sha256=RUNNER_SHA256,
        )


def test_restore_rejects_manifest_checkpoint_hash_mismatch(tmp_path):
    _, archive, manifest_path = create_fixture_snapshot(tmp_path)
    manifest = load_manifest(manifest_path)
    manifest["checkpoint_sha256"] = "0" * 64
    write_manifest(manifest_path, manifest)

    with pytest.raises(ValueError, match="checkpoint hash disagrees"):
        restore_snapshot(archive, manifest_path, tmp_path / "restored")


@pytest.mark.parametrize("relative", [None, "snapshots", "S1/snapshots"])
def test_create_snapshot_rejects_output_inside_run_root(tmp_path, relative):
    """A snapshot must never be written into the tree it snapshots.

    Otherwise the next snapshot inventories the previous archive and manifest,
    so each generation embeds the one before it and the archive grows without
    bound.
    """
    run_root = make_run_root(tmp_path)
    out_dir = run_root if relative is None else run_root / relative

    with pytest.raises(ValueError, match="out_dir must be outside the run root"):
        create_snapshot(
            run_root,
            out_dir,
            app_commit=APP_COMMIT,
            runner_sha256=RUNNER_SHA256,
        )

    if relative is not None:
        assert not out_dir.exists()
    assert sorted(p.name for p in run_root.iterdir()) == [".checkout_commit", "S1"]


def test_create_snapshot_rejects_output_symlinked_into_run_root(tmp_path):
    run_root = make_run_root(tmp_path)
    inside = run_root / "snapshots"
    inside.mkdir()
    link = tmp_path / "linked-snapshots"
    link.symlink_to(inside, target_is_directory=True)

    with pytest.raises(ValueError, match="out_dir must be outside the run root"):
        create_snapshot(
            run_root,
            link,
            app_commit=APP_COMMIT,
            runner_sha256=RUNNER_SHA256,
        )

    assert list(inside.iterdir()) == []


def test_create_snapshot_allows_output_beside_run_root(tmp_path):
    run_root = make_run_root(tmp_path)
    out_dir = tmp_path / "run-snapshots"

    archive, manifest = create_snapshot(
        run_root,
        out_dir,
        app_commit=APP_COMMIT,
        runner_sha256=RUNNER_SHA256,
    )

    assert archive.parent == out_dir
    assert manifest.parent == out_dir
    record = load_manifest(manifest)
    assert [item["path"] for item in record["files"]] == [
        ".checkout_commit",
        "S1/evidence/checkpoint.json",
        "S1/evidence/notes.json",
    ]
