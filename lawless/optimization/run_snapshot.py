from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

from lawless.optimization.pilot_recovery import read_checkpoint


SNAPSHOT_FORMAT_VERSION = 1
DEFAULT_CHECKPOINT_PATH = "S1/evidence/checkpoint.json"
_HASH_RE = re.compile(r"^[0-9a-f]{64}$")
_SNAPSHOT_RE = re.compile(r"^snapshot-(\d{6,})\.tar\.gz$")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _safe_relative_path(value: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("Snapshot contains an invalid path")
    if "\\" in value or "\x00" in value:
        raise ValueError(f"Unsafe snapshot path: {value!r}")

    path = PurePosixPath(value)
    if path.is_absolute() or value.startswith("/"):
        raise ValueError(f"Absolute snapshot path rejected: {value!r}")
    if any(part in ("", ".", "..") for part in value.split("/")):
        raise ValueError(f"Unsafe snapshot path: {value!r}")
    if path.parts and re.match(r"^[A-Za-z]:", path.parts[0]):
        raise ValueError(f"Drive-qualified snapshot path rejected: {value!r}")

    normalized = path.as_posix()
    if normalized != value:
        raise ValueError(f"Non-canonical snapshot path: {value!r}")
    return normalized


def _inventory_run_root(run_root: Path) -> list[dict[str, Any]]:
    if not run_root.is_dir() or run_root.is_symlink():
        raise ValueError("run_root must be an existing, non-symlink directory")

    files: list[dict[str, Any]] = []
    for path in sorted(run_root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Symlink rejected in run root: {path}")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError(f"Non-regular file rejected: {path}")

        relative = path.relative_to(run_root).as_posix()
        _safe_relative_path(relative)
        stat = path.stat()
        files.append(
            {
                "path": relative,
                "size": stat.st_size,
                "sha256": _sha256_file(path),
                "mode": stat.st_mode & 0o777,
            }
        )

    if not files:
        raise ValueError("Cannot snapshot an empty run root")
    return files


def _find_checkpoint(files: list[dict[str, Any]], checkpoint_path: str) -> dict:
    checkpoint_path = _safe_relative_path(checkpoint_path)
    matches = [item for item in files if item["path"] == checkpoint_path]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one checkpoint at {checkpoint_path!r}"
        )
    return matches[0]


def _validate_checkpoint_file(path: Path) -> None:
    read_checkpoint(path)


def _next_snapshot_paths(out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)

    numbers = []
    for path in out_dir.iterdir():
        match = _SNAPSHOT_RE.match(path.name)
        if match:
            numbers.append(int(match.group(1)))

    number = max(numbers, default=0) + 1
    archive = out_dir / f"snapshot-{number:06d}.tar.gz"
    manifest = out_dir / f"snapshot-{number:06d}.manifest.json"
    return archive, manifest


def _publish_no_replace(source: Path, destination: Path) -> None:
    os.link(source, destination)
    source.unlink()


def create_snapshot(
    run_root: str | Path,
    out_dir: str | Path,
    *,
    app_commit: str,
    runner_sha256: str,
    checkpoint_path: str = DEFAULT_CHECKPOINT_PATH,
) -> tuple[Path, Path]:
    """
    Create an immutable tar.gz snapshot and its JSON sidecar manifest.

    Returns (archive_path, manifest_path).
    """
    # Check the caller-supplied path before resolving it. Resolving first
    # follows symlinks and would hide the fact that run_root was a symlink.
    run_root = Path(run_root).expanduser()
    if run_root.is_symlink():
        raise ValueError("run_root must not be a symlink")
    run_root = run_root.resolve()

    out_dir = Path(out_dir).expanduser().resolve()

    # A snapshot written inside the run root would be inventoried by the next
    # snapshot of the same root, so every generation would embed the previous
    # archive and manifest and the archive would grow without bound.
    if out_dir == run_root or run_root in out_dir.parents:
        raise ValueError(
            "out_dir must be outside the run root, not inside the tree it snapshots"
        )

    if not isinstance(app_commit, str) or not app_commit.strip():
        raise ValueError("app_commit must be a non-empty string")
    if not isinstance(runner_sha256, str) or not _HASH_RE.fullmatch(
        runner_sha256
    ):
        raise ValueError("runner_sha256 must be a lowercase SHA-256 hex digest")

    files = _inventory_run_root(run_root)
    checkpoint = _find_checkpoint(files, checkpoint_path)
    _validate_checkpoint_file(run_root / checkpoint["path"])

    archive_path, manifest_path = _next_snapshot_paths(out_dir)

    archive_fd, archive_tmp_name = tempfile.mkstemp(
        prefix=".snapshot-",
        suffix=".tar.gz.tmp",
        dir=out_dir,
    )
    os.close(archive_fd)
    archive_tmp = Path(archive_tmp_name)

    manifest_fd, manifest_tmp_name = tempfile.mkstemp(
        prefix=".snapshot-",
        suffix=".manifest.tmp",
        dir=out_dir,
    )
    manifest_tmp = Path(manifest_tmp_name)

    try:
        with tarfile.open(
            archive_tmp,
            mode="w:gz",
            format=tarfile.PAX_FORMAT,
        ) as tar:
            for item in files:
                source = run_root / item["path"]
                info = tarfile.TarInfo(item["path"])
                info.size = item["size"]
                info.mode = item["mode"]
                info.mtime = 0
                with source.open("rb") as stream:
                    tar.addfile(info, stream)

        archive_sha256 = _sha256_file(archive_tmp)

        manifest = {
            "format_version": SNAPSHOT_FORMAT_VERSION,
            "snapshot_id": archive_path.stem.removesuffix(".tar"),
            "archive": archive_path.name,
            "archive_size": archive_tmp.stat().st_size,
            "archive_sha256": archive_sha256,
            "app_commit": app_commit,
            "runner_sha256": runner_sha256,
            "checkpoint_path": checkpoint["path"],
            "checkpoint_sha256": checkpoint["sha256"],
            "files": files,
        }

        with os.fdopen(manifest_fd, "wb") as stream:
            stream.write(_canonical_json_bytes(manifest))
            stream.flush()
            os.fsync(stream.fileno())

        _publish_no_replace(archive_tmp, archive_path)
        try:
            _publish_no_replace(manifest_tmp, manifest_path)
        except BaseException:
            archive_path.unlink(missing_ok=True)
            raise

        return archive_path, manifest_path

    except BaseException:
        archive_tmp.unlink(missing_ok=True)
        manifest_tmp.unlink(missing_ok=True)
        raise


def _load_manifest(manifest_path: Path) -> dict[str, Any]:
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("Snapshot manifest unreadable") from exc

    if not isinstance(manifest, dict):
        raise ValueError("Snapshot manifest must be an object")
    if manifest.get("format_version") != SNAPSHOT_FORMAT_VERSION:
        raise ValueError("Unsupported snapshot manifest version")
    return manifest


def _validate_manifest_structure(manifest: dict[str, Any]) -> list[dict]:
    archive_name = manifest.get("archive")
    if not isinstance(archive_name, str) or Path(archive_name).name != archive_name:
        raise ValueError("Invalid archive filename in manifest")

    archive_size = manifest.get("archive_size")
    if type(archive_size) is not int or archive_size < 0:
        raise ValueError("Invalid archive_size in manifest")

    archive_sha = manifest.get("archive_sha256")
    if not isinstance(archive_sha, str) or not _HASH_RE.fullmatch(archive_sha):
        raise ValueError("Invalid archive_sha256 in manifest")

    runner_sha = manifest.get("runner_sha256")
    if not isinstance(runner_sha, str) or not _HASH_RE.fullmatch(runner_sha):
        raise ValueError("Invalid runner_sha256 in manifest")

    if not isinstance(manifest.get("app_commit"), str) or not manifest["app_commit"]:
        raise ValueError("Invalid app_commit in manifest")

    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("Manifest files must be a non-empty list")

    seen = set()
    for item in files:
        if not isinstance(item, dict):
            raise ValueError("Invalid file entry in manifest")

        relative = _safe_relative_path(item.get("path"))
        if relative in seen:
            raise ValueError(f"Duplicate manifest path: {relative}")
        seen.add(relative)

        size = item.get("size")
        if type(size) is not int or size < 0:
            raise ValueError(f"Invalid file size for {relative}")

        digest = item.get("sha256")
        if not isinstance(digest, str) or not _HASH_RE.fullmatch(digest):
            raise ValueError(f"Invalid file SHA-256 for {relative}")

        mode = item.get("mode")
        if type(mode) is not int or mode < 0 or mode > 0o777:
            raise ValueError(f"Invalid file mode for {relative}")

    checkpoint_path = _safe_relative_path(manifest.get("checkpoint_path"))
    checkpoint_entries = [x for x in files if x["path"] == checkpoint_path]
    if len(checkpoint_entries) != 1:
        raise ValueError("Manifest checkpoint entry missing or duplicated")

    if manifest.get("checkpoint_sha256") != checkpoint_entries[0]["sha256"]:
        raise ValueError("Manifest checkpoint hash disagrees with file inventory")

    return files


def _inspect_archive(
    archive_path: Path,
    manifest: dict[str, Any],
) -> list[tuple[tarfile.TarInfo, dict]]:
    expected_files = _validate_manifest_structure(manifest)

    if not archive_path.is_file() or archive_path.is_symlink():
        raise ValueError("Snapshot archive missing or not a regular file")

    if archive_path.name != manifest["archive"]:
        raise ValueError("Archive filename does not match manifest")
    if archive_path.stat().st_size != manifest["archive_size"]:
        raise ValueError("Archive size mismatch")
    if _sha256_file(archive_path) != manifest["archive_sha256"]:
        raise ValueError("Archive SHA-256 mismatch")

    expected_by_path = {item["path"]: item for item in expected_files}
    found = {}

    try:
        with tarfile.open(archive_path, mode="r:gz") as tar:
            members = tar.getmembers()
            for member in members:
                name = _safe_relative_path(member.name)

                if name in found:
                    raise ValueError(f"Duplicate archive member: {name}")
                if not member.isfile():
                    raise ValueError(
                        f"Non-regular archive member rejected: {name}"
                    )
                if member.issym() or member.islnk():
                    raise ValueError(f"Archive link rejected: {name}")
                if name not in expected_by_path:
                    raise ValueError(f"Unexpected archive member: {name}")

                expected = expected_by_path[name]
                if member.size != expected["size"]:
                    raise ValueError(f"Archive member size mismatch: {name}")
                # Restore applies the manifest mode, so the archive must
                # agree with it before verification succeeds.
                if member.mode & 0o777 != expected["mode"]:
                    raise ValueError(f"Archive member mode mismatch: {name}")
                found[name] = (member, expected)

            if set(found) != set(expected_by_path):
                missing = sorted(set(expected_by_path) - set(found))
                raise ValueError(f"Archive members missing: {missing}")

            for name, (member, expected) in found.items():
                stream = tar.extractfile(member)
                if stream is None:
                    raise ValueError(f"Unable to read archive member: {name}")

                digest = hashlib.sha256()
                size = 0
                with stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        size += len(chunk)
                        digest.update(chunk)

                if size != expected["size"]:
                    raise ValueError(f"Extracted size mismatch: {name}")
                if digest.hexdigest() != expected["sha256"]:
                    raise ValueError(f"File SHA-256 mismatch: {name}")

            return [(member, expected) for member, expected in found.values()]

    except (tarfile.TarError, OSError, EOFError) as exc:
        raise ValueError("Snapshot archive unreadable") from exc


def verify_snapshot(
    archive: str | Path,
    manifest: str | Path,
) -> dict[str, Any]:
    archive_path = Path(archive)
    manifest_path = Path(manifest)
    record = _load_manifest(manifest_path)

    _inspect_archive(archive_path, record)

    checkpoint_item = next(
        item for item in record["files"]
        if item["path"] == record["checkpoint_path"]
    )

    with tarfile.open(archive_path, mode="r:gz") as tar:
        member = next(
            item for item in tar.getmembers()
            if item.name == record["checkpoint_path"]
        )
        stream = tar.extractfile(member)
        if stream is None:
            raise ValueError("Checkpoint member unreadable")

        with tempfile.TemporaryDirectory(prefix="lawless-snapshot-verify-") as tmp:
            checkpoint_tmp = Path(tmp) / "checkpoint.json"
            with checkpoint_tmp.open("wb") as output:
                shutil.copyfileobj(stream, output)
            if _sha256_file(checkpoint_tmp) != checkpoint_item["sha256"]:
                raise ValueError("Checkpoint SHA-256 mismatch")
            _validate_checkpoint_file(checkpoint_tmp)

    return record


def restore_snapshot(
    archive: str | Path,
    manifest: str | Path,
    staging_dir: str | Path,
) -> Path:
    archive_path = Path(archive)
    manifest_path = Path(manifest)
    staging_dir = Path(staging_dir)

    if staging_dir.is_symlink():
        raise ValueError("Staging directory must not be a symlink")
    if staging_dir.exists():
        if not staging_dir.is_dir():
            raise ValueError("Staging target exists and is not a directory")
        if any(staging_dir.iterdir()):
            raise ValueError("Refusing to overwrite a non-empty staging directory")

    record = verify_snapshot(archive_path, manifest_path)
    members = _inspect_archive(archive_path, record)

    created_root = not staging_dir.exists()
    staging_dir.mkdir(parents=True, exist_ok=True)
    created_files: list[Path] = []

    try:
        with tarfile.open(archive_path, mode="r:gz") as tar:
            for member, expected in members:
                relative = _safe_relative_path(member.name)
                destination = staging_dir.joinpath(*PurePosixPath(relative).parts)

                parent = destination.parent
                parent.mkdir(parents=True, exist_ok=True)

                current = staging_dir
                for part in PurePosixPath(relative).parts[:-1]:
                    current = current / part
                    if current.is_symlink():
                        raise ValueError("Symlink encountered in staging path")

                if destination.exists() or destination.is_symlink():
                    raise ValueError(f"Refusing to overwrite restored file: {relative}")

                source = tar.extractfile(member)
                if source is None:
                    raise ValueError(f"Archive member unreadable: {relative}")

                flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
                if hasattr(os, "O_NOFOLLOW"):
                    flags |= os.O_NOFOLLOW
                fd = os.open(destination, flags, expected["mode"])
                created_files.append(destination)

                with os.fdopen(fd, "wb") as output, source:
                    shutil.copyfileobj(source, output)
                    output.flush()
                    os.fsync(output.fileno())

                if destination.stat().st_size != expected["size"]:
                    raise ValueError(f"Restored size mismatch: {relative}")
                if _sha256_file(destination) != expected["sha256"]:
                    raise ValueError(f"Restored SHA-256 mismatch: {relative}")

                os.chmod(destination, expected["mode"])

        checkpoint = staging_dir / record["checkpoint_path"]
        _validate_checkpoint_file(checkpoint)

        if _sha256_file(checkpoint) != record["checkpoint_sha256"]:
            raise ValueError("Restored checkpoint SHA-256 mismatch")

        return staging_dir

    except BaseException:
        for path in reversed(created_files):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass

        if created_root:
            shutil.rmtree(staging_dir, ignore_errors=True)
        else:
            for directory in sorted(
                (p for p in staging_dir.rglob("*") if p.is_dir()),
                key=lambda p: len(p.parts),
                reverse=True,
            ):
                try:
                    directory.rmdir()
                except OSError:
                    pass
        raise
