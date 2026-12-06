from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

from lawless.optimization.pilot_recovery import read_checkpoint


_DEFAULT_CHECKPOINT = "S1/evidence/checkpoint.json"
_DEFAULT_MARKER = ".checkout_commit"
_SHA_RE = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _valid_relative_path(value: str) -> bool:
    """Accept only normalized, non-empty POSIX-relative paths."""
    if not isinstance(value, str) or not value:
        return False
    if "\x00" in value or "\\" in value:
        return False
    if value.startswith("/"):
        return False

    parts = value.split("/")
    if any(part in ("", ".", "..") for part in parts):
        return False
    if parts[0].endswith(":"):
        return False

    parsed = PurePosixPath(value)
    return not parsed.is_absolute() and str(parsed) == value


def _absolute_path_has_symlink(path: Path) -> tuple[bool, str | None]:
    """Inspect every existing component without following symlinks."""
    absolute = Path(os.path.abspath(os.fspath(path)))
    current = Path(absolute.anchor)

    for part in absolute.parts[1:]:
        current = current / part
        try:
            mode = current.lstat().st_mode
        except FileNotFoundError:
            return False, f"path component does not exist: {current}"
        except OSError as exc:
            return False, f"cannot inspect path component {current}: {exc}"

        if current.is_symlink():
            return True, f"symlink path component rejected: {current}"

    return False, None


def _inspect_relative_path(
    root: Path,
    relative_path: str,
) -> tuple[str, Path | None, str | None]:
    """Return (state, path, detail); state is file, directory, missing, or error."""
    if not _valid_relative_path(relative_path):
        return "error", None, "path must be a normalized relative POSIX path"

    current = root
    parts = relative_path.split("/")

    for index, part in enumerate(parts):
        current = current / part
        try:
            info = current.lstat()
        except FileNotFoundError:
            return "missing", current, f"path does not exist: {relative_path}"
        except OSError as exc:
            return "error", current, f"cannot inspect {relative_path}: {exc}"

        if current.is_symlink():
            return "error", current, f"symlink path rejected: {relative_path}"

        if index < len(parts) - 1 and not current.is_dir():
            return "error", current, (
                f"parent component is not a directory: {relative_path}"
            )

    if current.is_file():
        return "file", current, None
    if current.is_dir():
        return "directory", current, None
    return "error", current, f"path is not a regular file or directory: {relative_path}"


def _check(
    checks: list[dict[str, Any]],
    name: str,
    passed: bool,
    detail: str,
) -> None:
    checks.append(
        {
            "name": name,
            "passed": bool(passed),
            "detail": detail,
        }
    )


def _check_marker(
    root: Path,
    root_ok: bool,
    marker_path: str,
    expected_app_commit: str,
    checks: list[dict[str, Any]],
) -> None:
    name = "checkout_commit"

    if not _SHA_RE.fullmatch(expected_app_commit or ""):
        _check(
            checks,
            name,
            False,
            "expected app commit must be a lowercase 40- or 64-character Git SHA",
        )
        return

    if not root_ok:
        _check(checks, name, False, "run root is unavailable or unsafe")
        return

    state, path, detail = _inspect_relative_path(root, marker_path)
    if state != "file" or path is None:
        _check(checks, name, False, detail or "checkout marker is not a regular file")
        return

    try:
        raw = path.read_bytes()
    except OSError as exc:
        _check(checks, name, False, f"cannot read checkout marker: {exc}")
        return

    try:
        marker = raw.decode("ascii")
    except UnicodeDecodeError:
        _check(checks, name, False, "checkout marker is not ASCII")
        return

    # The marker format is a lowercase Git SHA, optionally followed by one LF.
    if marker.endswith("\n"):
        marker = marker[:-1]

    if not _SHA_RE.fullmatch(marker):
        _check(
            checks,
            name,
            False,
            "checkout marker must contain exactly a lowercase 40- or 64-character Git SHA",
        )
        return

    if marker != expected_app_commit:
        _check(
            checks,
            name,
            False,
            f"checkout commit mismatch: expected {expected_app_commit}, found {marker}",
        )
        return

    _check(checks, name, True, "checkout marker matches expected app commit")


def _check_checkpoint(
    root: Path,
    root_ok: bool,
    checkpoint_path: str,
    expected_checkpoint_sha256: str,
    checks: list[dict[str, Any]],
) -> None:
    state, path, detail = (
        _inspect_relative_path(root, checkpoint_path)
        if root_ok
        else ("error", None, "run root is unavailable or unsafe")
    )

    if state != "file" or path is None:
        _check(checks, "checkpoint_file", False, detail or "checkpoint is not a regular file")
        _check(checks, "checkpoint_sha256", False, "checkpoint file is unavailable")
        _check(checks, "checkpoint_valid", False, "checkpoint file is unavailable")
        return

    try:
        checkpoint_bytes = path.read_bytes()
    except OSError as exc:
        message = f"cannot read checkpoint: {exc}"
        _check(checks, "checkpoint_file", False, message)
        _check(checks, "checkpoint_sha256", False, message)
        _check(checks, "checkpoint_valid", False, message)
        return

    _check(checks, "checkpoint_file", True, "checkpoint file exists and is a regular file")

    if not _SHA256_RE.fullmatch(expected_checkpoint_sha256 or ""):
        _check(
            checks,
            "checkpoint_sha256",
            False,
            "expected checkpoint SHA-256 must be 64 lowercase hexadecimal characters",
        )
    else:
        actual_sha256 = hashlib.sha256(checkpoint_bytes).hexdigest()
        if actual_sha256 == expected_checkpoint_sha256:
            _check(checks, "checkpoint_sha256", True, "checkpoint SHA-256 matches")
        else:
            _check(
                checks,
                "checkpoint_sha256",
                False,
                f"checkpoint SHA-256 mismatch: expected {expected_checkpoint_sha256}, found {actual_sha256}",
            )

    try:
        read_checkpoint(path)
    except Exception as exc:
        _check(
            checks,
            "checkpoint_valid",
            False,
            f"project checkpoint validation failed: {type(exc).__name__}: {exc}",
        )
    else:
        _check(checks, "checkpoint_valid", True, "read_checkpoint accepted the checkpoint")


def _check_required_files(
    root: Path,
    root_ok: bool,
    expected_files: Iterable[str],
    checks: list[dict[str, Any]],
) -> None:
    for relative_path in expected_files:
        name = f"required_file:{relative_path}"

        if not root_ok:
            _check(checks, name, False, "run root is unavailable or unsafe")
            continue

        state, _path, detail = _inspect_relative_path(root, relative_path)
        if state == "file":
            _check(checks, name, True, "required file exists and is a regular file")
        else:
            _check(checks, name, False, detail or "required path is not a regular file")


def _check_absent_files(
    root: Path,
    root_ok: bool,
    absent_files: Iterable[str],
    checks: list[dict[str, Any]],
) -> None:
    for relative_path in absent_files:
        name = f"absent_file:{relative_path}"

        if not root_ok:
            _check(checks, name, False, "run root is unavailable or unsafe")
            continue

        state, _path, detail = _inspect_relative_path(root, relative_path)
        if state == "missing":
            _check(checks, name, True, "path is absent")
        elif state in ("file", "directory"):
            _check(checks, name, False, f"path must be absent but exists: {relative_path}")
        else:
            _check(checks, name, False, detail or "could not safely establish absence")


def preflight_resume(
    run_root: str | os.PathLike[str],
    *,
    expected_app_commit: str,
    expected_checkpoint_sha256: str,
    expected_files: Iterable[str] = (),
    absent_files: Iterable[str] = (),
    checkpoint_path: str = _DEFAULT_CHECKPOINT,
    marker_path: str = _DEFAULT_MARKER,
) -> dict[str, Any]:
    """Read-only validation of a restored run root.

    No files are created, modified, or deleted. This is a validation report,
    not authorization to resume an experiment.
    """
    checks: list[dict[str, Any]] = []
    root = Path(run_root)

    symlink_found, symlink_detail = _absolute_path_has_symlink(root)
    if symlink_found:
        root_ok = False
        _check(checks, "run_root", False, symlink_detail or "run root contains a symlink")
    elif symlink_detail is not None:
        root_ok = False
        _check(checks, "run_root", False, symlink_detail)
    elif not root.is_dir():
        root_ok = False
        _check(checks, "run_root", False, "run root does not exist or is not a directory")
    else:
        root_ok = True
        root = Path(os.path.abspath(os.fspath(root)))
        _check(checks, "run_root", True, "run root exists and contains no symlink components")

    _check_marker(
        root,
        root_ok,
        marker_path,
        expected_app_commit,
        checks,
    )
    _check_checkpoint(
        root,
        root_ok,
        checkpoint_path,
        expected_checkpoint_sha256,
        checks,
    )
    _check_required_files(root, root_ok, expected_files, checks)
    _check_absent_files(root, root_ok, absent_files, checks)

    failed_checks = [
        item["name"] for item in checks if not item["passed"]
    ]

    return {
        "ok": not failed_checks,
        "run_root": os.fspath(run_root),
        "checks": checks,
        "failed_checks": failed_checks,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; returns 0 for a clean preflight and 1 for failures."""
    import argparse
    import json

    parser = argparse.ArgumentParser(
        prog="lawless-resume-preflight",
        description="Read-only validation of a restored LAWLESS run root.",
    )
    parser.add_argument("run_root")
    parser.add_argument("--expected-app-commit", required=True)
    parser.add_argument("--expected-checkpoint-sha256", required=True)
    parser.add_argument(
        "--expect-file",
        action="append",
        default=[],
        dest="expected_files",
        help="Relative file path that must exist; may be supplied more than once.",
    )
    parser.add_argument(
        "--expect-absent",
        action="append",
        default=[],
        dest="absent_files",
        help="Relative path that must not exist; may be supplied more than once.",
    )
    parser.add_argument("--checkpoint-path", default=_DEFAULT_CHECKPOINT)
    parser.add_argument("--marker-path", default=_DEFAULT_MARKER)

    args = parser.parse_args(argv)
    result = preflight_resume(
        args.run_root,
        expected_app_commit=args.expected_app_commit,
        expected_checkpoint_sha256=args.expected_checkpoint_sha256,
        expected_files=args.expected_files,
        absent_files=args.absent_files,
        checkpoint_path=args.checkpoint_path,
        marker_path=args.marker_path,
    )
    print(json.dumps(result, sort_keys=True))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
