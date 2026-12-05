"""Command-line interface for LAWLESS run snapshots.

Run from the repository root:

    python -m scripts.run_snapshot create RUN_ROOT OUT_DIR \
        --app-commit COMMIT --runner-sha256 SHA256

    python -m scripts.run_snapshot verify ARCHIVE MANIFEST

    python -m scripts.run_snapshot restore ARCHIVE MANIFEST STAGING_DIR

This module does not import or invoke the experiment runner or orchestrator.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from lawless.optimization.run_snapshot import (
    create_snapshot,
    restore_snapshot,
    verify_snapshot,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run-snapshot",
        description="Create, verify, or restore a LAWLESS run snapshot.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    create_parser = subparsers.add_parser(
        "create",
        help="Create a new immutable snapshot.",
    )
    create_parser.add_argument("run_root", type=Path)
    create_parser.add_argument("out_dir", type=Path)
    create_parser.add_argument(
        "--app-commit",
        required=True,
        help="Exact application Git commit represented by this run.",
    )
    create_parser.add_argument(
        "--runner-sha256",
        required=True,
        help="SHA-256 of the runner source file.",
    )

    verify_parser = subparsers.add_parser(
        "verify",
        help="Verify an archive against its manifest and checkpoint.",
    )
    verify_parser.add_argument("archive", type=Path)
    verify_parser.add_argument("manifest", type=Path)

    restore_parser = subparsers.add_parser(
        "restore",
        help="Restore a verified snapshot into an empty staging directory.",
    )
    restore_parser.add_argument("archive", type=Path)
    restore_parser.add_argument("manifest", type=Path)
    restore_parser.add_argument("staging_dir", type=Path)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "create":
            archive_path, manifest_path = create_snapshot(
                args.run_root,
                args.out_dir,
                app_commit=args.app_commit,
                runner_sha256=args.runner_sha256,
            )
            print(
                json.dumps(
                    {
                        "status": "created",
                        "archive": str(archive_path),
                        "manifest": str(manifest_path),
                    },
                    sort_keys=True,
                )
            )
            return 0

        if args.command == "verify":
            manifest = verify_snapshot(args.archive, args.manifest)
            print(
                json.dumps(
                    {
                        "status": "verified",
                        "snapshot": manifest,
                    },
                    sort_keys=True,
                    default=str,
                )
            )
            return 0

        if args.command == "restore":
            restored_path = restore_snapshot(
                args.archive,
                args.manifest,
                args.staging_dir,
            )
            print(
                json.dumps(
                    {
                        "status": "restored",
                        "staging_dir": str(restored_path),
                    },
                    sort_keys=True,
                )
            )
            return 0

        # argparse's required subparser makes this unreachable.
        parser.error(f"unsupported command: {args.command}")

    except (OSError, ValueError, RuntimeError) as exc:
        print(f"run-snapshot: {exc}", file=sys.stderr)
        return 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
