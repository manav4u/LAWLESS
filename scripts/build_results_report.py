#!/usr/bin/env python3
"""Build reproducible reports from verified LAWLESS comparison evidence."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from lawless.optimization.results_report import (
    build_results_report,
)


def parse_commit(value):
    if "=" not in value:
        raise argparse.ArgumentTypeError(
            "Expected NAME=COMMIT"
        )

    name, commit = value.split("=", 1)

    if not name.strip() or not commit.strip():
        raise argparse.ArgumentTypeError(
            "Both commit name and commit reference are required"
        )

    return name.strip(), commit.strip()


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Build deterministic CSV, Markdown and SVG "
            "reports from verified comparison evidence."
        )
    )

    parser.add_argument(
        "--evidence",
        required=True,
        type=Path,
        help="Comparison evidence directory",
    )

    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Results report output directory",
    )

    parser.add_argument(
        "--gpu-report",
        type=Path,
        default=None,
        help="Optional integrity-verified GPU validation JSON",
    )

    parser.add_argument(
        "--source-commit",
        action="append",
        type=parse_commit,
        default=[],
        metavar="NAME=COMMIT",
        help="Producer commit reference; repeatable",
    )

    args = parser.parse_args(argv)

    commits = dict(args.source_commit)

    if len(commits) != len(args.source_commit):
        parser.error("Duplicate source commit names")

    try:
        result = build_results_report(
            args.evidence,
            args.output,
            gpu_report=args.gpu_report,
            source_commits=commits,
        )

    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        print(
            f"ERROR: results report generation failed: {exc}",
            file=sys.stderr,
        )
        return 1

    print("Results report generated successfully.")
    print(f"Output directory: {result['output_dir']}")

    for filename in result["files"]:
        print(f"  {filename}")

    print(f"  results_manifest.json")
    print(
        "Integrity verification: "
        f"{result['verification']['files_verified']} files verified"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
