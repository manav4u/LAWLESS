"""Keep the Drive-free snapshot runbook synchronized with both CLIs."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pytest

from lawless.optimization.resume_preflight import main as preflight_main
from scripts.run_snapshot import _build_parser


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
RUNBOOK_PATH = REPOSITORY_ROOT / "docs" / "DRIVE_FREE_SNAPSHOT_RUNBOOK.md"

_FLAG_RE = re.compile(r"(?<![\w-])(?:--[a-z][a-z0-9-]*|-[a-z])")


def _snapshot_subparsers() -> dict[str, argparse.ArgumentParser]:
    parser = _build_parser()

    subparser_action = next(
        action
        for action in parser._actions
        if isinstance(action, argparse._SubParsersAction)
    )

    return subparser_action.choices


def _parser_flags(parser: argparse.ArgumentParser) -> set[str]:
    return {
        option
        for action in parser._actions
        for option in action.option_strings
    }


def _preflight_flags(capsys: pytest.CaptureFixture[str]) -> set[str]:
    with pytest.raises(SystemExit) as exc_info:
        preflight_main(["--help"])

    assert exc_info.value.code == 0

    help_output = capsys.readouterr().out
    return set(_FLAG_RE.findall(help_output))


def _read_runbook() -> str:
    assert RUNBOOK_PATH.is_file(), (
        f"Runbook does not exist: {RUNBOOK_PATH}"
    )
    return RUNBOOK_PATH.read_text(encoding="utf-8")


def _documented_flags(document: str) -> set[str]:
    return set(_FLAG_RE.findall(document))


def test_snapshot_subcommands_match_documented_flags() -> None:
    document = _read_runbook()

    documented = _documented_flags(document)

    subparsers = _snapshot_subparsers()

    assert set(subparsers) == {"create", "verify", "restore"}

    actual_flags = set().union(
        *(_parser_flags(parser) for parser in subparsers.values())
    )

    missing = actual_flags - documented
    assert not missing, (
        "Snapshot CLI flags missing from the runbook: "
        f"{sorted(missing)}"
    )


@pytest.mark.parametrize(
    "command",
    ["create", "verify", "restore"],
)
def test_each_snapshot_command_flags_are_documented(
    command: str,
) -> None:
    document = _read_runbook()

    subparsers = _snapshot_subparsers()
    documented = _documented_flags(document)
    actual = _parser_flags(subparsers[command])

    missing = actual - documented


    assert not missing, (
        f"Snapshot {command!r} flags missing from the runbook: "
        f"{sorted(missing)}"
    )


def test_resume_preflight_flags_match_documented_flags(
    capsys: pytest.CaptureFixture[str],
) -> None:
    document = _read_runbook()

    actual = _preflight_flags(capsys)
    documented = _documented_flags(document)

    missing = actual - documented

    assert not missing, (
        "Resume-preflight CLI flags missing from the runbook: "
        f"{sorted(missing)}"
    )
