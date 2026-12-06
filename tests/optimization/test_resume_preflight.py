from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from lawless.optimization import resume_preflight


APP_COMMIT = "a" * 40
CHECKPOINT_BYTES = b'{"fixture_checkpoint":true}\n'
CHECKPOINT_SHA256 = hashlib.sha256(CHECKPOINT_BYTES).hexdigest()


def _strict_test_checkpoint_reader(path: Path):
    """Test double for the project read_checkpoint interface."""
    raw = path.read_bytes()
    data = json.loads(raw.decode("utf-8"))
    if data != {"fixture_checkpoint": True}:
        raise ValueError("fixture checkpoint payload rejected")
    return data


@pytest.fixture
def run_root(tmp_path, monkeypatch):
    root = tmp_path / "restored-run"
    checkpoint = root / "S1" / "evidence" / "checkpoint.json"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(CHECKPOINT_BYTES)
    (root / ".checkout_commit").write_text(APP_COMMIT + "\n", encoding="ascii")
    (root / "receipts").mkdir()
    (root / "receipts" / "receipt-001.json").write_text(
        '{"receipt":1}\n',
        encoding="utf-8",
    )

    monkeypatch.setattr(
        resume_preflight,
        "read_checkpoint",
        _strict_test_checkpoint_reader,
    )
    return root


def _preflight(root: Path, **overrides):
    args = {
        "expected_app_commit": APP_COMMIT,
        "expected_checkpoint_sha256": CHECKPOINT_SHA256,
        "expected_files": ["receipts/receipt-001.json"],
        "absent_files": ["S1/evidence/DO_NOT_EXIST"],
    }
    args.update(overrides)
    return resume_preflight.preflight_resume(root, **args)


def _failed_names(result: dict) -> set[str]:
    return set(result["failed_checks"])


def test_preflight_passes_for_valid_restored_run(run_root):
    result = _preflight(run_root)

    assert result["ok"] is True
    assert result["failed_checks"] == []
    assert all(check["passed"] for check in result["checks"])
    assert {
        "run_root",
        "checkout_commit",
        "checkpoint_file",
        "checkpoint_sha256",
        "checkpoint_valid",
        "required_file:receipts/receipt-001.json",
        "absent_file:S1/evidence/DO_NOT_EXIST",
    } == {check["name"] for check in result["checks"]}


def test_wrong_checkout_commit_fails_only_commit_check(run_root):
    result = _preflight(run_root, expected_app_commit="b" * 40)

    assert result["ok"] is False
    assert _failed_names(result) == {"checkout_commit"}


@pytest.mark.parametrize(
    "marker_contents",
    [
        "not-a-git-sha\n",
        "A" * 40 + "\n",
        "a" * 39 + "\n",
        "a" * 40 + " extra\n",
        "",
    ],
)
def test_malformed_checkout_marker_is_rejected(run_root, marker_contents):
    (run_root / ".checkout_commit").write_text(
        marker_contents,
        encoding="ascii",
    )

    result = _preflight(run_root)

    assert result["ok"] is False
    assert "checkout_commit" in _failed_names(result)


def test_wrong_checkpoint_sha_fails_sha_check(run_root):
    result = _preflight(run_root, expected_checkpoint_sha256="0" * 64)

    assert result["ok"] is False
    assert _failed_names(result) == {"checkpoint_sha256"}


def test_tampered_checkpoint_fails_project_validation_even_with_matching_sha(
    run_root,
):
    checkpoint = run_root / "S1" / "evidence" / "checkpoint.json"
    tampered = b'{"fixture_checkpoint":false}\n'
    checkpoint.write_bytes(tampered)

    result = _preflight(
        run_root,
        expected_checkpoint_sha256=hashlib.sha256(tampered).hexdigest(),
    )

    assert result["ok"] is False
    assert _failed_names(result) == {"checkpoint_valid"}


def test_missing_required_file_is_reported(run_root):
    result = _preflight(
        run_root,
        expected_files=[
            "receipts/receipt-001.json",
            "receipts/missing.json",
        ],
    )

    assert result["ok"] is False
    assert "required_file:receipts/missing.json" in _failed_names(result)


def test_present_forbidden_file_is_reported(run_root):
    (run_root / "S1" / "evidence" / "unexpected.tmp").write_text(
        "unexpected",
        encoding="utf-8",
    )

    result = _preflight(
        run_root,
        absent_files=["S1/evidence/unexpected.tmp"],
    )

    assert result["ok"] is False
    assert "absent_file:S1/evidence/unexpected.tmp" in _failed_names(result)


@pytest.mark.parametrize(
    "symlink_target",
    [
        ".checkout_commit",
        "S1/evidence/checkpoint.json",
        "receipts/receipt-001.json",
    ],
)
def test_symlinked_required_paths_are_rejected(run_root, symlink_target):
    target = run_root / symlink_target
    original = target.with_name(target.name + ".real")
    target.rename(original)
    target.symlink_to(original)

    result = _preflight(run_root)

    assert result["ok"] is False
    assert any(
        not check["passed"] and "symlink" in check["detail"].lower()
        for check in result["checks"]
    )


def test_symlinked_run_root_is_rejected(tmp_path, run_root):
    link = tmp_path / "run-root-link"
    link.symlink_to(run_root, target_is_directory=True)

    result = _preflight(link)

    assert result["ok"] is False
    assert "run_root" in _failed_names(result)


def test_symlinked_parent_of_run_root_is_rejected(tmp_path, run_root):
    parent_link = tmp_path / "parent-link"
    parent_link.symlink_to(run_root.parent, target_is_directory=True)

    linked_root = parent_link / run_root.name
    result = _preflight(linked_root)

    assert result["ok"] is False
    assert "run_root" in _failed_names(result)


@pytest.mark.parametrize(
    "unsafe_path",
    [
        "../outside.json",
        "/absolute/path",
        "receipts//double-separator.json",
        r"receipts\windows-path.json",
    ],
)
def test_unsafe_expected_relative_paths_fail_closed(run_root, unsafe_path):
    result = _preflight(run_root, expected_files=[unsafe_path])

    assert result["ok"] is False
    assert f"required_file:{unsafe_path}" in _failed_names(result)


def test_missing_checkpoint_returns_failures_without_raising(run_root):
    (run_root / "S1" / "evidence" / "checkpoint.json").unlink()

    result = _preflight(run_root)

    assert result["ok"] is False
    assert {
        "checkpoint_file",
        "checkpoint_sha256",
        "checkpoint_valid",
    }.issubset(_failed_names(result))


def test_missing_checkout_marker_returns_failure_without_raising(run_root):
    (run_root / ".checkout_commit").unlink()

    result = _preflight(run_root)

    assert result["ok"] is False
    assert "checkout_commit" in _failed_names(result)


def test_cli_prints_structured_result_and_returns_success(
    monkeypatch,
    capsys,
    run_root,
):
    expected_result = {
        "ok": True,
        "run_root": str(run_root),
        "checks": [],
        "failed_checks": [],
    }

    def fake_preflight(actual_root, **kwargs):
        assert actual_root == str(run_root)
        assert kwargs["expected_app_commit"] == APP_COMMIT
        assert kwargs["expected_checkpoint_sha256"] == CHECKPOINT_SHA256
        assert kwargs["expected_files"] == ["receipts/receipt-001.json"]
        assert kwargs["absent_files"] == ["S1/evidence/absent.json"]
        return expected_result

    monkeypatch.setattr(
        resume_preflight,
        "preflight_resume",
        fake_preflight,
    )

    result = resume_preflight.main(
        [
            str(run_root),
            "--expected-app-commit",
            APP_COMMIT,
            "--expected-checkpoint-sha256",
            CHECKPOINT_SHA256,
            "--expect-file",
            "receipts/receipt-001.json",
            "--expect-absent",
            "S1/evidence/absent.json",
        ]
    )

    assert result == 0
    assert json.loads(capsys.readouterr().out) == expected_result


def test_cli_returns_nonzero_for_failed_preflight(
    monkeypatch,
    capsys,
    run_root,
):
    expected_result = {
        "ok": False,
        "run_root": str(run_root),
        "checks": [
            {
                "name": "checkout_commit",
                "passed": False,
                "detail": "checkout commit mismatch",
            }
        ],
        "failed_checks": ["checkout_commit"],
    }

    monkeypatch.setattr(
        resume_preflight,
        "preflight_resume",
        lambda *args, **kwargs: expected_result,
    )

    result = resume_preflight.main(
        [
            str(run_root),
            "--expected-app-commit",
            APP_COMMIT,
            "--expected-checkpoint-sha256",
            CHECKPOINT_SHA256,
        ]
    )

    assert result == 1
    assert json.loads(capsys.readouterr().out) == expected_result
