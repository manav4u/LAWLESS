import csv
import json
import math


import pytest
import torch


from lawless.optimization import comparison_orchestrator as orchestrator
from lawless.optimization import results_report as report


@pytest.fixture
def authorized(monkeypatch):
    monkeypatch.setattr(
        orchestrator,
        "inspect_authorization",
        lambda **kwargs: {
            "decision": "authorized",
            "authorized": True,
            "dry_run": True,
            "experiment_launched": False,
            "failures": [],
        },
    )
@pytest.fixture
def evidence(tmp_path, authorized):
    schedule = {
        "methods": ["GA", "OpenAI-ES", "CMA-ES"],
        "search_seeds": [11],
        "heldout_seeds": [101],
        "generations": 1,
        "population": 2,
        "sigma": 0.1,
        "seed": 7,
    }


    def episode(vector, seed):
        return {
            "seed": seed,
            "success": bool(float(vector.sum()) + seed % 3 > 0),
            "steps": 2,
        }


    output = tmp_path / "evidence"
    orchestrator.run_comparison_experiment(
        repo_root=tmp_path,
        authorization_path=tmp_path / "authorization.json",
        initial=torch.tensor([0.1, 0.2], dtype=torch.float32),
        episode_runner=episode,
        output_dir=output,
        schedule=schedule,
    )


    return output
@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_safe_number_rejects_non_finite_values(value):
    with pytest.raises(ValueError):
        report._safe_number(value)


@pytest.mark.parametrize("value", [True, False, "1.25"])
def test_safe_number_rejects_bool_and_string(value):
    with pytest.raises((TypeError, ValueError)):
        report._safe_number(value)


@pytest.mark.parametrize("value", [None, 0, 1.25, -3.5])
def test_safe_number_accepts_none_and_finite_numbers(value):
    result = report._safe_number(value)
    assert result is None if value is None else result == value
def test_markdown_escape_handles_pipes_backslashes_and_newlines():
    assert report._markdown_escape("GA|ES\\ second\nline") == (
        "GA\\|ES\\\\ second line"
    )


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, "N/A"),
        (1.23456789, "1.2345679"),
        (-2.5, "-2.5"),
    ],
)
def test_format_metric(value, expected):
    assert report._format_metric(value) == expected


def test_csv_output_quotes_fields_and_preserves_newlines():
    rows = [{
        "method": 'GA,"ES"',
        "status": "completed",
        "generations_completed": 2,
        "best_fitness": 1.25,
        "heldout_score": 0.75,
        "best_vector": [0.1, 0.2],
        "error": "first line\nsecond line",
    }]


    output = report._csv_output(rows).decode("utf-8")
    parsed = list(csv.DictReader(__import__("io").StringIO(output)))


    assert parsed[0]["method"] == 'GA,"ES"'
    assert parsed[0]["status"] == "completed"
    assert parsed[0]["generations_completed"] == "2"
    assert parsed[0]["best_fitness"] == "1.25"
    assert parsed[0]["heldout_score"] == "0.75"
    assert parsed[0]["best_vector"] == "[0.1,0.2]"
    assert parsed[0]["error"] == "first line\nsecond line"


def test_svg_chart_handles_empty_data():
    svg = report._svg_chart("Held-out scores", [], "heldout_score")
    assert b"<svg" in svg
    assert b"</svg>" in svg


def test_svg_chart_handles_equal_values():
    summaries = [
        {"method": "GA", "best_fitness": 1.0},
        {"method": "ES", "best_fitness": 1.0},
    ]
    svg = report._svg_chart("Fitness", summaries, "best_fitness")


    assert b"<svg" in svg
    assert b"</svg>" in svg
    assert b">1</text>" in svg
def test_validate_comparison_rejects_missing_evidence_file(evidence):
    (evidence / "metrics.json").unlink()


    with pytest.raises((FileNotFoundError, ValueError)):
        report._validate_comparison(evidence)


def test_validate_comparison_rejects_tampered_evidence_hash(evidence):
    metrics_path = evidence / "metrics.json"
    metrics_path.write_text(
        metrics_path.read_text(encoding="utf-8") + "\n",
        encoding="utf-8",
    )


    with pytest.raises(ValueError, match="(?i)unverified|hash|evidence"):
        report._validate_comparison(evidence)
def test_validate_comparison_rejects_missing_methods(evidence, monkeypatch):
    monkeypatch.setattr(
        report,
        "verify_comparison_evidence",
        lambda path: {"valid": True, "failures": []},
    )


    results_path = evidence / "results.json"
    results = json.loads(results_path.read_text(encoding="utf-8"))
    results["schedule"]["methods"] = ["GA"]
    results_path.write_text(json.dumps(results), encoding="utf-8")


    with pytest.raises(ValueError, match="Comparison schedule manifest mismatch"):
        report._validate_comparison(evidence)


def test_validate_gpu_report_rejects_invalid_report():
    with pytest.raises((ValueError, TypeError), match="(?i)GPU report"):
        report._validate_gpu_report({"invalid": True})
def test_atomic_write_cleans_temporary_file_on_failure(
    tmp_path, monkeypatch
):
    destination = tmp_path / "nested" / "report.txt"


    def fail_replace(source, target):
        raise OSError("simulated replacement failure")


    monkeypatch.setattr(report.os, "replace", fail_replace)


    with pytest.raises(OSError, match="simulated"):
        report._atomic_write(destination, b"complete content")


    assert not destination.exists()
    assert list(destination.parent.glob(".report.txt.*.tmp")) == []
def test_verify_results_report_rejects_missing_manifest(tmp_path):
    verification = report.verify_results_report(tmp_path)


    assert verification["valid"] is False
    assert verification["files_verified"] == 0
    assert verification["failures"]


@pytest.mark.parametrize(
    ("extra_name", "is_directory"),
    [
        ("stray.txt", False),
        ("unexpected_directory", True),
    ],
)
def test_verify_results_report_rejects_extra_entries(
    evidence, tmp_path, extra_name, is_directory
):
    output = tmp_path / "report"
    report.build_results_report(evidence, output)


    extra = output / extra_name
    if is_directory:
        extra.mkdir()
    else:
        extra.write_text("unexpected", encoding="utf-8")


    verification = report.verify_results_report(output)


    assert verification["valid"] is False
    assert verification["failures"]


def _rewrite_manifest(output, mutate):
    path = output / report.MANIFEST_NAME
    manifest = json.loads(path.read_text(encoding="utf-8"))
    mutate(manifest)
    path.write_text(json.dumps(manifest), encoding="utf-8")


def test_verify_results_report_requires_the_input_reference(evidence, tmp_path):
    output = tmp_path / "report"
    report.build_results_report(evidence, output)

    _rewrite_manifest(output, lambda manifest: manifest.pop("input_reference"))

    verification = report.verify_results_report(output)

    assert verification["valid"] is False
    assert verification["failures"] == ["missing input_reference"]


def test_verify_results_report_refuses_a_report_from_other_evidence(
    evidence, tmp_path
):
    output = tmp_path / "report"
    report.build_results_report(evidence, output)

    def point_at_another_experiment(manifest):
        reference = manifest["input_reference"]
        reference["comparison_files"] = {
            name: "f" * 64 for name in reference["comparison_files"]
        }
        reference["schedule_sha256"] = "0" * 64
        reference["source_commits"] = {"C18": "deadbeef"}

    _rewrite_manifest(output, point_at_another_experiment)

    verification = report.verify_results_report(output, evidence)

    assert verification["valid"] is False
    assert verification["input_reference_verified"] is False
    assert sorted(verification["failures"]) == [
        "input file hash mismatch: evidence_manifest.json",
        "input file hash mismatch: metrics.json",
        "input file hash mismatch: results.json",
        "input file hash mismatch: summary.json",
        "input schedule hash mismatch",
    ]


def test_verify_results_report_binds_a_clean_report_to_its_evidence(
    evidence, tmp_path
):
    output = tmp_path / "report"
    report.build_results_report(evidence, output)

    verification = report.verify_results_report(output, evidence)

    assert verification["valid"] is True
    assert verification["input_reference_verified"] is True
