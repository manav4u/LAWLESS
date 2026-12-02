import json

import pytest
import torch

import lawless.optimization.comparison_orchestrator as orchestrator
from lawless.optimization.results_report import (
    OUTPUT_FILES,
    build_results_report,
    verify_results_report,
)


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


def snapshot(directory):
    return {
        name: (directory / name).read_bytes()
        for name in (*OUTPUT_FILES, "results_manifest.json")
    }


def test_builds_report_from_real_comparison(evidence, tmp_path):
    output = tmp_path / "report"

    result = build_results_report(
        evidence,
        output,
        source_commits={
            "comparison_orchestrator": "c6ad384",
            "gpu_validation": "4f0318b",
        },
    )

    assert result["verification"]["valid"] is True
    assert result["verification"]["files_verified"] == 4

    assert verify_results_report(output)["valid"] is True

    for filename in OUTPUT_FILES:
        assert (output / filename).is_file()

    csv_text = (output / "results.csv").read_text(
        encoding="utf-8"
    )

    assert "method,status,generations_completed" in csv_text
    assert "GA" in csv_text
    assert "OpenAI-ES" in csv_text
    assert "CMA-ES" in csv_text

    markdown = (output / "report.md").read_text(
        encoding="utf-8"
    )

    assert "Input provenance" in markdown
    assert "Limitations and interpretation" in markdown
    assert "c6ad384" in markdown
    assert "4f0318b" in markdown

    svg = (output / "heldout_scores.svg").read_text(
        encoding="utf-8"
    )

    assert svg.startswith("<svg ")
    assert "</svg>" in svg

    manifest = json.loads(
        (output / "results_manifest.json").read_text(
            encoding="utf-8"
        )
    )

    assert manifest["schema_version"] == 1
    assert len(manifest["files"]) == 4


def test_modified_evidence_is_refused(evidence, tmp_path):
    metrics = evidence / "metrics.json"

    metrics.write_text(
        metrics.read_text(encoding="utf-8") + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="unverified"):
        build_results_report(
            evidence,
            tmp_path / "report",
        )

    assert not (tmp_path / "report" / "results.csv").exists()


def test_modified_output_fails_manifest_verification(
    evidence, tmp_path
):
    output = tmp_path / "report"

    build_results_report(evidence, output)

    assert verify_results_report(output)["valid"] is True

    report = output / "report.md"
    report.write_text(
        report.read_text(encoding="utf-8")
        + "\nTampered.\n",
        encoding="utf-8",
    )

    verification = verify_results_report(output)

    assert verification["valid"] is False
    assert verification["failures"]


def test_identical_inputs_produce_byte_identical_outputs(
    evidence, tmp_path
):
    output = tmp_path / "report"

    build_results_report(
        evidence,
        output,
        source_commits={"comparison": "c6ad384"},
    )

    first = snapshot(output)

    build_results_report(
        evidence,
        output,
        source_commits={"comparison": "c6ad384"},
    )

    second = snapshot(output)

    assert first == second


def test_unexpected_output_inventory_fails_verification(
    evidence, tmp_path
):
    output = tmp_path / "report"

    build_results_report(evidence, output)

    manifest_path = output / "results_manifest.json"

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    manifest["files"].append({
        "path": "../outside.txt",
        "sha256": "0" * 64,
    })

    manifest_path.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    assert verify_results_report(output)["valid"] is False


def test_invalid_gpu_report_is_refused(evidence, tmp_path):
    invalid_report = tmp_path / "gpu.json"

    invalid_report.write_text(
        json.dumps({
            "schema_version": 1,
            "status": "completed",
            "report_sha256": "0" * 64,
            "methods": {},
            "equivalence": {},
        }),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="GPU report"):
        build_results_report(
            evidence,
            tmp_path / "report",
            gpu_report=invalid_report,
        )


def test_missing_gpu_report_is_explicitly_documented(
    evidence, tmp_path
):
    output = tmp_path / "report"

    build_results_report(evidence, output)

    markdown = (output / "report.md").read_text(
        encoding="utf-8"
    )

    assert "No GPU validation report was supplied" in markdown
