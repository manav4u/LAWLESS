import json

import pytest
import torch

from lawless.optimization import gpu_validation as gpu


def test_clean_skip_without_cuda(tmp_path):
    output = tmp_path / "report.json"

    report = gpu.run_gpu_validation(
        output,
        budget_seconds=60,
        generations=1,
        cuda_available=lambda: False,
    )

    assert report["status"] == "completed_cuda_skipped"
    assert report["equivalence"]["status"] == "skipped"

    for method in gpu.METHODS:
        assert report["methods"][method]["cpu"]["status"] == "completed"
        assert report["methods"][method]["cuda"]["status"] == "skipped"

    assert output.exists()
    assert gpu.verify_report(output)


def test_report_integrity_and_tamper_detection(tmp_path):
    output = tmp_path / "report.json"

    report = gpu.run_gpu_validation(
        output,
        generations=1,
        budget_seconds=60,
        cuda_available=lambda: False,
    )

    assert gpu.verify_report(report)
    assert gpu.verify_report(output)

    payload = json.loads(output.read_text(encoding="utf-8"))

    payload["status"] = "tampered"

    output.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )

    assert not gpu.verify_report(output)


def test_equivalence_tolerance_failure_detection():
    cpu = {
        "method": "GA",
        "best_fitness": 1.0,
        "best_vector": [1.0, 2.0],
    }

    cuda = {
        "method": "GA",
        "best_fitness": 1.5,
        "best_vector": [1.0, 2.0],
    }

    with pytest.raises(gpu.EquivalenceError, match="fitness mismatch"):
        gpu.assert_equivalent(
            cpu,
            cuda,
            atol=1e-8,
            rtol=1e-8,
        )


def test_equivalence_checks_best_vector():
    cpu = {
        "method": "GA",
        "best_fitness": 1.0,
        "best_vector": [1.0, 2.0],
    }

    cuda = {
        "method": "GA",
        "best_fitness": 1.0,
        "best_vector": [1.0, 3.0],
    }

    with pytest.raises(gpu.EquivalenceError, match="best-vector mismatch"):
        gpu.assert_equivalent(cpu, cuda)


def test_budget_enforcement_with_fake_clock(tmp_path):
    class FakeClock:
        def __init__(self):
            self.value = 0.0

        def __call__(self):
            self.value += 1.0
            return self.value

    clock = FakeClock()

    output = tmp_path / "budget.json"

    with pytest.raises(RuntimeError, match="budget_exceeded"):
        gpu.run_gpu_validation(
            output,
            budget_seconds=3,
            generations=3,
            clock=clock,
            cuda_available=lambda: False,
        )

    report = json.loads(output.read_text(encoding="utf-8"))

    assert report["status"] == "budget_exceeded"
    assert report["budget"]["exceeded"] is True
    assert gpu.verify_report(output)


def test_optimizer_results_are_deterministic_on_cpu():
    initial = torch.zeros(8, dtype=torch.float64)

    first = gpu._run_method(
        "GA",
        "cpu",
        generations=2,
        population=8,
        dimension=8,
        sigma=0.1,
        seed=7,
        clock=lambda: 1.0,
        budget_started=0.0,
        budget_seconds=60,
    )

    second = gpu._run_method(
        "GA",
        "cpu",
        generations=2,
        population=8,
        dimension=8,
        sigma=0.1,
        seed=7,
        clock=lambda: 1.0,
        budget_started=0.0,
        budget_seconds=60,
    )

    assert first["best_fitness"] == second["best_fitness"]
    assert first["best_vector"] == second["best_vector"]


def test_report_hash_changes_when_payload_changes():
    report = {
        "schema_version": 1,
        "status": "completed",
    }

    digest = gpu._report_digest(report)

    changed = dict(report)
    changed["status"] = "failed"

    assert digest != gpu._report_digest(changed)


def test_report_writer_creates_parent_directories(tmp_path):
    output = tmp_path / "nested" / "reports" / "report.json"

    path = gpu.write_report(
        {"schema_version": 1, "status": "completed"},
        output,
    )

    assert path.exists()
    assert gpu.verify_report(path)


def test_invalid_budget_rejected(tmp_path):
    with pytest.raises(ValueError, match="budget_seconds"):
        gpu.run_gpu_validation(
            tmp_path / "report.json",
            budget_seconds=0,
            cuda_available=lambda: False,
        )
