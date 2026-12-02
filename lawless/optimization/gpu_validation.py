"""Bounded CPU/CUDA validation for LAWLESS optimizers.

The optimizer implementations remain CPU-based. Candidate fitness evaluation
is performed on the selected device, allowing deterministic CPU/CUDA
comparison without changing optimizer behavior.

The report contains a SHA-256 digest over its canonical JSON payload.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Callable

import torch

from .compare import METHODS, build_optimizer


DEFAULT_BUDGET_SECONDS = 20 * 60
DEFAULT_GENERATIONS = 3
DEFAULT_POPULATION = 8
DEFAULT_DIMENSION = 8
DEFAULT_SEED = 7
DEFAULT_ATOL = 1e-6
DEFAULT_RTOL = 1e-5

REPORT_SCHEMA_VERSION = 1

TARGET = tuple(
    float(value)
    for value in (0.25, -0.5, 0.75, -1.0, 0.1, 0.4, -0.2, 0.6)
)


class BudgetExceeded(RuntimeError):
    """Raised when the global validation time budget is exhausted."""


class EquivalenceError(AssertionError):
    """Raised when CPU and CUDA results exceed comparison tolerances."""


def _canonical_json(value) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _report_digest(report: dict) -> str:
    payload = {
        key: value
        for key, value in report.items()
        if key != "report_sha256"
    }
    return hashlib.sha256(_canonical_json(payload)).hexdigest()


def verify_report(report_or_path) -> bool:
    """Verify a report dictionary or JSON report path."""

    if isinstance(report_or_path, (str, Path)):
        with Path(report_or_path).open(
            "r", encoding="utf-8"
        ) as handle:
            report = json.load(handle)
    else:
        report = report_or_path

    if not isinstance(report, dict):
        return False

    supplied = report.get("report_sha256")

    if not isinstance(supplied, str):
        return False

    return supplied == _report_digest(report)


def write_report(report: dict, output_path) -> Path:
    """Atomically write a hash-verifiable JSON report and update the input."""

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    report.pop("report_sha256", None)
    report["report_sha256"] = _report_digest(report)

    data = json.dumps(
        report,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    ) + "\n"

    fd, temporary = tempfile.mkstemp(
        prefix=output.name + ".",
        suffix=".tmp",
        dir=str(output.parent),
    )

    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())

        os.replace(temporary, output)

    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)

    if not verify_report(output):
        raise RuntimeError("written report failed integrity verification")

    return output


def assert_equivalent(
    cpu_result: dict,
    cuda_result: dict,
    *,
    atol: float = DEFAULT_ATOL,
    rtol: float = DEFAULT_RTOL,
) -> None:
    """Compare final optimizer results using explicit tolerances."""

    if atol < 0 or rtol < 0:
        raise ValueError("comparison tolerances must be nonnegative")

    if cpu_result["method"] != cuda_result["method"]:
        raise EquivalenceError("optimizer method mismatch")

    cpu_fitness = float(cpu_result["best_fitness"])
    cuda_fitness = float(cuda_result["best_fitness"])

    if not math.isclose(
        cpu_fitness,
        cuda_fitness,
        abs_tol=atol,
        rel_tol=rtol,
    ):
        raise EquivalenceError(
            f'{cpu_result["method"]}: fitness mismatch: '
            f"CPU={cpu_fitness}, CUDA={cuda_fitness}, "
            f"atol={atol}, rtol={rtol}"
        )

    cpu_vector = torch.as_tensor(
        cpu_result["best_vector"], dtype=torch.float64
    )
    cuda_vector = torch.as_tensor(
        cuda_result["best_vector"], dtype=torch.float64
    )

    if cpu_vector.shape != cuda_vector.shape:
        raise EquivalenceError("best-vector shape mismatch")

    if not torch.allclose(
        cpu_vector,
        cuda_vector,
        atol=atol,
        rtol=rtol,
        equal_nan=False,
    ):
        difference = float(
            torch.max(torch.abs(cpu_vector - cuda_vector)).item()
        )

        raise EquivalenceError(
            f'{cpu_result["method"]}: best-vector mismatch; '
            f"maximum absolute difference={difference}"
        )


def _check_budget(
    started: float,
    budget_seconds: float,
    clock: Callable[[], float],
) -> None:
    elapsed = clock() - started

    if elapsed >= budget_seconds:
        raise BudgetExceeded(
            f"validation budget exhausted: "
            f"{elapsed:.3f}s >= {budget_seconds:.3f}s"
        )


def _objective(candidate: torch.Tensor, device: str) -> float:
    """Small deterministic quadratic maximization objective."""

    values = candidate.detach().to(
        device=device,
        dtype=torch.float64,
    )

    target = torch.tensor(
        TARGET,
        dtype=torch.float64,
        device=device,
    )

    return -float(torch.sum((values - target) ** 2).item())


def _evaluate_many(candidates, device: str):
    return [
        _objective(candidate, device)
        for candidate in candidates
    ]


def _initial_vector(dimension: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(DEFAULT_SEED)

    return torch.randn(
        dimension,
        generator=generator,
        dtype=torch.float64,
    )


def _sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def _memory_start(device: str) -> None:
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _memory_end(device: str):
    if device != "cuda":
        return {
            "peak_allocated_bytes": None,
            "peak_reserved_bytes": None,
        }

    _sync(device)

    return {
        "peak_allocated_bytes": int(
            torch.cuda.max_memory_allocated()
        ),
        "peak_reserved_bytes": int(
            torch.cuda.max_memory_reserved()
        ),
    }


def _run_method(
    method: str,
    device: str,
    *,
    generations: int,
    population: int,
    dimension: int,
    sigma: float,
    seed: int,
    clock: Callable[[], float],
    budget_started: float,
    budget_seconds: float,
) -> dict:
    """Run one deterministic optimizer/device combination."""

    _check_budget(budget_started, budget_seconds, clock)

    initial = _initial_vector(dimension)

    optimizer = build_optimizer(
        method,
        initial.clone(),
        population,
        sigma,
        seed,
    )

    _memory_start(device)
    _sync(device)

    started = clock()

    candidate_evaluations = 0
    best_fitness = float("-inf")

    for _ in range(generations):
        _check_budget(budget_started, budget_seconds, clock)

        candidates = optimizer.ask()

        fitnesses = _evaluate_many(candidates, device)

        optimizer.tell(candidates, fitnesses)

        candidate_evaluations += len(candidates)
        best_fitness = max(best_fitness, max(fitnesses))

        _sync(device)
        _check_budget(budget_started, budget_seconds, clock)

    _sync(device)

    elapsed = max(0.0, clock() - started)

    memory = _memory_end(device)

    result = {
        "method": method,
        "device": device,
        "status": "completed",
        "wall_time_seconds": elapsed,
        "candidate_evaluations": candidate_evaluations,
        "best_fitness": float(optimizer.best_fitness),
        "best_vector": optimizer.best_vector.tolist(),
        "generations": generations,
        "population": population,
        "dimension": dimension,
        "seed": seed,
        "sigma": sigma,
        "memory": memory,
    }

    if not math.isfinite(result["best_fitness"]):
        raise RuntimeError(f"{method} produced non-finite fitness")

    if not all(math.isfinite(x) for x in result["best_vector"]):
        raise RuntimeError(f"{method} produced non-finite parameters")

    return result


def run_gpu_validation(
    output_path="artifacts/gpu_validation/report.json",
    *,
    budget_seconds=DEFAULT_BUDGET_SECONDS,
    generations=DEFAULT_GENERATIONS,
    population=DEFAULT_POPULATION,
    dimension=DEFAULT_DIMENSION,
    sigma=0.1,
    seed=DEFAULT_SEED,
    atol=DEFAULT_ATOL,
    rtol=DEFAULT_RTOL,
    clock=None,
    cuda_available=None,
) -> dict:
    """Run bounded CPU/CUDA validation and persist its report.

    CUDA is skipped when unavailable. CPU validation still runs and produces
    a valid report.

    The global budget includes CPU execution, CUDA execution, and
    equivalence checks. Checks occur between generations and method runs;
    an individual synchronous PyTorch operation cannot be preempted.
    """

    if budget_seconds <= 0:
        raise ValueError("budget_seconds must be positive")

    if generations < 1:
        raise ValueError("generations must be positive")

    if population < 2 or population % 2:
        raise ValueError("population must be even and >= 2")

    if dimension != len(TARGET):
        raise ValueError(
            f"dimension must equal {len(TARGET)} for the fixed objective"
        )

    if sigma <= 0 or not math.isfinite(float(sigma)):
        raise ValueError("sigma must be finite and positive")

    if atol < 0 or rtol < 0:
        raise ValueError("tolerances must be nonnegative")

    clock = clock or time.perf_counter

    if cuda_available is None:
        cuda_available = torch.cuda.is_available

    started = clock()

    cuda_present = bool(cuda_available())

    report = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "status": "running",
        "configuration": {
            "budget_seconds": float(budget_seconds),
            "generations": int(generations),
            "population": int(population),
            "dimension": int(dimension),
            "sigma": float(sigma),
            "seed": int(seed),
            "atol": float(atol),
            "rtol": float(rtol),
        },
        "environment": {
            "torch_version": str(torch.__version__),
            "cuda_available": cuda_present,
            "cuda_device": (
                torch.cuda.get_device_name(0)
                if cuda_present
                else None
            ),
        },
        "methods": {},
        "equivalence": {
            "status": "not_checked",
            "atol": float(atol),
            "rtol": float(rtol),
        },
        "budget": {
            "exceeded": False,
            "elapsed_seconds": 0.0,
        },
    }

    try:
        cpu_results = {}

        for method in METHODS:
            result = _run_method(
                method,
                "cpu",
                generations=generations,
                population=population,
                dimension=dimension,
                sigma=sigma,
                seed=seed,
                clock=clock,
                budget_started=started,
                budget_seconds=budget_seconds,
            )

            cpu_results[method] = result
            report["methods"].setdefault(method, {})["cpu"] = result

        if not cuda_present:
            for method in METHODS:
                report["methods"].setdefault(method, {})["cuda"] = {
                    "status": "skipped",
                    "reason": "CUDA is unavailable",
                    "wall_time_seconds": None,
                    "memory": None,
                }

            report["equivalence"]["status"] = "skipped"
            report["equivalence"]["reason"] = "CUDA is unavailable"
            report["status"] = "completed_cuda_skipped"

        else:
            cuda_results = {}

            for method in METHODS:
                result = _run_method(
                    method,
                    "cuda",
                    generations=generations,
                    population=population,
                    dimension=dimension,
                    sigma=sigma,
                    seed=seed,
                    clock=clock,
                    budget_started=started,
                    budget_seconds=budget_seconds,
                )

                cuda_results[method] = result
                report["methods"].setdefault(method, {})["cuda"] = result

            _check_budget(started, budget_seconds, clock)

            for method in METHODS:
                assert_equivalent(
                    cpu_results[method],
                    cuda_results[method],
                    atol=atol,
                    rtol=rtol,
                )

            report["equivalence"]["status"] = "passed"
            report["status"] = "completed"

    except BudgetExceeded as exc:
        report["status"] = "budget_exceeded"
        report["budget"]["exceeded"] = True
        report["budget"]["reason"] = str(exc)

    except EquivalenceError as exc:
        report["status"] = "equivalence_failed"
        report["equivalence"]["status"] = "failed"
        report["equivalence"]["reason"] = str(exc)

    except Exception as exc:
        report["status"] = "failed"
        report["error"] = {
            "type": type(exc).__name__,
            "message": str(exc),
        }

    finally:
        report["budget"]["elapsed_seconds"] = max(
            0.0, clock() - started
        )

    report["report_path"] = str(Path(output_path).resolve())
    output = write_report(report, output_path)

    if report["status"] in ("budget_exceeded", "equivalence_failed", "failed"):
        reason = (
            report.get("error", {}).get("message")
            or report.get("equivalence", {}).get("reason")
            or report.get("budget", {}).get("reason")
            or "validation failed"
        )
        raise RuntimeError(
            f"GPU validation {report['status']}: {reason}"
        )

    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Bounded LAWLESS CPU/CUDA optimizer validation"
    )

    parser.add_argument(
        "--output",
        default="artifacts/gpu_validation/report.json",
    )
    parser.add_argument(
        "--budget-seconds",
        type=float,
        default=DEFAULT_BUDGET_SECONDS,
    )
    parser.add_argument(
        "--generations",
        type=int,
        default=DEFAULT_GENERATIONS,
    )
    parser.add_argument(
        "--population",
        type=int,
        default=DEFAULT_POPULATION,
    )

    args = parser.parse_args(argv)

    try:
        report = run_gpu_validation(
            args.output,
            budget_seconds=args.budget_seconds,
            generations=args.generations,
            population=args.population,
        )
    except Exception as exc:
        print(f"VALIDATION FAILED: {exc}")
        return 1

    print(f"Status: {report['status']}")
    print(f"Report: {report['report_path']}")
    print(f"SHA-256: {report['report_sha256']}")
    print(
        f"Elapsed: {report['budget']['elapsed_seconds']:.3f}s"
    )

    for method in METHODS:
        results = report["methods"][method]

        for device in ("cpu", "cuda"):
            result = results[device]

            if result["status"] == "skipped":
                print(f"{method:10s} {device:4s}: skipped")
            else:
                print(
                    f"{method:10s} {device:4s}: "
                    f"{result['wall_time_seconds']:.4f}s"
                )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
