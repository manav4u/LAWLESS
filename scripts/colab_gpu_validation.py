# LAWLESS C17 — FREE GOOGLE COLAB GPU VALIDATION
#
# Paste this entire file into one Google Colab cell and run.
#
# Requirements:
#   - Free Colab runtime
#   - T4 GPU when available
#   - No paid services
#   - No new accounts
#   - No public-facing changes
#   - No modifications to the repository
#
# Repository branch: experiments/c9-recovery

import os
import sys
import subprocess
from pathlib import Path


REPOSITORY = "https://github.com/manav4u/LAWLESS"
BRANCH = "experiments/c9-recovery"
WORKSPACE = Path("/content/LAWLESS")
REPORT = Path("/content/lawless_gpu_validation/report.json")


def run_command(command, *, cwd=None):
    print("+", " ".join(map(str, command)))

    subprocess.run(
        list(map(str, command)),
        cwd=cwd,
        check=True,
    )


def main():
    print("=" * 65)
    print("LAWLESS C17 — GPU VALIDATION")
    print("=" * 65)

    # Verify the free Colab environment.
    try:
        import torch
    except ImportError:
        run_command([
            sys.executable,
            "-m",
            "pip",
            "install",
            "torch",
        ])
        import torch

    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    # Clone only the requested branch.
    if WORKSPACE.exists():
        run_command(["git", "-C", str(WORKSPACE), "fetch", "origin", BRANCH])
        run_command([
            "git",
            "-C",
            str(WORKSPACE),
            "checkout",
            BRANCH,
        ])
        run_command([
            "git",
            "-C",
            str(WORKSPACE),
            "pull",
            "--ff-only",
            "origin",
            BRANCH,
        ])
    else:
        run_command([
            "git",
            "clone",
            "--single-branch",
            "--branch",
            BRANCH,
            REPOSITORY,
            str(WORKSPACE),
        ])

    os.chdir(WORKSPACE)

    print("\nRepository:", WORKSPACE)
    print("Branch:", subprocess.check_output(
        ["git", "branch", "--show-current"],
        text=True,
    ).strip())

    print("Commit:", subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        text=True,
    ).strip())

    # Verify the expected harness exists.
    harness = WORKSPACE / "lawless" / "optimization" / "gpu_validation.py"

    if not harness.is_file():
        raise FileNotFoundError(
            f"Missing C17 harness: {harness}"
        )

    REPORT.parent.mkdir(parents=True, exist_ok=True)

    # Execute the bounded validation.
    command = [
        sys.executable,
        "-m",
        "lawless.optimization.gpu_validation",
        "--output",
        str(REPORT),
        "--budget-seconds",
        "1200",
        "--generations",
        "3",
        "--population",
        "8",
    ]

    run_command(command, cwd=WORKSPACE)

    # Verify the resulting report independently.
    import json

    from lawless.optimization.gpu_validation import verify_report

    with REPORT.open("r", encoding="utf-8") as handle:
        report = json.load(handle)

    if not verify_report(REPORT):
        raise RuntimeError("Report SHA-256 verification failed")

    print("\n" + "=" * 65)
    print("C17 VALIDATION SUMMARY")
    print("=" * 65)

    print("Status:", report["status"])
    print("Report:", REPORT)
    print("SHA-256:", report["report_sha256"])
    print(
        "Elapsed:",
        f'{report["budget"]["elapsed_seconds"]:.3f}s',
    )

    print("\nMethod performance:")

    for method, results in report["methods"].items():
        for device in ("cpu", "cuda"):
            result = results[device]

            if result["status"] == "skipped":
                print(f"  {method:10s} {device:4s}: SKIPPED")
                continue

            memory = result["memory"]

            allocated = memory["peak_allocated_bytes"]

            memory_text = (
                f"{allocated / (1024 ** 2):.2f} MiB"
                if allocated is not None
                else "N/A"
            )

            print(
                f"  {method:10s} {device:4s}: "
                f'{result["wall_time_seconds"]:.4f}s, '
                f"peak allocated={memory_text}"
            )

    print("\nEquivalence:", report["equivalence"]["status"])
    print("Integrity: VERIFIED")
    print("Report path:", REPORT)

    if report["status"] not in (
        "completed",
        "completed_cuda_skipped",
    ):
        raise RuntimeError(
            f'C17 validation did not pass: {report["status"]}'
        )

    print("\nC17 VALIDATION FINISHED")


if __name__ == "__main__":
    main()
