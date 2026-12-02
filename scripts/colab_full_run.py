#!/usr/bin/env python3
"""
LAWLESS C19 — Google Colab free-compute driver.

Paste this entire file into one Colab cell.
Checkpoints, evidence, reports and progress persist in Google Drive.
"""

# Change only when intentionally running against another verified commit.
COMMIT = "a53e613"
BRANCH = "experiments/c9-recovery"

DRIVE_ROOT = "/content/drive/MyDrive/Lawless-C19"
REPO_ROOT = "/content/lawless-c19"
MAX_STEPS = 2400

import os
import subprocess
import sys
import time
from pathlib import Path


def command(args, cwd=None):
    print("+", " ".join(map(str, args)), flush=True)
    subprocess.run(args, cwd=cwd, check=True)


def main():
    try:
        from google.colab import drive
    except ImportError as exc:
        raise RuntimeError(
            "This driver requires Google Colab."
        ) from exc

    drive.mount("/content/drive")

    drive_root = Path(DRIVE_ROOT)
    drive_root.mkdir(parents=True, exist_ok=True)

    repo = Path(REPO_ROOT)

    if not repo.exists():
        command([
            "git", "clone",
            "--branch", BRANCH,
            "--single-branch",
            "https://github.com/SurajChimkandi/lawless.git",
            str(repo),
        ])

    command(["git", "fetch", "origin", BRANCH], cwd=repo)
    command(["git", "checkout", COMMIT], cwd=repo)

    actual = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=repo,
        text=True,
    ).strip()

    if not actual.startswith(COMMIT):
        raise RuntimeError(
            f"Commit mismatch: expected {COMMIT}, got {actual}"
        )

    print(f"Verified checkout: {actual}", flush=True)

    # CPU is always supported. CUDA is optional and never required.
    command([
        sys.executable, "-m", "pip", "install", "-e", "."
    ], cwd=repo)

    sys.path.insert(0, str(repo))

    import torch
    from lawless.optimization.full_run import run_all_stages

    print(
        f"PyTorch {torch.__version__}; "
        f"CUDA available={torch.cuda.is_available()}",
        flush=True,
    )

    if torch.cuda.is_available():
        print(
            "CUDA detected; the real PilotAdapter remains CPU-compatible.",
            flush=True,
        )

    print(f"Persistent run directory: {drive_root}", flush=True)
    print("Starting staged execution.", flush=True)
    print("No release, tag, or paid compute will be initiated.", flush=True)

    started = time.monotonic()

    try:
        outcomes = run_all_stages(
            repo,
            drive_root,
            max_steps=MAX_STEPS,
        )
    except KeyboardInterrupt:
        print(
            "Interrupted. The latest atomic checkpoint remains in Drive. "
            "Rerun this cell to resume.",
            flush=True,
        )
        raise
    except Exception as exc:
        print(
            f"Execution stopped safely: {type(exc).__name__}: {exc}",
            flush=True,
        )
        raise

    elapsed = time.monotonic() - started

    print("\n===== C19 FINAL RESULTS =====", flush=True)

    for outcome in outcomes:
        print(
            f"{outcome['stage']}: "
            f"{outcome['episodes']} episodes; "
            f"{outcome['elapsed_seconds']:.1f}s; "
            f"verified={outcome['valid']}",
            flush=True,
        )

    print(f"Total session time: {elapsed:.1f}s", flush=True)
    print(f"Persistent artifacts: {drive_root}", flush=True)


if __name__ == "__main__":
    main()
