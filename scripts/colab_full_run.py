from pathlib import Path
import subprocess
import sys

REPO_URL = "https://github.com/manav4u/LAWLESS.git"
BRANCH = "experiments/c9-recovery"

DRIVE_ROOT = Path("/content/drive/MyDrive/Lawless-C19")
REPO_ROOT = Path("/content/lawless-c19")

MAX_STEPS = 2400


def run(command, *, cwd=None):
    print("+", " ".join(str(part) for part in command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def main():
    try:
        from google.colab import drive
    except ImportError as exc:
        raise RuntimeError(
            "This driver must be run inside Google Colab."
        ) from exc

    drive.mount("/content/drive")

    DRIVE_ROOT.mkdir(parents=True, exist_ok=True)

    if REPO_ROOT.exists():
        if not (REPO_ROOT / ".git").is_dir():
            raise RuntimeError(
                f"{REPO_ROOT} exists but is not a Git checkout. "
                "Remove or rename it before rerunning."
            )

        origin = subprocess.check_output(
            ["git", "remote", "get-url", "origin"],
            cwd=REPO_ROOT,
            text=True,
        ).strip()

        if origin.rstrip("/").lower() != REPO_URL.rstrip("/").lower():
            raise RuntimeError(
                f"Existing checkout has unexpected origin: {origin}"
            )

        run(["git", "fetch", "origin", BRANCH], cwd=REPO_ROOT)
    else:
        run([
            "git",
            "clone",
            "--branch",
            BRANCH,
            "--single-branch",
            REPO_URL,
            str(REPO_ROOT),
        ])

    # Resolve the branch head once, then pin this run to that exact commit.
    resolved_commit = subprocess.check_output(
        ["git", "rev-parse", f"origin/{BRANCH}"],
        cwd=REPO_ROOT,
        text=True,
    ).strip()

    if not resolved_commit or len(resolved_commit) != 40:
        raise RuntimeError(
            f"Could not resolve a full Git commit for origin/{BRANCH}."
        )

    run(["git", "checkout", "--detach", resolved_commit], cwd=REPO_ROOT)

    checked_out_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_ROOT,
        text=True,
    ).strip()

    if checked_out_commit != resolved_commit:
        raise RuntimeError(
            "Checkout verification failed: HEAD does not match "
            "the resolved branch commit."
        )

    required_file = (
        REPO_ROOT / "lawless" / "optimization" / "full_run.py"
    )
    if not required_file.is_file():
        raise RuntimeError(
            f"Resolved commit {checked_out_commit} does not contain "
            f"{required_file.relative_to(REPO_ROOT)}. "
            "Refusing to start the run."
        )

    print(f"Repository: {REPO_URL}", flush=True)
    print(f"Branch: {BRANCH}", flush=True)
    print(f"Resolved commit: {checked_out_commit}", flush=True)
    print(f"Verified file: {required_file}", flush=True)

    run([sys.executable, "-m", "pip", "install", "-e", str(REPO_ROOT)])

    # Import only after installing the exact checked-out repository.
    sys.path.insert(0, str(REPO_ROOT))

    from lawless.optimization.full_run import run_all_stages

    print(f"Drive run directory: {DRIVE_ROOT}", flush=True)
    print(
        "Starting/resuming C19 stages. Existing Drive checkpoints "
        "will be reused.",
        flush=True,
    )

    run_all_stages(
        repo_root=REPO_ROOT,
        drive_root=DRIVE_ROOT,
        max_steps=MAX_STEPS,
    )


if __name__ == "__main__":
    main()
