from pathlib import Path
import base64
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone


REPO_URL = "https://github.com/manav4u/LAWLESS.git"
BRANCH = "experiments/c9-recovery"
PERSIST_BRANCH = "runs/c19"

REPO_ROOT = Path("/content/lawless-c19")
RUN_ROOT = Path("/content/lawless-c19-run")
PERSIST_REPO = Path("/content/lawless-c19-persistence")

MAX_STEPS = 2400
PERSIST_INTERVAL_SECONDS = 15 * 60
MONITOR_INTERVAL_SECONDS = 30

DRIVE_MOUNT_POINT = Path("/content/drive")
DRIVE_CHECKPOINT_ROOT = Path(
    "/content/drive/MyDrive/LAWLESS/c19-checkpoints"
)

# Set this to a local directory to exercise Drive mirror/restore behavior
# without mounting Google Drive. It is intended for local testing only.
DRIVE_MIRROR_TEST_ENV = "LAWLESS_DRIVE_MIRROR_TEST_ROOT"


def run(command, *, cwd=None, check=True, capture=False):
    command = [str(part) for part in command]
    print("+", " ".join(command), flush=True)

    return subprocess.run(
        command,
        cwd=cwd,
        check=check,
        text=True,
        capture_output=capture,
    )


def git_output(*args, cwd):
    return subprocess.check_output(
        ["git", *args],
        cwd=cwd,
        text=True,
    ).strip()


def git_ref_exists(ref, *, cwd):
    result = subprocess.run(
        ["git", "show-ref", "--verify", "--quiet", ref],
        cwd=cwd,
    )
    return result.returncode == 0


def get_optional_github_token():
    try:
        from google.colab import userdata

        token = userdata.get("GITHUB_TOKEN")
        return token.strip() if token else None
    except Exception as exc:
        print(
            "GITHUB_TOKEN unavailable; remote pushes will be skipped. "
            "Local checkpoints remain enabled "
            f"({type(exc).__name__}).",
            flush=True,
        )
        return None


def make_auth_header(token):
    if not token:
        return None

    encoded = base64.b64encode(
        f"x-access-token:{token}".encode("utf-8")
    ).decode("ascii")

    return f"AUTHORIZATION: basic {encoded}"


class DriveCheckpointMirror:
    """
    Durable mirror for the run's atomic JSON checkpoints.

    The local RUN_ROOT remains the source of truth while a run is active.
    Each successfully written local checkpoint is copied synchronously to
    the mirror using a temporary file followed by os.replace().

    At startup:
      - valid local checkpoints take precedence;
      - if there are no local checkpoint files, valid Drive checkpoints
        are restored into RUN_ROOT;
      - restored files are validated again from their local destinations.

    If Drive cannot be mounted or written, the run continues with the
    existing local and Git persistence mechanisms.
    """

    def __init__(self, run_root, mirror_root, *, enabled):
        self.run_root = Path(run_root)
        self.mirror_root = Path(mirror_root)
        self.enabled = bool(enabled)
        self.lock = threading.RLock()

    @classmethod
    def connect(cls, run_root):
        """
        Mount Drive in Colab, or use a local simulated Drive directory.

        The local test override intentionally bypasses Google Colab imports.
        """
        test_root = os.environ.get(DRIVE_MIRROR_TEST_ENV)

        if test_root:
            mirror_root = Path(test_root).expanduser().resolve()
            mirror_root.mkdir(parents=True, exist_ok=True)
            print(
                "Drive mirror TEST MODE enabled: "
                f"{mirror_root}",
                flush=True,
            )
            return cls(
                run_root,
                mirror_root,
                enabled=True,
            )

        try:
            from google.colab import drive

            DRIVE_MOUNT_POINT.mkdir(parents=True, exist_ok=True)
            drive.mount(str(DRIVE_MOUNT_POINT), force_remount=False)

            if not (DRIVE_MOUNT_POINT / "MyDrive").is_dir():
                raise RuntimeError(
                    "Drive mount returned, but MyDrive is unavailable."
                )

            DRIVE_CHECKPOINT_ROOT.mkdir(
                parents=True,
                exist_ok=True,
            )

            print(
                "Google Drive checkpoint mirror enabled: "
                f"{DRIVE_CHECKPOINT_ROOT}",
                flush=True,
            )
            return cls(
                run_root,
                DRIVE_CHECKPOINT_ROOT,
                enabled=True,
            )

        except Exception as exc:
            print(
                "WARNING: Google Drive is unavailable; continuing "
                "with local checkpoints and optional Git persistence only. "
                f"Reason: {type(exc).__name__}: {exc}",
                flush=True,
            )
            return cls(
                run_root,
                DRIVE_CHECKPOINT_ROOT,
                enabled=False,
            )

    @staticmethod
    def _checkpoint_reader():
        from lawless.optimization.pilot_recovery import read_checkpoint

        return read_checkpoint

    def _local_checkpoint_paths(self):
        if not self.run_root.is_dir():
            return []

        return sorted(
            path
            for path in self.run_root.rglob("checkpoint.json")
            if path.is_file()
            and "evidence" in path.parts
            and not path.name.endswith(".tmp")
        )

    def _mirror_checkpoint_paths(self):
        if not self.mirror_root.is_dir():
            return []

        return sorted(
            path
            for path in self.mirror_root.rglob("checkpoint.json")
            if path.is_file()
            and "evidence" in path.parts
            and not path.name.endswith(".tmp")
        )

    def validate_local_checkpoints(self):
        """
        Validate every local stage checkpoint.

        A present but corrupt local checkpoint is treated as an error,
        rather than silently overwritten by an older mirror copy.
        """
        if not self.enabled:
            return []

        read_checkpoint = self._checkpoint_reader()
        paths = self._local_checkpoint_paths()

        for path in paths:
            read_checkpoint(path)

        if paths:
            print(
                f"Validated {len(paths)} local checkpoint(s). "
                "Local checkpoints take precedence over Drive.",
                flush=True,
            )

        return paths

    def _atomic_copy(self, source, destination):
        source = Path(source)
        destination = Path(destination)

        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        fd, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=str(destination.parent),
        )
        os.close(fd)
        temporary = Path(temporary_name)

        try:
            shutil.copy2(source, temporary)
            os.replace(temporary, destination)
        except BaseException:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    def sync_file(self, source):
        """
        Synchronously mirror one file after its local writer has completed.
        """
        if not self.enabled:
            return False

        source = Path(source)

        try:
            relative = source.resolve().relative_to(
                self.run_root.resolve()
            )
        except ValueError as exc:
            raise ValueError(
                f"Refusing to mirror a file outside RUN_ROOT: {source}"
            ) from exc

        destination = self.mirror_root / relative

        with self.lock:
            self._atomic_copy(source, destination)

            # The checkout marker pins the source tree used to produce the
            # checkpoint. Keep it beside the mirrored run state.
            marker = self.run_root / ".checkout_commit"
            if marker.is_file() and source != marker:
                self._atomic_copy(
                    marker,
                    self.mirror_root / ".checkout_commit",
                )

        print(
            f"[Drive checkpoint] mirrored {relative}",
            flush=True,
        )
        return True

    def sync_tree(self, *, reason):
        """
        Mirror all run files at stage/final boundaries.

        Per-episode checkpoint durability is handled by sync_file().
        This broader sync preserves reports, receipts, stage markers,
        and other run artifacts.
        """
        if not self.enabled:
            return False

        if not self.run_root.is_dir():
            return False

        copied = 0

        with self.lock:
            for source in self.run_root.rglob("*"):
                if not source.is_file():
                    continue

                relative = source.relative_to(self.run_root)

                if (
                    "__pycache__" in relative.parts
                    or ".pytest_cache" in relative.parts
                    or source.suffix == ".pyc"
                    or source.name.endswith(".tmp")
                ):
                    continue

                destination = self.mirror_root / relative
                self._atomic_copy(source, destination)
                copied += 1

        print(
            f"[Drive checkpoint] tree sync complete: "
            f"reason={reason}, files={copied}",
            flush=True,
        )
        return True

    def restore_if_local_empty(self):
        """
        Restore a Drive snapshot only when RUN_ROOT has no checkpoint files.

        Every mirrored checkpoint is validated before it is copied. Every
        restored local checkpoint is validated again after the copy.
        Existing local files are never overwritten.
        """
        if not self.enabled:
            print(
                "Drive restore skipped: mirror is disabled.",
                flush=True,
            )
            return 0

        read_checkpoint = self._checkpoint_reader()

        local_checkpoints = self._local_checkpoint_paths()
        if local_checkpoints:
            for path in local_checkpoints:
                read_checkpoint(path)

            print(
                "Drive restore skipped: local checkpoint(s) already exist "
                "and passed integrity validation.",
                flush=True,
            )
            return 0

        mirror_checkpoints = self._mirror_checkpoint_paths()
        if not mirror_checkpoints:
            print(
                "No Drive checkpoint found; startup will use the existing "
                "Git/local recovery path.",
                flush=True,
            )
            return 0

        valid_mirror_checkpoints = []
        for checkpoint in mirror_checkpoints:
            try:
                read_checkpoint(checkpoint)
                valid_mirror_checkpoints.append(checkpoint)
            except Exception as exc:
                print(
                    "WARNING: ignoring invalid mirrored checkpoint "
                    f"{checkpoint}: {type(exc).__name__}: {exc}",
                    flush=True,
                )

        if not valid_mirror_checkpoints:
            print(
                "WARNING: no valid Drive checkpoints were found; "
                "falling back to the existing Git/local recovery path.",
                flush=True,
            )
            return 0

        self.run_root.mkdir(parents=True, exist_ok=True)
        restored = 0

        # Restore only files that are absent locally. In particular, never
        # overwrite a local file if another recovery mechanism has already
        # populated it.
        for source in self.mirror_root.rglob("*"):
            if not source.is_file():
                continue

            relative = source.relative_to(self.mirror_root)

            if (
                "__pycache__" in relative.parts
                or ".pytest_cache" in relative.parts
                or source.suffix == ".pyc"
                or source.name.endswith(".tmp")
            ):
                continue

            if (
                source.name == "checkpoint.json"
                and "evidence" in source.parts
                and source not in valid_mirror_checkpoints
            ):
                continue

            destination = self.run_root / relative
            if destination.exists():
                continue

            self._atomic_copy(source, destination)
            restored += 1

        # Validate the local restored copies, not just the Drive originals.
        restored_checkpoints = self._local_checkpoint_paths()
        if not restored_checkpoints:
            raise RuntimeError(
                "Drive restore copied files but no local checkpoint "
                "was restored."
            )

        for checkpoint in restored_checkpoints:
            read_checkpoint(checkpoint)

        print(
            f"Drive restore complete: restored {restored} file(s), "
            f"validated {len(restored_checkpoints)} checkpoint(s).",
            flush=True,
        )
        return restored


class GitPersistence:
    """Optional GitHub persistence for local C19 run artifacts."""

    def __init__(self, token):
        self.token = token
        self.auth_header = make_auth_header(token)
        self.lock = threading.Lock()
        self.last_sync = 0.0
        self.verified_stages = set()
        self.ready = False

    def git(self, *args, authenticated=False, check=True):
        command = ["git"]

        if authenticated and self.auth_header:
            command.extend([
                "-c",
                f"http.extraheader={self.auth_header}",
            ])

        command.extend(args)

        return run(
            command,
            cwd=PERSIST_REPO,
            check=check,
        )

    def has_origin(self):
        result = subprocess.run(
            ["git", "remote", "get-url", "origin"],
            cwd=PERSIST_REPO,
            text=True,
            capture_output=True,
        )
        return result.returncode == 0

    def initialize(self):
        PERSIST_REPO.mkdir(parents=True, exist_ok=True)

        if not (PERSIST_REPO / ".git").is_dir():
            run(["git", "init", str(PERSIST_REPO)])

        if self.has_origin():
            existing_origin = git_output(
                "remote",
                "get-url",
                "origin",
                cwd=PERSIST_REPO,
            ).rstrip("/").lower()

            expected_origin = REPO_URL.rstrip("/").lower()
            if existing_origin != expected_origin:
                raise RuntimeError(
                    "Persistence checkout has an unexpected origin: "
                    f"{existing_origin}"
                )
        else:
            run(
                ["git", "remote", "add", "origin", REPO_URL],
                cwd=PERSIST_REPO,
            )

        local_ref = f"refs/heads/{PERSIST_BRANCH}"
        remote_ref = f"refs/remotes/origin/{PERSIST_BRANCH}"

        # A missing remote branch is an expected first-run condition.
        fetch = run(
            [
                "git",
                "fetch",
                "--depth=1",
                "origin",
                f"+refs/heads/{PERSIST_BRANCH}:{remote_ref}",
            ],
            cwd=PERSIST_REPO,
            check=False,
        )

        remote_exists = git_ref_exists(
            remote_ref,
            cwd=PERSIST_REPO,
        )
        local_exists = git_ref_exists(
            local_ref,
            cwd=PERSIST_REPO,
        )

        if local_exists:
            # Same-VM reruns land here. Preserve the local branch and its
            # commits rather than trying to create it again as an orphan.
            run(
                ["git", "checkout", PERSIST_BRANCH],
                cwd=PERSIST_REPO,
            )
            print(
                f"Using existing local persistence branch: "
                f"{PERSIST_BRANCH}",
                flush=True,
            )

            if remote_exists:
                print(
                    "Remote persistence branch also exists; retaining "
                    "the local branch as the recovery source.",
                    flush=True,
                )

        elif remote_exists:
            # New VM with an existing remote persistence branch.
            run(
                [
                    "git",
                    "checkout",
                    "-b",
                    PERSIST_BRANCH,
                    "--track",
                    remote_ref,
                ],
                cwd=PERSIST_REPO,
            )
            print(
                f"Restored persistence branch from origin/{PERSIST_BRANCH}.",
                flush=True,
            )

        else:
            # First-ever run: neither local nor remote branch exists.
            run(
                ["git", "checkout", "--orphan", PERSIST_BRANCH],
                cwd=PERSIST_REPO,
            )
            print(
                f"Created new orphan persistence branch: {PERSIST_BRANCH}",
                flush=True,
            )

        if fetch.returncode != 0 and not remote_exists:
            print(
                "No remote persistence branch was available; "
                "continuing with the local persistence branch.",
                flush=True,
            )

        run(
            ["git", "config", "user.name", "LAWLESS C19 Runner"],
            cwd=PERSIST_REPO,
        )
        run(
            [
                "git",
                "config",
                "user.email",
                "lawless-c19-runner@users.noreply.github.com",
            ],
            cwd=PERSIST_REPO,
        )

        self.ready = True

    def restore_missing_files(self):
        """Restore remote artifacts without overwriting local files."""
        remote_run = PERSIST_REPO / "c19-run"

        if not remote_run.is_dir():
            print(
                "No remote C19 snapshot found; using local run directory.",
                flush=True,
            )
            return

        RUN_ROOT.mkdir(parents=True, exist_ok=True)
        restored = 0

        for source in remote_run.rglob("*"):
            if not source.is_file():
                continue

            relative = source.relative_to(remote_run)
            destination = RUN_ROOT / relative

            if destination.exists():
                continue

            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            restored += 1

        print(
            f"Restored {restored} missing files from {PERSIST_BRANCH}.",
            flush=True,
        )

    def stage_markers(self):
        if not RUN_ROOT.exists():
            return set()

        return {
            str(path.relative_to(RUN_ROOT))
            for path in RUN_ROOT.rglob("stage_verified.json")
            if path.is_file()
        }

    def sync(self, reason="scheduled"):
        if not self.ready:
            return

        with self.lock:
            try:
                RUN_ROOT.mkdir(parents=True, exist_ok=True)

                snapshot = PERSIST_REPO / "c19-run"

                if snapshot.exists():
                    shutil.rmtree(snapshot)

                shutil.copytree(
                    RUN_ROOT,
                    snapshot,
                    ignore=shutil.ignore_patterns(
                        "__pycache__",
                        ".pytest_cache",
                        "*.pyc",
                    ),
                )

                run(
                    ["git", "add", "-A", "c19-run"],
                    cwd=PERSIST_REPO,
                )

                changed = (
                    subprocess.run(
                        ["git", "diff", "--cached", "--quiet"],
                        cwd=PERSIST_REPO,
                    ).returncode != 0
                )

                if not changed:
                    self.last_sync = time.monotonic()
                    print(
                        f"Persistence sync ({reason}): no changes.",
                        flush=True,
                    )
                    return

                timestamp = datetime.now(timezone.utc).isoformat()

                run(
                    [
                        "git",
                        "commit",
                        "-m",
                        f"C19 checkpoint snapshot: {reason} ({timestamp})",
                    ],
                    cwd=PERSIST_REPO,
                )

                if not self.token:
                    print(
                        "Snapshot committed locally, but not pushed: "
                        "GITHUB_TOKEN is not configured.",
                        flush=True,
                    )
                    self.last_sync = time.monotonic()
                    return

                self.git(
                    "push",
                    "origin",
                    f"HEAD:refs/heads/{PERSIST_BRANCH}",
                    authenticated=True,
                )

                self.last_sync = time.monotonic()

                print(
                    f"Persistence sync successful: {reason}; "
                    f"branch={PERSIST_BRANCH}",
                    flush=True,
                )

            except Exception as exc:
                print(
                    f"WARNING: persistence sync failed ({reason}): "
                    f"{type(exc).__name__}: {exc}. "
                    "The local run continues; local checkpoints are retained.",
                    flush=True,
                )

    def monitor(self, stop_event):
        self.verified_stages = self.stage_markers()
        self.last_sync = time.monotonic()

        while not stop_event.wait(MONITOR_INTERVAL_SECONDS):
            try:
                current_markers = self.stage_markers()
                newly_verified = current_markers - self.verified_stages

                if newly_verified:
                    self.verified_stages.update(newly_verified)
                    self.sync(
                        reason="stage-verified-" +
                        ",".join(sorted(newly_verified)),
                    )
                    continue

                elapsed = time.monotonic() - self.last_sync

                if elapsed >= PERSIST_INTERVAL_SECONDS:
                    self.sync(reason="periodic")

            except Exception as exc:
                print(
                    f"WARNING: persistence monitor error: {exc}",
                    flush=True,
                )


def install_drive_checkpoint_hook(mirror):
    """
    Wrap the exact writer alias used by comparison_orchestrator.

    The original atomic local write always happens first. A Drive mirror
    failure is logged and does not turn a successful local checkpoint
    into a failed experiment episode.
    """
    from lawless.optimization import comparison_orchestrator

    original_writer = comparison_orchestrator.atomic_write_checkpoint

    def durable_atomic_write_checkpoint(path, payload):
        result = original_writer(path, payload)

        try:
            mirror.sync_file(Path(path))
        except Exception as exc:
            print(
                "WARNING: local checkpoint succeeded, but Drive mirror "
                f"failed: {type(exc).__name__}: {exc}. "
                "The local checkpoint remains valid.",
                flush=True,
            )

        return result

    comparison_orchestrator.atomic_write_checkpoint = (
        durable_atomic_write_checkpoint
    )

    print(
        "Drive checkpoint hook installed on "
        "comparison_orchestrator.atomic_write_checkpoint.",
        flush=True,
    )


def pin_repository_to_run_commit():
    marker = RUN_ROOT / ".checkout_commit"

    if marker.is_file():
        recorded_commit = marker.read_text(
            encoding="utf-8"
        ).strip()

        if recorded_commit:
            print(
                f"Found recorded run commit: {recorded_commit}",
                flush=True,
            )

            fetched = run(
                ["git", "fetch", "origin", recorded_commit],
                cwd=REPO_ROOT,
                check=False,
            )

            if fetched.returncode == 0:
                run(
                    ["git", "checkout", "--detach", recorded_commit],
                    cwd=REPO_ROOT,
                )

                actual = git_output(
                    "rev-parse",
                    "HEAD",
                    cwd=REPO_ROOT,
                )

                if actual != recorded_commit:
                    raise RuntimeError(
                        "Could not restore the exact recorded run commit."
                    )

                return actual

            print(
                "Recorded commit could not be fetched; "
                "falling back to the current branch head.",
                flush=True,
            )

    resolved = git_output(
        "rev-parse",
        f"origin/{BRANCH}",
        cwd=REPO_ROOT,
    )

    run(
        ["git", "checkout", "--detach", resolved],
        cwd=REPO_ROOT,
    )

    actual = git_output(
        "rev-parse",
        "HEAD",
        cwd=REPO_ROOT,
    )

    if actual != resolved:
        raise RuntimeError(
            "Branch-head checkout verification failed."
        )

    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    marker.write_text(actual + "\n", encoding="utf-8")

    return actual


def install_episode_throughput_reporter():
    from lawless.optimization.pilot_adapter import PilotAdapter

    original = PilotAdapter.run_episode
    stats = {
        "count": 0,
        "steps": 0,
        "started": None,
    }

    def measured_run_episode(self, vector, seed):
        if stats["started"] is None:
            stats["started"] = time.perf_counter()

        episode_started = time.perf_counter()
        result = original(self, vector, seed)
        episode_elapsed = max(
            time.perf_counter() - episode_started,
            1e-9,
        )

        stats["count"] += 1

        steps = 0
        if isinstance(result, dict):
            steps = int(result.get("steps", 0) or 0)

        stats["steps"] += steps

        if stats["count"] >= 3:
            total_elapsed = max(
                time.perf_counter() - stats["started"],
                1e-9,
            )
            cumulative_rate = stats["steps"] / total_elapsed
            episode_rate = steps / episode_elapsed

            print(
                "[C19 throughput] "
                f"episode={stats['count']} "
                f"episode_steps={steps} "
                f"episode_elapsed={episode_elapsed:.2f}s "
                f"episode_steps_per_sec={episode_rate:.2f} "
                f"cumulative_steps={stats['steps']} "
                f"cumulative_steps_per_sec={cumulative_rate:.2f}",
                flush=True,
            )

        return result

    PilotAdapter.run_episode = measured_run_episode


def main():
    try:
        from google.colab import userdata  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "This driver must be run inside Google Colab. "
            "Use the local test procedure for simulated Drive testing."
        ) from exc

    RUN_ROOT.mkdir(parents=True, exist_ok=True)

    # Drive is an additional durable mirror. If mounting fails or is
    # declined, the existing local/Git recovery path remains available.
    drive_mirror = DriveCheckpointMirror.connect(RUN_ROOT)

    token = get_optional_github_token()
    persistence = GitPersistence(token)

    # Recover the repository before any checkpoint operation that imports
    # lawless. Drive mounting itself does not require the package.
    if REPO_ROOT.exists():
        if not (REPO_ROOT / ".git").is_dir():
            raise RuntimeError(
                f"{REPO_ROOT} exists but is not a Git checkout."
            )

        origin = git_output(
            "remote",
            "get-url",
            "origin",
            cwd=REPO_ROOT,
        ).rstrip("/").lower()

        if origin != REPO_URL.rstrip("/").lower():
            raise RuntimeError(
                f"Unexpected repository origin: {origin}"
            )

        run(
            ["git", "fetch", "origin", BRANCH],
            cwd=REPO_ROOT,
        )

    else:
        run(
            [
                "git",
                "clone",
                "--branch",
                BRANCH,
                "--single-branch",
                REPO_URL,
                str(REPO_ROOT),
            ]
        )

    # Bootstrap the package before Drive restore. In particular,
    # DriveCheckpointMirror._checkpoint_reader() imports
    # lawless.optimization.pilot_recovery.
    run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-e",
            str(REPO_ROOT),
        ]
    )

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    # Restore Drive state before Git's restore_missing_files() runs.
    # Git restoration only fills missing files, so it cannot overwrite
    # the Drive-restored checkpoint.
    drive_mirror.restore_if_local_empty()

    persistence.initialize()
    persistence.restore_missing_files()

    # Validate the final local state after both Drive and Git recovery.
    # A corrupt local checkpoint is a hard stop rather than an invitation
    # to silently start over or overwrite it with a stale mirror.
    if drive_mirror.enabled:
        drive_mirror.validate_local_checkpoints()

    resolved_commit = pin_repository_to_run_commit()

    required_file = (
        REPO_ROOT / "lawless" / "optimization" / "full_run.py"
    )

    if not required_file.is_file():
        raise RuntimeError(
            f"Commit {resolved_commit} does not contain "
            "lawless/optimization/full_run.py. Refusing to run."
        )

    # pin_repository_to_run_commit() may have checked out a different
    # commit from the initially fetched branch head. Reinstall so the
    # editable package and imported code match the exact run commit.
    run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-e",
            str(REPO_ROOT),
        ]
    )

    # Keep the pinned checkout first on the import path.
    if str(REPO_ROOT) in sys.path:
        sys.path.remove(str(REPO_ROOT))
    sys.path.insert(0, str(REPO_ROOT))

    # Revalidate after pinning, using the checkpoint reader from the
    # exact source commit selected for this run.
    if drive_mirror.enabled:
        drive_mirror.validate_local_checkpoints()

    print(f"Repository: {REPO_URL}", flush=True)
    print(f"Branch: {BRANCH}", flush=True)
    print(
        f"Resolved checkout commit: {resolved_commit}",
        flush=True,
    )
    print(f"Verified runner: {required_file}", flush=True)
    print(
        f"Local checkpoint directory: {RUN_ROOT}",
        flush=True,
    )
    print(
        f"Remote persistence branch: {PERSIST_BRANCH}",
        flush=True,
    )
    print(
        f"Remote persistence enabled: {bool(token)}",
        flush=True,
    )
    print(
        f"Drive checkpoint mirror enabled: {drive_mirror.enabled}",
        flush=True,
    )

    from lawless.optimization.full_run import run_all_stages

    # Install the writer wrapper only after the project is importable.
    install_drive_checkpoint_hook(drive_mirror)
    install_episode_throughput_reporter()

    stop_event = threading.Event()
    monitor_thread = threading.Thread(
        target=persistence.monitor,
        args=(stop_event,),
        name="c19-persistence-monitor",
        daemon=True,
    )
    monitor_thread.start()

    try:
        print(
            "Starting/resuming C19 using the existing stage ladder "
            "and promotion gates.",
            flush=True,
        )

        run_all_stages(
            repo_root=REPO_ROOT,
            run_root=RUN_ROOT,
            max_steps=MAX_STEPS,
        )

        print(
            "C19 stage runner completed.",
            flush=True,
        )

    finally:
        stop_event.set()
        monitor_thread.join(timeout=10)

        # Preserve the full run artifacts on Drive, not just checkpoints.
        try:
            drive_mirror.sync_tree(reason="final")
        except Exception as exc:
            print(
                "WARNING: final Drive tree sync failed: "
                f"{type(exc).__name__}: {exc}.",
                flush=True,
            )

        # Existing Git persistence behavior remains in place.
        persistence.sync(reason="final")


if __name__ == "__main__":
    main()
