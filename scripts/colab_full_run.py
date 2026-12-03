from pathlib import Path
import base64
import copy
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone

from lawless.optimization.pilot_recovery import (
    atomic_write_checkpoint,
    read_checkpoint,
)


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


def _checkpoint_progress(method_state):
    """Return a conservative, ordered progress position for one method."""
    if not isinstance(method_state, dict):
        raise ValueError("Checkpoint method state must be an object")

    generation = method_state.get("generation")
    candidate_index = method_state.get("candidate_index")

    if (
        type(generation) is not int
        or generation < 0
        or type(candidate_index) is not int
        or candidate_index < 0
    ):
        raise ValueError("Invalid checkpoint method progress")

    status = method_state.get("status")
    if status == "failed":
        return None

    status_ranks = {
        "pending": 0,
        "running": 1,
        "completed": 2,
    }
    if status not in status_ranks:
        raise ValueError("Unknown checkpoint method status")

    return (
        method_state["generation"],
        method_state["candidate_index"],
        status_ranks[status],
    )


def _valid_checkpoint_receipts(receipts, methods):
    """Validate the durable receipt records used for progress comparison."""
    if not isinstance(receipts, list):
        return False

    if not isinstance(methods, dict):
        return False

    for receipt in receipts:
        if not isinstance(receipt, dict):
            return False

        if receipt.get("method") not in methods:
            return False

        if receipt.get("phase") not in ("search", "heldout"):
            return False

        for key in ("generation", "candidate_index", "seed", "steps"):
            value = receipt.get(key)
            if type(value) is not int or value < 0:
                return False

        if type(receipt.get("success")) is not bool:
            return False

    return True


def recover_c19_ga_generation16(
    local_path,
    drive_path,
    local_backup_path,
    drive_backup_path,
):
    """
    One-time recovery for the verified C19 generation-16 GA checkpoint.

    Preserves both original checkpoint files, validates the exact
    known differences, and promotes the local candidate batch to
    both active checkpoint locations.
    """
    local_path = Path(local_path)
    drive_path = Path(drive_path)
    local_backup_path = Path(local_backup_path)
    drive_backup_path = Path(drive_backup_path)

    paths = (
        local_path,
        drive_path,
        local_backup_path,
        drive_backup_path,
    )
    resolved = [path.resolve() for path in paths]

    if len(set(resolved)) != len(resolved):
        raise ValueError("Checkpoint and backup paths must be distinct")

    if not local_path.is_file() or not drive_path.is_file():
        raise FileNotFoundError(
            "Both active checkpoints must exist before recovery"
        )

    if local_backup_path.exists() or drive_backup_path.exists():
        raise FileExistsError(
            "Recovery backup path already exists; refusing to overwrite"
        )

    local = read_checkpoint(local_path)
    drive = read_checkpoint(drive_path)

    if not isinstance(local, dict) or not isinstance(drive, dict):
        raise ValueError("Checkpoint payloads must be dictionaries")

    # Prove that the three reported differences are the ONLY differences.
    expected_local = copy.deepcopy(drive)
    expected_local["methods"]["GA"]["status"] = "failed"
    expected_local["methods"]["GA"]["error"] = (
        "RuntimeError: Local and Drive checkpoints conflict; "
        "neither was overwritten: S1/evidence/checkpoint.json"
    )

    local_ga = local["methods"]["GA"]
    drive_ga = drive["methods"]["GA"]

    expected_local["methods"]["GA"]["candidate_vectors"] = (
        copy.deepcopy(local_ga["candidate_vectors"])
    )

    if expected_local != local:
        raise RuntimeError(
            "Checkpoint differences exceed the approved GA recovery"
        )

    if drive_ga["status"] != "running":
        raise RuntimeError("Drive GA state is not running")

    if local_ga["status"] != "failed":
        raise RuntimeError("Local GA state is not failed")

    if drive_ga["error"] is not None:
        raise RuntimeError("Drive GA error field is not None")

    schedule = local["schedule"]
    candidate_vectors = local_ga["candidate_vectors"]

    if not isinstance(candidate_vectors, list):
        raise RuntimeError("Local GA candidate batch is not a list")

    if len(candidate_vectors) != schedule["population"]:
        raise RuntimeError("GA candidate batch has the wrong population")

    if local_ga["candidate_index"] != 0:
        raise RuntimeError("GA candidate index is not zero")

    if local_ga["fitnesses"] != []:
        raise RuntimeError("GA fitnesses are not empty")

    if local_ga["generation"] != 16:
        raise RuntimeError("GA generation is not 16")

    if local_ga["generation"] >= schedule["generations"]:
        raise RuntimeError("GA generation is outside the schedule")

    # Preserve both originals before changing either active checkpoint.
    local_backup_path.parent.mkdir(parents=True, exist_ok=True)
    drive_backup_path.parent.mkdir(parents=True, exist_ok=True)

    shutil.copy2(local_path, local_backup_path)
    shutil.copy2(drive_path, drive_backup_path)

    local_hash = hashlib.sha256(local_path.read_bytes()).hexdigest()
    drive_hash = hashlib.sha256(drive_path.read_bytes()).hexdigest()

    if (
        hashlib.sha256(local_backup_path.read_bytes()).hexdigest()
        != local_hash
    ):
        raise RuntimeError("Local recovery backup verification failed")

    if (
        hashlib.sha256(drive_backup_path.read_bytes()).hexdigest()
        != drive_hash
    ):
        raise RuntimeError("Drive recovery backup verification failed")

    # Promote the validated local candidate batch. Preserve every other
    # field, including receipts, identity, schedule, and optimizer state.
    recovered = copy.deepcopy(local)
    recovered_ga = recovered["methods"]["GA"]
    recovered_ga["status"] = "running"
    recovered_ga["error"] = None

    # Write local first, then Drive. Each write is atomic individually.
    # If the second write fails, the preserved originals remain available
    # and the function raises rather than reporting successful recovery.
    atomic_write_checkpoint(local_path, recovered)
    atomic_write_checkpoint(drive_path, recovered)

    local_verified = read_checkpoint(local_path)
    drive_verified = read_checkpoint(drive_path)

    if local_verified != recovered or drive_verified != recovered:
        raise RuntimeError("Recovered checkpoint read-back mismatch")

    if local_path.read_bytes() != drive_path.read_bytes():
        raise RuntimeError("Recovered checkpoint envelope bytes differ")

    print("C19 GA generation-16 recovery verified.", flush=True)
    print(f"Preserved local SHA256: {local_hash}", flush=True)
    print(f"Preserved Drive SHA256: {drive_hash}", flush=True)
    print(f"Recovered receipts: {len(recovered['receipts'])}", flush=True)
    print(
        "Preserved GA candidates: "
        f"{len(recovered_ga['candidate_vectors'])}",
        flush=True,
    )

    return {
        "local_sha256_before": local_hash,
        "drive_sha256_before": drive_hash,
        "receipts": len(recovered["receipts"]),
        "candidates": len(recovered_ga["candidate_vectors"]),
    }


def _candidate_batch_materialized(older_state, newer_state, schedule):
    """
    Return True only for the exact transition from an unmaterialized
    generation to its newly materialized candidate batch.

    All method fields other than candidate_vectors must be identical.
    This does not order two different candidate batches.
    """
    from copy import deepcopy
    from lawless.optimization.pilot_recovery import canonical_bytes

    if not isinstance(older_state, dict) or not isinstance(
        newer_state, dict
    ):
        return False

    if not isinstance(schedule, dict):
        return False

    population = schedule.get("population")
    if type(population) is not int or population <= 0:
        return False

    # This is only the initial batch-materialization transition.
    if (
        older_state.get("status") != "running"
        or newer_state.get("status") != "running"
        or older_state.get("error") is not None
        or newer_state.get("error") is not None
        or older_state.get("generation") != newer_state.get("generation")
        or type(older_state.get("generation")) is not int
        or older_state.get("candidate_index") != 0
        or newer_state.get("candidate_index") != 0
        or older_state.get("fitnesses") != []
        or newer_state.get("fitnesses") != []
        or older_state.get("candidate_vectors") is not None
    ):
        return False

    candidates = newer_state.get("candidate_vectors")
    if not isinstance(candidates, list) or len(candidates) != population:
        return False

    # Compare the complete method states after removing only the one
    # field whose transition this predicate is designed to recognize.
    older_normalized = deepcopy(older_state)
    newer_normalized = deepcopy(newer_state)

    older_normalized["candidate_vectors"] = None
    newer_normalized["candidate_vectors"] = None

    return (
        canonical_bytes(older_normalized)
        == canonical_bytes(newer_normalized)
    )


def _checkpoint_relation(local_payload, drive_payload):
    """
    Compare two validated checkpoint payloads.

    Returns one of:
        "equal", "local_ahead", "drive_ahead", "conflict"

    This function never selects a winner based only on receipt count.
    """
    from lawless.optimization.pilot_recovery import canonical_bytes

    if not isinstance(local_payload, dict) or not isinstance(
        drive_payload, dict
    ):
        return "conflict"

    # Identity and schedule must match exactly. In particular, do not
    # normalize or weaken experiment/source/schedule identity here.
    if (
        local_payload.get("identity") != drive_payload.get("identity")
        or local_payload.get("schedule") != drive_payload.get("schedule")
        or local_payload.get("schema_version")
        != drive_payload.get("schema_version")
    ):
        return "conflict"

    local_receipts = local_payload.get("receipts")
    drive_receipts = drive_payload.get("receipts")

    local_methods = local_payload.get("methods")
    drive_methods = drive_payload.get("methods")

    if (
        not isinstance(local_methods, dict)
        or not isinstance(drive_methods, dict)
        or local_methods.keys() != drive_methods.keys()
    ):
        return "conflict"

    if not _valid_checkpoint_receipts(local_receipts, local_methods):
        return "conflict"

    if not _valid_checkpoint_receipts(drive_receipts, drive_methods):
        return "conflict"

    common_length = min(len(local_receipts), len(drive_receipts))

    if local_receipts[:common_length] != drive_receipts[:common_length]:
        return "conflict"

    local_ahead = len(local_receipts) > len(drive_receipts)
    drive_ahead = len(drive_receipts) > len(local_receipts)

    for name in local_methods:
        local_state = local_methods[name]
        drive_state = drive_methods[name]

        try:
            local_progress = _checkpoint_progress(local_state)
            drive_progress = _checkpoint_progress(drive_state)
        except (TypeError, ValueError):
            return "conflict"

        # Failed states cannot be ordered against a different state.
        if local_progress is None or drive_progress is None:
            if canonical_bytes(local_state) != canonical_bytes(drive_state):
                return "conflict"
            continue

        if local_progress < drive_progress:
            drive_ahead = True
        elif drive_progress < local_progress:
            local_ahead = True
        elif canonical_bytes(local_state) != canonical_bytes(drive_state):
            # Equal progress can still represent the one legitimate
            # generation-start transition: candidate batch materialization.
            if _candidate_batch_materialized(
                drive_state,
                local_state,
                local_payload.get("schedule"),
            ):
                local_ahead = True
            elif _candidate_batch_materialized(
                local_state,
                drive_state,
                drive_payload.get("schedule"),
            ):
                drive_ahead = True
            else:
                # Same generation/candidate/status but a difference
                # other than exact batch materialization is a conflict.
                return "conflict"

        if local_ahead and drive_ahead:
            return "conflict"

    if local_ahead and drive_ahead:
        return "conflict"

    if local_ahead:
        return "local_ahead"

    if drive_ahead:
        return "drive_ahead"

    # Equal progress positions and equal receipt histories must have equal
    # complete payloads. This catches differences in fields not represented
    # by the progress tuple.
    if canonical_bytes(local_payload) != canonical_bytes(drive_payload):
        return "conflict"

    return "equal"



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
            cls.enabled = False
            raise RuntimeError(
                "Drive checkpoint persistence is required, but Drive "
                "could not be mounted and verified. Refusing to start "
                "or resume the experiment without its checkpoint mirror."
            ) from exc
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

    def _mirror_path_for(self, local_path):
        local_path = Path(local_path).resolve()
        relative = local_path.relative_to(Path(self.run_root).resolve())
        return Path(DRIVE_CHECKPOINT_ROOT) / relative

    def sync_file(self, source):
        if not self.enabled:
            raise RuntimeError(
                "Drive checkpoint mirror is disabled; refusing sync"
            )

        source = Path(source).resolve()

        try:
            relative = source.relative_to(Path(self.run_root).resolve())
        except ValueError as exc:
            raise ValueError(
                f"Refusing to mirror a file outside RUN_ROOT: {source}"
            ) from exc

        destination = Path(DRIVE_CHECKPOINT_ROOT) / relative

        with self.lock:
            if source.name == "checkpoint.json":
                # Validate local envelope before considering it for mirroring.
                local_payload = self._checkpoint_reader()(source)

                if not destination.exists():
                    self._atomic_copy(source, destination)
                else:
                    # Validate Drive envelope before comparing either side.
                    drive_payload = self._checkpoint_reader()(destination)
                    relation = _checkpoint_relation(
                        local_payload,
                        drive_payload,
                    )

                    if relation == "local_ahead":
                        self._atomic_copy(source, destination)

                    elif relation == "drive_ahead":
                        # Restore the authoritative newer checkpoint locally,
                        # then stop: the in-memory experiment state is stale.
                        self._atomic_copy(destination, source)
                        raise RuntimeError(
                            "Drive checkpoint is ahead of local state; "
                            f"restored Drive version and stopped: {relative}"
                        )

                    elif relation == "equal":
                        pass

                    else:
                        raise RuntimeError(
                            "Local and Drive checkpoints conflict; "
                            f"neither was overwritten: {relative}"
                        )

            else:
                self._atomic_copy(source, destination)

            checkout_marker = Path(self.run_root) / ".checkout_commit"
            if checkout_marker.is_file():
                marker_destination = (
                    Path(DRIVE_CHECKPOINT_ROOT) / ".checkout_commit"
                )
                self._atomic_copy(
                    checkout_marker,
                    marker_destination,
                )

        print(
            f"Mirrored: {relative}",
            flush=True,
        )

    def sync_tree(self, reason="manual"):
        if not self.enabled:
            raise RuntimeError(
                "Drive checkpoint mirror is disabled; refusing tree sync"
            )

        run_root = Path(self.run_root).resolve()
        copied = 0

        with self.lock:
            for source in run_root.rglob("*"):
                if not source.is_file():
                    continue

                if any(
                    part in {
                        "__pycache__",
                        ".pytest_cache",
                    }
                    for part in source.parts
                ):
                    continue

                if (
                    source.suffix in {".pyc", ".tmp"}
                    or source.name.endswith(".tmp")
                ):
                    continue

                if source.name == "checkpoint.json":
                    # All checkpoint writes go through the guarded comparator.
                    self.sync_file(source)
                    continue

                relative = source.relative_to(run_root)
                destination = Path(DRIVE_CHECKPOINT_ROOT) / relative
                self._atomic_copy(source, destination)
                copied += 1

        print(
            f"Drive tree sync complete ({reason}); "
            f"{copied} non-checkpoint file(s) copied.",
            flush=True,
        )

    def restore_if_local_empty(self):
        if not self.enabled:
            raise RuntimeError(
                "Drive checkpoint mirror is disabled; refusing restore"
            )

        local_paths = {
            path.resolve()
            for path in self._local_checkpoint_paths()
        }
        drive_paths = {
            path.resolve()
            for path in self._mirror_checkpoint_paths()
        }

        local_by_relative = {
            path.relative_to(Path(self.run_root).resolve()): path
            for path in local_paths
        }
        drive_by_relative = {
            path.relative_to(Path(DRIVE_CHECKPOINT_ROOT).resolve()): path
            for path in drive_paths
        }

        restored = 0

        with self.lock:
            relatives = sorted(
                set(local_by_relative) | set(drive_by_relative),
                key=str,
            )

            for relative in relatives:
                local_path = (
                    Path(self.run_root) / relative
                )
                drive_path = (
                    Path(DRIVE_CHECKPOINT_ROOT) / relative
                )

                local_exists = local_path.is_file()
                drive_exists = drive_path.is_file()

                if local_exists and drive_exists:
                    local_payload = self._checkpoint_reader()(local_path)
                    drive_payload = self._checkpoint_reader()(drive_path)

                    relation = _checkpoint_relation(
                        local_payload,
                        drive_payload,
                    )

                    if relation == "equal":
                        continue

                    if relation == "local_ahead":
                        self._atomic_copy(local_path, drive_path)
                        continue

                    if relation == "drive_ahead":
                        self._atomic_copy(drive_path, local_path)
                        restored += 1
                        continue

                    raise RuntimeError(
                        "Checkpoint reconciliation conflict; "
                        f"neither copy was overwritten: {relative}"
                    )

                if local_exists:
                    # Validate before seeding a missing Drive checkpoint.
                    self._checkpoint_reader()(local_path)
                    self._atomic_copy(local_path, drive_path)
                    continue

                if drive_exists:
                    # Validate before restoring a missing local checkpoint.
                    self._checkpoint_reader()(drive_path)
                    self._atomic_copy(drive_path, local_path)
                    restored += 1

        # Re-read every local checkpoint after reconciliation.
        self.validate_local_checkpoints()

        print(
            "Drive checkpoint reconciliation complete; "
            f"restored {restored} checkpoint(s).",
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


def require_s1_resume_if_drive_checkpoint_exists(mirror, run_root):
    """
    Refuse to enter the stage ladder if Drive has S1 state that is not
    present and exactly reconciled in the local S1 checkpoint path.
    """
    if not mirror.enabled:
        raise RuntimeError(
            "Drive mirror is not enabled; refusing C19 stage execution"
        )

    drive_path = (
        Path(DRIVE_CHECKPOINT_ROOT)
        / "S1"
        / "evidence"
        / "checkpoint.json"
    )
    local_path = (
        Path(run_root)
        / "S1"
        / "evidence"
        / "checkpoint.json"
    )

    if not drive_path.is_file():
        return

    if not local_path.is_file():
        raise RuntimeError(
            "Drive contains an S1 checkpoint, but the local S1 "
            "checkpoint is missing. Refusing to start the stage ladder "
            "with resume=False."
        )

    local_payload = mirror._checkpoint_reader()(local_path)
    drive_payload = mirror._checkpoint_reader()(drive_path)

    relation = _checkpoint_relation(local_payload, drive_payload)

    if relation != "equal":
        raise RuntimeError(
            "S1 local and Drive checkpoints are not reconciled "
            f"({relation}). Refusing to enter the stage ladder."
        )


def install_drive_checkpoint_hook(mirror):
    from lawless.optimization import comparison_orchestrator

    original = comparison_orchestrator.atomic_write_checkpoint

    def mirrored_atomic_write(path, payload):
        result = original(path, payload)
        mirror.sync_file(Path(path))
        return result

    comparison_orchestrator.atomic_write_checkpoint = (
        mirrored_atomic_write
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

        require_s1_resume_if_drive_checkpoint_exists(
            drive_mirror,
            RUN_ROOT,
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
