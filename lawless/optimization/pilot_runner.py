
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import torch

from lawless.optimization.compare import (
    METHODS, build_optimizer, write_comparison,
)
from lawless.optimization.evaluator import flatten_parameters
from lawless.optimization.pilot_adapter import PilotAdapter, PilotTimeout
from lawless.optimization.pilot_authorization import (
    inspect_authorization, planned_identity, planned_manifest,
    schedule_identity, write_json,
)
from lawless.optimization.pilot_accounting import RecoveryAccounting
from lawless.optimization.pilot_recovery import (
    atomic_write_checkpoint, read_checkpoint,
    require_checkpoint_fields, validate_accounting,
    verify_resume_identity,
)
from lawless.optimization.pilot_optimizer_state import (
    _decode, _encode, restore_optimizer, snapshot_optimizer,
)
from lawless.optimization.pilot_watchdog import (
    UTCDeadline, process_start_token,
)

SEARCH_SEEDS = (11, 23, 37)
HELDOUT_SEEDS = (101, 211, 307)
GENERATIONS, POPULATION, SIGMA, OPT_SEED = 10, 6, 0.1, 7
MAX_STEPS, WALL_SECONDS = 2400, 7200


PRODUCTION_SCHEDULE = {
    "methods": list(METHODS),
    "generations": GENERATIONS,
    "population": POPULATION,
    "sigma": SIGMA,
    "optimizer_seed": OPT_SEED,
    "search_seeds": list(SEARCH_SEEDS),
    "heldout_seeds": list(HELDOUT_SEEDS),
    "max_steps": MAX_STEPS,
    "wall_seconds": WALL_SECONDS,
}

SCHEDULE_FIELDS = tuple(PRODUCTION_SCHEDULE)


def _normalize_schedule(schedule):
    if schedule is None:
        result = dict(PRODUCTION_SCHEDULE)
    else:
        if not isinstance(schedule, dict):
            raise TypeError("schedule must be a dictionary")

        unknown = set(schedule) - set(SCHEDULE_FIELDS)
        if unknown:
            raise ValueError(
                f"Unknown schedule fields: {sorted(unknown)}"
            )

        result = dict(PRODUCTION_SCHEDULE)
        result.update(schedule)

    methods = result["methods"]
    if (
        not isinstance(methods, list)
        or not methods
        or any(
            not isinstance(item, str) or item not in METHODS
            for item in methods
        )
        or len(set(methods)) != len(methods)
    ):
        raise ValueError("Invalid schedule methods")

    for name in (
        "generations", "population", "optimizer_seed",
        "max_steps", "wall_seconds",
    ):
        value = result[name]
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value <= 0
        ):
            raise ValueError(f"Invalid schedule field: {name}")

    if not isinstance(result["sigma"], (int, float)) or (
        isinstance(result["sigma"], bool)
        or not float(result["sigma"]) > 0
        or not float(result["sigma"]) < float("inf")
    ):
        raise ValueError("Invalid schedule sigma")

    for name in ("search_seeds", "heldout_seeds"):
        values = result[name]
        if (
            not isinstance(values, list)
            or not values
            or any(
                isinstance(seed, bool)
                or not isinstance(seed, int)
                for seed in values
            )
            or len(set(values)) != len(values)
        ):
            raise ValueError("Invalid schedule field: " + name)

    overlap = sorted(set(result["search_seeds"]) & set(result["heldout_seeds"]))
    if overlap:
        raise ValueError("Overlapping search and heldout seeds: " + str(overlap))

    # Require canonical JSON-serializable primitive values.
    result["sigma"] = float(result["sigma"])
    return result


def _schedule_candidate_budget(schedule):
    return (
        len(schedule["methods"])
        * (
            schedule["generations"] * schedule["population"]
            + 1
        )
    )


def _is_production_schedule(schedule):
    return schedule == PRODUCTION_SCHEDULE

SOURCE_INVENTORY = (
    "lawless/optimization/pilot_runner.py",
    "lawless/optimization/pilot_recovery.py",
    "lawless/optimization/pilot_optimizer_state.py",
    "lawless/optimization/pilot_accounting.py",
    "lawless/optimization/pilot_adapter.py",
    "lawless/optimization/pilot_watchdog.py",
    "lawless/optimization/pilot_authorization.py",
    "lawless/optimization/compare.py",
    "lawless/optimization/evaluator.py",
    "lawless/optimization/ga.py",
    "lawless/optimization/es.py",
    "lawless/optimization/cmaes.py",
    "lawless/controllers/memory.py",
)

PAYLOAD_FIELDS = (
    "experiment_id", "manifest_sha256", "schedule_manifest_sha256",
    "checkout_commit", "source_sha256", "source_hashes",
    "deadline_epoch", "started_utc", "accounting", "method_index",
    "generation_index", "candidate_index", "phase",
    "optimizer_state", "current_candidates", "fitnesses",
    "records", "summaries", "heldout", "method_started_epoch",
    "heldout_vector", "heldout_pending_score",
    "authorization_budget", "schedule",
)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def _canonical_hash(value):
    import hashlib
    data = json.dumps(
        value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def _source_hashes(root):
    import hashlib
    result = {}
    for relative in SOURCE_INVENTORY:
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(
                f"Recovery source missing: {relative}"
            )
        result[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def _accounting_gate(accounting):
    snapshot = accounting.snapshot()
    # The recovery validator uses singular names; the accounting
    # snapshot intentionally retains its plural counter names.
    validate_accounting({
        "candidate_started": snapshot["candidates_started"],
        "episode_started": snapshot["episodes_started"],
        "episode_completed": snapshot["episodes_completed"],
        "fitness_recorded": snapshot["fitnesses_recorded"],
        "candidate_committed": snapshot["candidates_committed"],
    })
    accounting.validate()
    return snapshot


def _new_state(decision, hashes, deadline_epoch, schedule):
    return {
        "experiment_id": "lawless-pilot-recovery-v1",
        "manifest_sha256": planned_identity(),
        "schedule_manifest_sha256": decision[
            "schedule_manifest_sha256"
        ],
        "checkout_commit": decision["checkout_commit"],
        "source_hashes": hashes,
        "source_sha256": _canonical_hash(hashes),
        "deadline_epoch": float(deadline_epoch),
        "started_utc": utc_now(),
        "accounting": RecoveryAccounting().snapshot(),
        "method_index": 0,
        "generation_index": 0,
        "candidate_index": 0,
        "phase": "search",
        "optimizer_state": None,
        "current_candidates": None,
        "fitnesses": [],
        "records": [],
        "summaries": [],
        "heldout": [],
        "method_started_epoch": None,
        "heldout_vector": None,
        "heldout_pending_score": None,
        "authorization_budget": decision[
            "authorized_candidate_evaluations"
        ],
        "schedule": schedule,
    }


def _save(path, state, accounting):
    state["accounting"] = _accounting_gate(accounting)
    require_checkpoint_fields(state, PAYLOAD_FIELDS)
    return atomic_write_checkpoint(path, state)


def _restore(path, decision, hashes, schedule):
    state = read_checkpoint(path)
    require_checkpoint_fields(state, PAYLOAD_FIELDS)

    expected = {
        "experiment_id": "lawless-pilot-recovery-v1",
        "manifest_sha256": planned_identity(),
        "schedule_manifest_sha256": decision[
            "schedule_manifest_sha256"
        ],
        "checkout_commit": decision["checkout_commit"],
        "source_sha256": _canonical_hash(hashes),
    }
    verify_resume_identity(state, expected)

    if state["source_hashes"] != hashes:
        raise ValueError("Checkpoint source inventory differs")
    if state["authorization_budget"] != (
        decision["authorized_candidate_evaluations"]
    ):
        raise ValueError("Checkpoint authorization budget differs")
    if state["schedule"] != schedule:
        raise ValueError("Checkpoint schedule differs")

    if state["phase"] not in ("search", "heldout", "done"):
        raise ValueError("Invalid checkpoint phase")
    if not 0 <= state["method_index"] <= len(schedule["methods"]):
        raise ValueError("Invalid checkpoint method position")
    if not 0 <= state["generation_index"] <= schedule["generations"]:
        raise ValueError("Invalid checkpoint generation position")
    if not 0 <= state["candidate_index"] <= schedule["population"]:
        raise ValueError("Invalid checkpoint candidate position")

    accounting = RecoveryAccounting.restore(state["accounting"])
    _accounting_gate(accounting)
    return state, accounting


class _StopAwareDeadline:
    def __init__(self, epoch, stop):
        self.deadline = UTCDeadline(epoch)
        self.stop = stop

    def check(self):
        if self.stop["requested"]:
            raise PilotTimeout("Watchdog requested graceful stop")
        self.deadline.check()


def _candidate_receipts(accounting, candidate_id, phase):
    return [
        dict(item) for item in accounting.receipts
        if item["candidate_id"] == candidate_id
        and item["phase"] == phase
    ]


def _episode_details(accounting, candidate_id, phase):
    return [
        {
            "seed": item["seed"],
            "success": item["success"],
            "steps": item["steps"],
        }
        for item in _candidate_receipts(
            accounting, candidate_id, phase
        )
    ]


def _watchdog_start(root, deadline_epoch):
    if not hasattr(signal, "SIGUSR1"):
        raise RuntimeError("SIGUSR1 watchdog requires a POSIX host")
    token = process_start_token(os.getpid())
    if token is None:
        raise RuntimeError("Cannot identify runner process start token")

    return subprocess.Popen(
        [
            sys.executable, "-m",
            "lawless.optimization.pilot_watchdog",
            "--pid", str(os.getpid()),
            "--start-token", str(token),
            "--deadline-epoch", str(deadline_epoch),
        ],
        cwd=root,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _stop_watchdog(process):
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def _result(terminal, error, state, accounting, out, search_complete):
    return {
        "terminal_status": terminal,
        "search_complete": search_complete,
        "candidate_starts": accounting.candidates_started,
        "episode_starts": accounting.episodes_started,
        "accounting": accounting.snapshot(),
        "heldout": state["heldout"],
        "error": error,
        "run_root": str(out),
    }


def _run_pilot_impl(
    repo_root,
    authorization_path,
    run_root,
    *,
    resume=False,
    adapter_factory=None,
    watchdog_enabled=True,
    schedule=None,
):
    root = Path(repo_root).resolve()
    out = Path(run_root).resolve()
    checkpoint_path = out / "checkpoint.json"

    schedule = _normalize_schedule(schedule)
    scheduled_budget = _schedule_candidate_budget(schedule)

    if resume:
        if not out.is_dir() or not checkpoint_path.is_file():
            raise FileNotFoundError("Resume requires an existing checkpoint")
    else:
        out.mkdir(parents=True, exist_ok=False)

    # Authorization binds the exact normalized schedule on both
    # fresh launch and resume. Denial occurs before source inventory
    # collection, adapter construction, or execution.
    schedule_hash = schedule_identity(schedule, scheduled_budget)

    decision = inspect_authorization(
        root,
        authorization_path,
        schedule,
        scheduled_budget,
    )
    write_json(out / "preflight.json", decision)

    if decision.get("authorized") is not True:
        raise PermissionError("Pilot authorization denied")

    if decision.get("schedule_manifest_sha256") != schedule_hash:
        raise PermissionError(
            "Authorization schedule identity differs from normalized schedule"
        )

    if (
        decision.get("authorized_candidate_evaluations")
        != scheduled_budget
    ):
        raise PermissionError(
            "Authorized candidate-evaluation budget differs from schedule"
        )

    hashes = _source_hashes(root)

    if resume:
        state, accounting = _restore(
            checkpoint_path, decision, hashes, schedule
        )
    else:
        deadline_epoch = time.time() + schedule["wall_seconds"]
        state = _new_state(
            decision, hashes, deadline_epoch, schedule
        )
        accounting = RecoveryAccounting()
        _save(checkpoint_path, state, accounting)

    torch.set_num_threads(1)
    if torch.cuda.is_initialized():
        raise RuntimeError("CUDA must not be initialized for C9")

    initial = flatten_parameters(
        __import__(
            "lawless.controllers.memory",
            fromlist=["MemoryController"],
        ).MemoryController(seed=OPT_SEED)
    ).detach().cpu()

    stop = {"requested": False}
    previous_handler = None
    handler_installed = False
    watchdog = None


    def request_stop(_signum, _frame):
        stop["requested"] = True


    if hasattr(signal, "SIGUSR1"):
        previous_handler = signal.signal(
            signal.SIGUSR1, request_stop
        )
        handler_installed = True


    deadline = _StopAwareDeadline(state["deadline_epoch"], stop)
    factory = adapter_factory or PilotAdapter
    terminal, error = "completed", None


    try:
        if watchdog_enabled:
            watchdog = _watchdog_start(root, state["deadline_epoch"])

        while state["method_index"] < len(schedule["methods"]):
            deadline.check()
            name = schedule["methods"][state["method_index"]]

            optimizer = build_optimizer(
                name, initial.clone(), schedule["population"], schedule["sigma"], schedule["optimizer_seed"]
            )
            if state["optimizer_state"] is not None:
                restore_optimizer(optimizer, state["optimizer_state"])
            else:
                state["optimizer_state"] = snapshot_optimizer(optimizer)
                state["method_started_epoch"] = time.time()
                _save(checkpoint_path, state, accounting)

            adapter = factory(deadline, schedule["max_steps"])

            if state["phase"] == "search":
                while state["generation_index"] < schedule["generations"]:
                    deadline.check()

                    if state["current_candidates"] is None:
                        candidates = optimizer.ask()
                        if len(candidates) != schedule["population"]:
                            raise RuntimeError(
                                "Optimizer returned unexpected population"
                            )

                        state["current_candidates"] = _encode(candidates)
                        state["candidate_index"] = 0
                        state["fitnesses"] = []

                        # Persist the post-ask optimizer state. This state
                        # includes any pending population and RNG mutations
                        # required by tell(). On resume, restore this state
                        # rather than the pre-ask state.
                        state["optimizer_state"] = snapshot_optimizer(
                            optimizer
                        )
                        _save(checkpoint_path, state, accounting)

                    candidates = _decode(state["current_candidates"])

                    while state["candidate_index"] < len(candidates):
                        deadline.check()
                        index = state["candidate_index"]
                        candidate_id = (
                            f"search:{name}:{state['generation_index']}:"
                            f"{index}"
                        )

                        active = accounting.active_candidate
                        if active is None:
                            accounting.candidate_start(
                                candidate_id, phase="search"
                            )
                            _save(checkpoint_path, state, accounting)
                            active = accounting.active_candidate

                        if (
                            active["id"] != candidate_id
                            or active["phase"] != "search"
                        ):
                            raise ValueError(
                                "Active candidate differs from checkpoint position"
                            )

                        if active["fitness_recorded"]:
                            if len(state["fitnesses"]) != index + 1:
                                raise ValueError(
                                    "Recorded candidate fitness is missing"
                                )
                        else:
                            completed = _candidate_receipts(
                                accounting, candidate_id, "search"
                            )

                            set_context = getattr(
                                adapter, "set_evaluation_context", None
                            )
                            clear_context = getattr(
                                adapter, "clear_evaluation_context", None
                            )
                            if callable(set_context):
                                set_context(
                                    candidate_id=candidate_id,
                                    phase="search",
                                    method=name,
                                    generation=state["generation_index"],
                                )

                            try:
                                score, details = adapter.evaluate(
                                    candidates[index],
                                    schedule["search_seeds"],
                                    accounting,
                                    completed,
                                    lambda _receipt: _save(
                                        checkpoint_path, state, accounting
                                    ),
                                )
                            finally:
                                if callable(clear_context):
                                    clear_context()
                            if len(details) != len(schedule["search_seeds"]):
                                raise RuntimeError(
                                    "Incomplete search seed coverage"
                                )
                            state["fitnesses"].append(float(score))
                            accounting.fitness_recorded(score)
                            # Persist fitness before candidate commitment.
                            _save(checkpoint_path, state, accounting)

                        accounting.candidate_committed()
                        state["candidate_index"] += 1
                        _save(checkpoint_path, state, accounting)

                    # The last durable checkpoint still contains the
                    # pre-tell optimizer state. A restart therefore replays
                    # tell exactly once from that durable state.
                    fitnesses = list(state["fitnesses"])
                    optimizer.tell(candidates, fitnesses)

                    completed_candidates = (
                        (state["generation_index"] + 1) * schedule["population"]
                    )
                    completed_episodes = (
                        completed_candidates * len(schedule["search_seeds"])
                    )
                    state["records"].append({
                        "method": name,
                        "generation": state["generation_index"] + 1,
                        "candidate_evaluations": completed_candidates,
                        "episodes_total": completed_episodes,
                        "best_fitness": float(max(fitnesses)),
                        "mean_fitness": float(
                            sum(fitnesses) / len(fitnesses)
                        ),
                        "best_so_far": float(optimizer.best_fitness),
                    })

                    state["generation_index"] += 1
                    state["candidate_index"] = 0
                    state["current_candidates"] = None
                    state["fitnesses"] = []
                    state["optimizer_state"] = snapshot_optimizer(
                        optimizer
                    )
                    _save(checkpoint_path, state, accounting)

                if state["generation_index"] == schedule["generations"]:
                    state["summaries"].append({
                        "method": name,
                        "candidate_evaluations": schedule["generations"] * schedule["population"],
                        "episodes": (
                            schedule["generations"] * schedule["population"] * len(schedule["search_seeds"])
                        ),
                        "candidate_budget": schedule["generations"] * schedule["population"],
                        "episode_budget": (
                            schedule["generations"] * schedule["population"] * len(schedule["search_seeds"])
                        ),
                        "runtime_seconds": max(
                            0.0,
                            time.time() - state["method_started_epoch"],
                        ),
                        "best_fitness": float(optimizer.best_fitness),
                        "best_vector": optimizer.best_vector.tolist(),
                        "seed_schedule": list(schedule["search_seeds"]),
                        "seed": schedule["optimizer_seed"],
                        "generations": schedule["generations"],
                        "population": schedule["population"],
                        "sigma": schedule["sigma"],
                    })
                    state["heldout_vector"] = _encode(
                        optimizer.best_vector.detach().cpu()
                    )
                    state["phase"] = "heldout"
                    _save(checkpoint_path, state, accounting)

            if state["phase"] == "heldout":
                candidate_id = f"heldout:{name}"
                active = accounting.active_candidate

                if active is None:
                    accounting.candidate_start(
                        candidate_id, phase="heldout"
                    )
                    _save(checkpoint_path, state, accounting)
                    active = accounting.active_candidate

                if (
                    active["id"] != candidate_id
                    or active["phase"] != "heldout"
                ):
                    raise ValueError("Heldout candidate identity mismatch")

                if active["fitness_recorded"]:
                    score = float(state["heldout_pending_score"])
                else:
                    vector = _decode(state["heldout_vector"])
                    completed = _candidate_receipts(
                        accounting, candidate_id, "heldout"
                    )

                    set_context = getattr(
                        adapter, "set_evaluation_context", None
                    )
                    clear_context = getattr(
                        adapter, "clear_evaluation_context", None
                    )
                    if callable(set_context):
                        set_context(
                            candidate_id=candidate_id,
                            phase="heldout",
                            method=name,
                            generation=None,
                        )

                    try:
                        score, details = adapter.evaluate(
                            vector,
                            schedule["heldout_seeds"],
                            accounting,
                            completed,
                            lambda _receipt: _save(
                                checkpoint_path, state, accounting
                            ),
                        )
                    finally:
                        if callable(clear_context):
                            clear_context()
                    if len(details) != len(schedule["heldout_seeds"]):
                        raise RuntimeError(
                            "Incomplete heldout seed coverage"
                        )
                    state["heldout_pending_score"] = float(score)
                    accounting.fitness_recorded(score)
                    _save(checkpoint_path, state, accounting)

                details = _episode_details(
                    accounting, candidate_id, "heldout"
                )
                if len(details) != len(schedule["heldout_seeds"]):
                    raise ValueError("Heldout receipt coverage mismatch")

                accounting.candidate_committed()
                state["heldout"].append({
                    "method": name,
                    "score": float(score),
                    "seeds": list(schedule["heldout_seeds"]),
                    "episodes": details,
                })

                state["method_index"] += 1
                state["generation_index"] = 0
                state["candidate_index"] = 0
                state["optimizer_state"] = None
                state["current_candidates"] = None
                state["fitnesses"] = []
                state["method_started_epoch"] = None
                state["heldout_vector"] = None
                state["heldout_pending_score"] = None
                state["phase"] = "search"
                _save(checkpoint_path, state, accounting)

        state["phase"] = "done"
        _save(checkpoint_path, state, accounting)

    except PilotTimeout as exc:
        terminal, error = "timed_out", str(exc)
    except KeyboardInterrupt:
        terminal, error = "interrupted", "KeyboardInterrupt"
    except Exception:
        terminal, error = "failed", traceback.format_exc()

    finally:
        if accounting.active_episode is not None:
            accounting.abandon_interrupted_episode()
        _save(checkpoint_path, state, accounting)
        _stop_watchdog(watchdog)
        if handler_installed:
            signal.signal(signal.SIGUSR1, previous_handler)

    search_complete = (
        len(state["summaries"]) == len(schedule["methods"])
        and len(state["records"]) == len(schedule["methods"]) * schedule["generations"]
        and all(
            item["candidate_evaluations"] == schedule["generations"] * schedule["population"]
            for item in state["summaries"]
        )
    )

    c1_complete = False
    c1 = out / "c1"
    if search_complete and _is_production_schedule(schedule):
        write_comparison({
            "records": state["records"],
            "summaries": state["summaries"],
            "manifest": planned_manifest(),
        }, c1)
        c1_complete = True

    supplement = {
        "schema_version": 1,
        "manifest_sha256": planned_identity(),
        "schedule_manifest_sha256": decision[
            "schedule_manifest_sha256"
        ],
        "terminal_status": terminal,
        "error": error,
        "candidate_starts": accounting.candidates_started,
        "episode_starts": accounting.episodes_started,
        "episodes_completed": accounting.episodes_completed,
        "fitnesses_recorded": accounting.fitnesses_recorded,
        "candidates_committed": accounting.candidates_committed,
        "search_complete": search_complete,
        "c1_complete": c1_complete,
        "heldout": state["heldout"],
        "started_utc": state["started_utc"],
        "ended_utc": utc_now(),
    }
    write_json(out / "pilot_supplement.json", supplement)

    if c1_complete:
        from lawless.optimization.validate_compare import (
            validate_comparison,
        )
        c2_path = out / "c2" / "validation_report.json"
        c2 = validate_comparison(c1, c2_path)
        c2["valid"] = c2.get("passed") is True
        write_json(c2_path, c2)

        from lawless.optimization.provenance import (
            create_provenance, verify_provenance,
        )
        p3_path = out / "c3" / "provenance_manifest.json"
        p3_path.parent.mkdir(parents=True, exist_ok=True)
        create_provenance(root, c1, p3_path)
        p3_report = verify_provenance(p3_path, root, c1)
        write_json(out / "c3" / "verification_report.json", p3_report)

        from lawless.optimization.execution_receipt import (
            create_execution_receipt, verify_execution_receipt,
        )
        c5 = out / "c5"
        c5.mkdir(exist_ok=True)
        receipt_path = c5 / "execution_receipt.json"
        artifact_paths = [
            "manifest.json", "summary.json", "metrics.json",
            "summary.csv", "metrics.csv",
        ]
        create_execution_receipt(
            repo_root=root,
            evidence_dir=c1,
            authorization_path=authorization_path,
            artifact_paths=artifact_paths,
            consumed_budget=accounting.candidates_started,
            started_utc=state["started_utc"],
            ended_utc=utc_now(),
            terminal_status=terminal,
            receipt_path=receipt_path,
        )
        report = verify_execution_receipt(
            receipt_path=receipt_path,
            repo_root=root,
            evidence_dir=c1,
            authorization_path=authorization_path,
            c2_report_path=c2_path,
            provenance_path=p3_path,
        )
        write_json(c5 / "receipt_verification_report.json", report)
    else:
        write_json(out / "incomplete_run.json", {
            "terminal_status": terminal,
            "error": error,
            "search_complete": search_complete,
            "production_schedule": _is_production_schedule(schedule),
            "evidence_withheld_reason": (
                None if _is_production_schedule(schedule)
                else "Reduced test schedule; production evidence withheld"
            ),
            "candidate_starts": accounting.candidates_started,
            "episode_starts": accounting.episodes_started,
            "manifest_sha256": planned_identity(),
            "schedule_manifest_sha256": decision[
                "schedule_manifest_sha256"
            ],
        })

    return _result(
        terminal, error, state, accounting, out, search_complete
    )


def _campaign_evidence_manifest(run_root):
    """
    Build a deterministic evidence manifest accepted by the campaign
    finalization normalizer.
    """
    import hashlib

    root = Path(run_root).resolve(strict=True)

    if not root.is_dir():
        raise ValueError("Evidence run_root must be a directory")

    files = []

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue

        resolved = path.resolve(strict=True)

        if resolved == root or not resolved.is_relative_to(root):
            raise ValueError("Evidence file resolves outside run_root")

        relative = path.relative_to(root).as_posix()

        digest = hashlib.sha256()
        with resolved.open("rb") as stream:
            while True:
                chunk = stream.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)

        files.append({
            "path": relative,
            "sha256": digest.hexdigest(),
        })

    return {"files": files}


def run_pilot(
    repo_root,
    authorization_path,
    run_root,
    *,
    resume=False,
    adapter_factory=None,
    watchdog_enabled=True,
    schedule=None,
    campaign_root=None,
    compute_limit_units=None,
    reservation_allowance_units=None,
):
    """
    Run the pilot, optionally under durable campaign accounting.

    Campaign configuration is all-or-none. Omitting all three campaign
    arguments preserves the legacy runner path.
    """
    campaign_values = (
        campaign_root,
        compute_limit_units,
        reservation_allowance_units,
    )

    configured = tuple(value is not None for value in campaign_values)

    if any(configured) and not all(configured):
        raise ValueError(
            "campaign_root, compute_limit_units, and "
            "reservation_allowance_units must be supplied together"
        )

    if not all(configured):
        return _run_pilot_impl(
            repo_root,
            authorization_path,
            run_root,
            resume=resume,
            adapter_factory=adapter_factory,
            watchdog_enabled=watchdog_enabled,
            schedule=schedule,
        )

    from lawless.optimization.campaign_lifecycle import (
        prepare_campaign_run,
    )

    normalized_schedule = _normalize_schedule(schedule)
    candidate_budget = _schedule_candidate_budget(normalized_schedule)

    session = None

    try:
        # Campaign authorization is deliberately performed before
        # the legacy runner creates or modifies run state.
        session = prepare_campaign_run(
            repo_root=repo_root,
            authorization_path=authorization_path,
            run_root=run_root,
            campaign_root=campaign_root,
            schedule=normalized_schedule,
            candidate_budget=candidate_budget,
            compute_limit_units=compute_limit_units,
            candidate_limit=candidate_budget,
            reservation_allowance_units=reservation_allowance_units,
        )

        # A committed terminal run is immutable: do not invoke the
        # pilot implementation or its adapter on subsequent resumes.
        if session.already_terminal:
            usage = session.existing_usage
            return {
                "terminal_status": usage.terminal_status,
                "campaign_already_terminal": True,
                "existing_usage": usage,
                "run_root": str(Path(run_root).resolve()),
            }

        try:
            result = _run_pilot_impl(
                repo_root,
                authorization_path,
                run_root,
                resume=resume,
                adapter_factory=adapter_factory,
                watchdog_enabled=watchdog_enabled,
                schedule=normalized_schedule,
            )
        except BaseException:
            # Preserve the original exception while making a best-effort
            # durable terminal accounting transition.
            session.prepare_finalization("failed")
            session.commit_finalization()
            raise

        terminal_status = result["terminal_status"]

        evidence_manifest = None
        if terminal_status == "completed":
            evidence_manifest = _campaign_evidence_manifest(run_root)

        session.prepare_finalization(
            terminal_status,
            evidence_manifest=evidence_manifest,
        )
        session.commit_finalization()

        return result

    finally:
        if session is not None:
            session.close()
