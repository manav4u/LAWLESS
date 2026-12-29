"""Resumable, Drive-backed, staged LAWLESS comparison execution."""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import torch

from lawless.controllers.memory import MemoryController
from lawless.optimization.evaluator import flatten_parameters
from lawless.optimization.pilot_adapter import PilotAdapter
from lawless.optimization.pilot_authorization import (
    DELEGATION,
    canonical_hash,
    current_commit,
    planned_identity,
    schedule_identity,
    write_json,
)
from lawless.optimization.comparison_orchestrator import (
    normalize_schedule,
    schedule_manifest,
    run_comparison_experiment,
    verify_comparison_evidence,
)
from lawless.optimization.results_report import (
    build_results_report,
    verify_results_report,
)


METHODS = ["GA", "OpenAI-ES", "CMA-ES"]

# Every population is even, as required by OpenAI-ES.
STAGES = {
    "S0": {
        "generations": 10, "population": 6,
        "search_seeds": [11, 23, 37],
        "heldout_seeds": [101, 211, 307],
    },
    "S1": {
        "generations": 56, "population": 10,
        "search_seeds": [11, 23, 37],
        "heldout_seeds": [101, 211, 307],
    },
    "S2": {
        "generations": 278, "population": 20,
        "search_seeds": [11, 23, 37],
        "heldout_seeds": [101, 211, 307],
    },
    "S3": {
        "generations": 333, "population": 50,
        "search_seeds": [11, 23, 37, 47, 59],
        "heldout_seeds": [101, 211, 307, 401, 503],
    },
    "S4": {
        "generations": 333, "population": 100,
        "search_seeds": [11, 23, 37, 47, 59,
                         61, 71, 83, 97, 109],
        "heldout_seeds": [101, 211, 307, 401, 503,
                          601, 701, 809, 907, 1009],
    },
}

STAGE_ORDER = tuple(STAGES)
AUTHORIZATION_LIFETIME_HOURS = 720


def make_schedule(stage):
    if stage not in STAGES:
        raise ValueError(f"Unknown stage: {stage}")

    values = STAGES[stage]
    return normalize_schedule({
        "methods": list(METHODS),
        "generations": values["generations"],
        "population": values["population"],
        "search_seeds": list(values["search_seeds"]),
        "heldout_seeds": list(values["heldout_seeds"]),
        "sigma": 0.1,
        "seed": 7,
    })


def stage_budget(stage):
    schedule = make_schedule(stage)
    manifest = schedule_manifest(schedule)
    return {
        "candidate_budget": manifest["candidate_budget"],
        "total_candidate_evaluations":
            manifest["total_candidate_evaluations"],
        "episode_budget": manifest["episode_budget"],
    }


def write_delegated_authorization(
    repo_root,
    authorization_path,
    schedule,
):
    """Write stage-scoped delegated authorization for this exact checkout."""
    root = Path(repo_root).resolve()
    schedule = normalize_schedule(schedule)
    manifest = schedule_manifest(schedule)
    commit = current_commit(root)
    now = datetime.now(timezone.utc)

    record = {
        "schema_version": 1,
        "authorized": True,
        "issued_utc": now.isoformat(),
        "expires_utc": (
            now + timedelta(hours=AUTHORIZATION_LIFETIME_HOURS)
        ).isoformat(),
        "checkout_commit": commit,
        "experiment_manifest_sha256": planned_identity(),
        "schedule_manifest_sha256": schedule_identity(
            schedule, manifest["candidate_budget"]
        ),
        "max_candidate_evaluations": manifest["candidate_budget"],
        **DELEGATION,
    }

    write_json(authorization_path, record)
    return record


def make_episode_runner(max_steps=2400):
    """Construct the real, CPU-compatible PilotAdapter episode runner."""
    adapter = PilotAdapter(deadline=None, max_steps=max_steps)

    def episode_runner(vector, seed):
        return adapter.run_episode(vector, seed)

    return episode_runner


def _atomic_progress(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _completed_receipts(checkpoint_path):
    try:
        data = json.loads(
            Path(checkpoint_path).read_text(encoding="utf-8")
        )
        receipts = data.get("receipts", [])
        return len(receipts) if isinstance(receipts, list) else 0
    except (OSError, ValueError, TypeError):
        return 0


def _progress_worker(
    checkpoint_path,
    progress_path,
    stage,
    budget,
    started,
    stop,
    live_counter,
    live_lock,
    baseline_completed,
):
    while not stop.wait(60):
        persisted = min(
            _completed_receipts(checkpoint_path),
            budget,
        )

        with live_lock:
            live_completed = live_counter["completed"]
            running = live_counter["running"]

        live_total = min(
            baseline_completed + live_completed,
            budget,
        )

        done = max(persisted, live_total)
        done = min(done, budget)

        elapsed = time.monotonic() - started

        newly_completed = max(
            0,
            done - baseline_completed,
        )

        rate = (
            newly_completed / elapsed
            if elapsed > 0 and newly_completed > 0
            else 0.0
        )

        remaining = (
            (budget - done) / rate
            if rate > 0
            else None
        )

        progress = {
            "stage": stage,
            "episodes_done": done,
            "episode_budget": budget,
            "episodes_running": running,
            "episodes_completed_this_session": live_completed,
            "persisted_receipts": persisted,
            "elapsed_seconds": round(elapsed, 2),
            "eta_seconds": (
                round(remaining, 2)
                if remaining is not None
                else None
            ),
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        }

        _atomic_progress(progress_path, progress)

        eta_text = (
            f"ETA={remaining:.0f}s"
            if remaining is not None
            else "ETA unknown"
        )

        print(
            f"[{stage}] {done}/{budget} episodes completed | "
            f"running={running} | "
            f"elapsed={elapsed:.0f}s | {eta_text}",
            flush=True,
        )

def verify_stage(stage_dir, stage):
    """Require valid evidence, complete methods, and exact receipt coverage."""
    root = Path(stage_dir).resolve()
    schedule = make_schedule(stage)
    expected = schedule_manifest(schedule)["episode_budget"]

    evidence = verify_comparison_evidence(root / "evidence")
    if evidence["valid"] is not True:
        raise RuntimeError(
            f"{stage}: comparison evidence invalid: {evidence['failures']}"
        )

    results_path = root / "evidence" / "results.json"
    results = json.loads(results_path.read_text(encoding="utf-8"))

    if results.get("schedule") != schedule:
        raise RuntimeError(f"{stage}: schedule mismatch")

    if len(results.get("receipts", [])) != expected:
        raise RuntimeError(f"{stage}: incomplete episode coverage")

    summaries = results.get("summaries", [])
    if len(summaries) != len(METHODS):
        raise RuntimeError(f"{stage}: missing method summaries")

    for summary in summaries:
        if (
            summary.get("status") != "completed"
            or summary.get("generations_completed")
            != schedule["generations"]
            or summary.get("heldout_score") is None
            or summary.get("error") is not None
        ):
            raise RuntimeError(
                f"{stage}: incomplete method: {summary.get('method')}"
            )

    report = verify_results_report(root / "report", root / "evidence")
    if report["valid"] is not True:
        raise RuntimeError(
            f"{stage}: report verification failed: {report['failures']}"
        )

    return {
        "valid": True,
        "stage": stage,
        "episodes": expected,
        "evidence_files_verified": evidence["files_verified"],
        "report_files_verified": report["files_verified"],
    }


def promotion_gate(root, completed_stage):
    """Block promotion unless the preceding stage has verified evidence."""
    if completed_stage not in STAGE_ORDER:
        raise ValueError(f"Unknown stage: {completed_stage}")

    index = STAGE_ORDER.index(completed_stage)
    if index == len(STAGE_ORDER) - 1:
        return {"allowed": False, "reason": "No subsequent stage"}

    stage_dir = Path(root) / completed_stage
    try:
        verification = verify_stage(stage_dir, completed_stage)
    except Exception as exc:
        return {
            "allowed": False,
            "reason": f"Previous-stage evidence not verified: {exc}",
        }

    return {
        "allowed": True,
        "next_stage": STAGE_ORDER[index + 1],
        "verification": verification,
    }


def run_stage(
    repo_root,
    run_root,
    stage,
    *,
    episode_runner=None,
    max_steps=2400,
):
    root = Path(repo_root).resolve()
    output = Path(run_root).resolve() / stage
    evidence_dir = output / "evidence"
    report_dir = output / "report"
    authorization_path = output / "authorization.json"
    progress_path = output / "progress.json"
    checkpoint_path = evidence_dir / "checkpoint.json"

    if stage not in STAGES:
        raise ValueError(f"Unknown stage: {stage}")

    if stage != "S0":
        previous = STAGE_ORDER[STAGE_ORDER.index(stage) - 1]
        gate = promotion_gate(Path(run_root), previous)

        if gate["allowed"] is not True:
            raise PermissionError(
                f"{stage} promotion blocked: {gate['reason']}"
            )

    schedule = make_schedule(stage)
    budget = schedule_manifest(schedule)["episode_budget"]

    output.mkdir(parents=True, exist_ok=True)
    evidence_dir.mkdir(parents=True, exist_ok=True)

    # Re-create only the authorization record. The orchestrator independently
    # validates its exact commit, manifest identity, schedule and budget.
    write_delegated_authorization(
        root,
        authorization_path,
        schedule,
    )

    initial = flatten_parameters(
        MemoryController(seed=7)
    ).detach().cpu()

    underlying_runner = (
        episode_runner or make_episode_runner(max_steps)
    )

    # Count successful episode completions directly. This is independent
    # of the orchestrator's internal checkpoint JSON representation.
    live_lock = threading.Lock()
    live_counter = {
        "completed": 0,
        "running": 0,
    }

    def counted_episode_runner(vector, seed):
        with live_lock:
            live_counter["running"] += 1

        try:
            result = underlying_runner(vector, seed)

            with live_lock:
                live_counter["completed"] += 1

            return result

        finally:
            with live_lock:
                live_counter["running"] -= 1

    baseline_completed = min(
        _completed_receipts(checkpoint_path),
        budget,
    )

    started = time.monotonic()
    stop = threading.Event()

    monitor = threading.Thread(
        target=_progress_worker,
        args=(
            checkpoint_path,
            progress_path,
            stage,
            budget,
            started,
            stop,
            live_counter,
            live_lock,
            baseline_completed,
        ),
        daemon=True,
    )

    monitor.start()

    try:
        result = run_comparison_experiment(
            repo_root=root,
            authorization_path=authorization_path,
            initial=initial,
            episode_runner=counted_episode_runner,
            output_dir=evidence_dir,
            schedule=schedule,
            resume=checkpoint_path.exists(),
        )
    finally:
        stop.set()
        monitor.join(timeout=5)

    elapsed = time.monotonic() - started
    completed = len(result["receipts"])

    _atomic_progress(
        progress_path,
        {
            "stage": stage,
            "episodes_done": completed,
            "episode_budget": budget,
            "episodes_running": 0,
            "episodes_completed_this_session": (
                live_counter["completed"]
            ),
            "persisted_receipts": _completed_receipts(
                checkpoint_path
            ),
            "elapsed_seconds": round(elapsed, 2),
            "eta_seconds": (
                0 if completed == budget else None
            ),
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        },
    )

    verification = verify_comparison_evidence(evidence_dir)

    if verification["valid"] is not True:
        raise RuntimeError(
            f"{stage}: evidence verification failed: "
            f"{verification['failures']}"
        )

    report_result = build_results_report(
        evidence_dir,
        report_dir,
        source_commits={
            "C18": current_commit(root),
        },
    )

    if report_result["verification"]["valid"] is not True:
        raise RuntimeError(
            f"{stage}: C18 report verification failed"
        )

    verified = verify_stage(output, stage)

    stage_record = {
        **verified,
        "elapsed_seconds": round(elapsed, 2),
        "commit": current_commit(root),
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }

    write_json(
        output / "stage_verified.json",
        stage_record,
    )

    print(
        f"[{stage}] COMPLETE: {completed}/{budget}; "
        "verified evidence and report.",
        flush=True,
    )

    return stage_record

def run_all_stages(
    repo_root,
    run_root,
    *,
    episode_runner=None,
    max_steps=2400,
):
    """Run stages in order; stop immediately on any failed gate or stage."""
    outcomes = []

    for index, stage in enumerate(STAGE_ORDER):
        if index:
            previous = STAGE_ORDER[index - 1]
            gate = promotion_gate(run_root, previous)
            if not gate["allowed"]:
                raise PermissionError(
                    f"Promotion to {stage} blocked: {gate['reason']}"
                )

        outcomes.append(
            run_stage(
                repo_root,
                run_root,
                stage,
                episode_runner=episode_runner,
                max_steps=max_steps,
            )
        )

    return outcomes
