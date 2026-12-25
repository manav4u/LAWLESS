from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import torch

from lawless.optimization.compare import METHODS, build_optimizer
from lawless.optimization.pilot_authorization import inspect_authorization
from lawless.optimization.pilot_recovery import (
    atomic_write_checkpoint,
    read_checkpoint,
    verify_resume_identity,
)


SCHEMA_VERSION = 1

DEFAULT_SCHEDULE = {
    "methods": list(METHODS),
    "search_seeds": [11, 23, 37],
    "heldout_seeds": [101, 211, 307],
    "generations": 10,
    "population": 6,
    "sigma": 0.1,
    "seed": 7,
}


def _canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False,
    ).encode("utf-8")


def _hash_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _hash_value(value):
    return _hash_bytes(_canonical(value))


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(
        value, indent=2, sort_keys=True, allow_nan=False,
    ).encode("utf-8") + b"\n"

    fd, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def normalize_schedule(schedule=None):
    result = dict(DEFAULT_SCHEDULE)
    if schedule is not None:
        if not isinstance(schedule, dict):
            raise ValueError("Schedule must be a dictionary")
        result.update(schedule)

    result["methods"] = list(result["methods"])
    result["search_seeds"] = [
        int(seed) for seed in result["search_seeds"]
    ]
    result["heldout_seeds"] = [
        int(seed) for seed in result["heldout_seeds"]
    ]

    if (
        not result["methods"]
        or len(set(result["methods"])) != len(result["methods"])
        or any(method not in METHODS for method in result["methods"])
    ):
        raise ValueError("Invalid optimizer methods")

    if (
        not result["search_seeds"]
        or not result["heldout_seeds"]
        or len(set(result["search_seeds"])) != len(result["search_seeds"])
        or len(set(result["heldout_seeds"])) != len(result["heldout_seeds"])
    ):
        raise ValueError("Seed schedules must be nonempty and unique")
    overlap = sorted(set(result["search_seeds"]) & set(result["heldout_seeds"]))
    if overlap:
        raise ValueError("Overlapping search and heldout seeds: " + str(overlap))

    for field in ("generations", "population", "seed"):
        value = result[field]
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{field} must be an integer")

    if result["generations"] < 1 or result["population"] < 2:
        raise ValueError("Invalid generation or population count")

    if (
        "OpenAI-ES" in result["methods"]
        and result["population"] % 2
    ):
        raise ValueError("OpenAI-ES requires an even population")

    if (
        not isinstance(result["sigma"], (int, float))
        or isinstance(result["sigma"], bool)
        or not math.isfinite(float(result["sigma"]))
        or result["sigma"] <= 0
    ):
        raise ValueError("sigma must be finite and positive")

    result["sigma"] = float(result["sigma"])
    return result


def schedule_manifest(schedule):
    schedule = normalize_schedule(schedule)
    candidate_budget = (
        schedule["generations"] * schedule["population"]
    )
    episode_budget = len(schedule["methods"]) * (
        candidate_budget * len(schedule["search_seeds"])
        + len(schedule["heldout_seeds"])
    )
    return {
        "schedule": schedule,
        "candidate_budget": candidate_budget,
        "total_candidate_evaluations": (
            candidate_budget * len(schedule["methods"])
        ),
        "episode_budget": episode_budget,
    }


def _encode(value):
    if isinstance(value, torch.Generator):
        return {
            "__type__": "generator",
            "state": _encode(value.get_state()),
        }

    if isinstance(value, torch.Tensor):
        return {
            "__type__": "tensor",
            "dtype": str(value.dtype).replace("torch.", ""),
            "shape": list(value.shape),
            "data": value.detach().cpu().tolist(),
        }

    if isinstance(value, dict):
        return {
            str(key): _encode(item)
            for key, item in value.items()
        }

    if isinstance(value, tuple):
        return {
            "__type__": "tuple",
            "items": [_encode(item) for item in value],
        }

    if isinstance(value, list):
        return [_encode(item) for item in value]

    if isinstance(value, float) and not math.isfinite(value):
        return {
            "__type__": "float",
            "value": repr(value),
        }

    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    raise TypeError(
        f"Unsupported optimizer checkpoint value: {type(value).__name__}"
    )


def _decode(value):
    if isinstance(value, list):
        return [_decode(item) for item in value]

    if isinstance(value, dict):
        kind = value.get("__type__")

        if kind == "tensor":
            dtype = getattr(torch, value["dtype"])
            tensor = torch.tensor(value["data"], dtype=dtype)
            return tensor.reshape(value["shape"])

        if kind == "generator":
            generator = torch.Generator(device="cpu")
            generator.set_state(_decode(value["state"]))
            return generator

        if kind == "tuple":
            return tuple(_decode(item) for item in value["items"])

        if kind == "float":
            return float(value["value"])

        return {
            key: _decode(item)
            for key, item in value.items()
        }

    return value


def _optimizer_snapshot(optimizer):
    return _encode(optimizer.__dict__)


def _restore_optimizer(name, initial, schedule, snapshot):
    optimizer = build_optimizer(
        name,
        initial.clone(),
        schedule["population"],
        schedule["sigma"],
        schedule["seed"],
    )
    restored = _decode(snapshot)
    if not isinstance(restored, dict):
        raise ValueError("Invalid optimizer checkpoint")
    optimizer.__dict__.clear()
    optimizer.__dict__.update(restored)
    return optimizer


def _vector_hash(vector):
    return _hash_bytes(
        vector.detach().cpu().contiguous().numpy().tobytes()
    )


def _normalize_torch_version(version: str) -> str:
    """Ignore local build tags while retaining the upstream PyTorch version."""
    return str(version).split("+", 1)[0]


def _torch_version_identity():
    return _normalize_torch_version(torch.__version__)

def _identity(initial, schedule):
    return {
        "schema_version": SCHEMA_VERSION,
        "schedule_sha256": _hash_value(schedule_manifest(schedule)),
        "initial_vector_sha256": _vector_hash(initial),
        "torch_version": _torch_version_identity(),
    }


def _new_state(initial, schedule):
    methods = {}
    for name in schedule["methods"]:
        optimizer = build_optimizer(
            name,
            initial.clone(),
            schedule["population"],
            schedule["sigma"],
            schedule["seed"],
        )
        methods[name] = {
            "status": "pending",
            "generation": 0,
            "candidate_index": 0,
            "candidate_vectors": None,
            "fitnesses": [],
            "optimizer": _optimizer_snapshot(optimizer),
            "best_vector": None,
            "best_fitness": None,
            "heldout_score": None,
            "heldout_results": [],
            "error": None,
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "identity": _identity(initial, schedule),
        "schedule": schedule,
        "methods": methods,
        "receipts": [],
    }


def _save_checkpoint(path, state):
    atomic_write_checkpoint(path, state)


def _receipts_for(state, method, phase, generation, candidate_index):
    return [
        item for item in state["receipts"]
        if (
            item["method"] == method
            and item["phase"] == phase
            and item["generation"] == generation
            and item["candidate_index"] == candidate_index
        )
    ]


def _normalize_episode(result, expected_seed):
    if not isinstance(result, dict):
        raise ValueError("Episode runner must return a dictionary")

    seed = result.get("seed", expected_seed)
    success = result.get("success")
    steps = result.get("steps")

    if (
        isinstance(seed, bool)
        or not isinstance(seed, int)
        or seed != expected_seed
    ):
        raise ValueError("Episode returned an unexpected seed")

    if not isinstance(success, bool):
        raise ValueError("Episode success must be boolean")

    if (
        isinstance(steps, bool)
        or not isinstance(steps, int)
        or steps < 0
    ):
        raise ValueError("Episode steps must be a nonnegative integer")

    return {
        "seed": seed,
        "success": success,
        "steps": steps,
    }


def _evaluate_candidate(
    *,
    method,
    phase,
    generation,
    candidate_index,
    vector,
    seeds,
    episode_runner,
    state,
    checkpoint_path,
):
    existing = {
        item["seed"]: item
        for item in _receipts_for(
            state, method, phase, generation, candidate_index
        )
    }

    if len(existing) != len(
        _receipts_for(state, method, phase, generation, candidate_index)
    ):
        raise ValueError("Duplicate episode receipts")

    if not set(existing).issubset(seeds):
        raise ValueError("Unexpected checkpoint episode seed")

    for seed in seeds:
        if seed in existing:
            continue

        raw = episode_runner(vector.detach().cpu().clone(), seed)
        result = _normalize_episode(raw, seed)

        receipt = {
            "method": method,
            "phase": phase,
            "generation": generation,
            "candidate_index": candidate_index,
            **result,
        }
        state["receipts"].append(receipt)
        existing[seed] = result
        _save_checkpoint(checkpoint_path, state)

    if set(existing) != set(seeds):
        raise RuntimeError("Incomplete candidate episode coverage")

    return sum(
        float(existing[seed]["success"]) for seed in seeds
    ) / len(seeds)


def _run_method(
    name,
    method_state,
    initial,
    schedule,
    episode_runner,
    state,
    checkpoint_path,
):
    optimizer = _restore_optimizer(
        name, initial, schedule, method_state["optimizer"]
    )

    method_state["status"] = "running"
    _save_checkpoint(checkpoint_path, state)

    while method_state["generation"] < schedule["generations"]:
        generation = method_state["generation"]

        if method_state["candidate_vectors"] is None:
            candidates = optimizer.ask()
            if len(candidates) != schedule["population"]:
                raise ValueError("Optimizer returned wrong population size")

            method_state["candidate_vectors"] = [
                _encode(candidate.detach().cpu())
                for candidate in candidates
            ]
            method_state["fitnesses"] = []
            method_state["candidate_index"] = 0
            method_state["optimizer"] = _optimizer_snapshot(optimizer)
            _save_checkpoint(checkpoint_path, state)

        candidates = [
            _decode(item)
            for item in method_state["candidate_vectors"]
        ]

        while method_state["candidate_index"] < len(candidates):
            index = method_state["candidate_index"]
            score = _evaluate_candidate(
                method=name,
                phase="search",
                generation=generation,
                candidate_index=index,
                vector=candidates[index],
                seeds=schedule["search_seeds"],
                episode_runner=episode_runner,
                state=state,
                checkpoint_path=checkpoint_path,
            )

            method_state["fitnesses"].append(float(score))
            method_state["candidate_index"] += 1
            _save_checkpoint(checkpoint_path, state)

        optimizer.tell(candidates, method_state["fitnesses"])

        method_state["generation"] += 1
        method_state["candidate_index"] = 0
        method_state["candidate_vectors"] = None
        method_state["fitnesses"] = []
        method_state["optimizer"] = _optimizer_snapshot(optimizer)
        _save_checkpoint(checkpoint_path, state)

    best_vector = optimizer.best_vector
    if best_vector is None:
        raise RuntimeError("Optimizer produced no best vector")

    method_state["best_vector"] = _encode(best_vector)
    method_state["best_fitness"] = float(optimizer.best_fitness)
    _save_checkpoint(checkpoint_path, state)

    heldout_score = _evaluate_candidate(
        method=name,
        phase="heldout",
        generation=schedule["generations"],
        candidate_index=0,
        vector=best_vector,
        seeds=schedule["heldout_seeds"],
        episode_runner=episode_runner,
        state=state,
        checkpoint_path=checkpoint_path,
    )

    method_state["heldout_score"] = float(heldout_score)
    method_state["heldout_results"] = [
        item for item in state["receipts"]
        if item["method"] == name and item["phase"] == "heldout"
    ]
    method_state["status"] = "completed"
    method_state["optimizer"] = _optimizer_snapshot(optimizer)
    _save_checkpoint(checkpoint_path, state)


def _write_evidence(output_dir, state, schedule):
    output_dir = Path(output_dir)

    summaries = []
    for name in schedule["methods"]:
        item = state["methods"][name]
        summaries.append({
            "method": name,
            "status": item["status"],
            "generations_completed": item["generation"],
            "best_fitness": item["best_fitness"],
            "best_vector": (
                _decode(item["best_vector"]).tolist()
                if item["best_vector"] is not None else None
            ),
            "heldout_score": item["heldout_score"],
            "error": item["error"],
        })

    results = {
        "schema_version": SCHEMA_VERSION,
        "schedule": schedule,
        "schedule_manifest": schedule_manifest(schedule),
        "summaries": summaries,
        "receipts": state["receipts"],
    }

    metrics = [
        {
            "method": item["method"],
            "phase": item["phase"],
            "generation": item["generation"],
            "candidate_index": item["candidate_index"],
            "seed": item["seed"],
            "success": item["success"],
            "steps": item["steps"],
        }
        for item in state["receipts"]
    ]

    _atomic_json(output_dir / "results.json", results)
    _atomic_json(output_dir / "summary.json", summaries)
    _atomic_json(output_dir / "metrics.json", metrics)

    evidence_files = []
    for filename in ("results.json", "summary.json", "metrics.json"):
        path = output_dir / filename
        evidence_files.append({
            "path": filename,
            "sha256": _hash_bytes(path.read_bytes()),
        })

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "schedule_sha256": _hash_value(schedule_manifest(schedule)),
        "files": evidence_files,
    }
    _atomic_json(output_dir / "evidence_manifest.json", manifest)
    return results


def verify_comparison_evidence(output_dir):
    root = Path(output_dir).resolve()
    manifest_path = root / "evidence_manifest.json"

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            not isinstance(manifest, dict)
            or manifest.get("schema_version") != SCHEMA_VERSION
            or not isinstance(manifest.get("files"), list)
        ):
            raise ValueError("Invalid evidence manifest")

        seen = set()
        for item in manifest["files"]:
            if not isinstance(item, dict):
                raise ValueError("Invalid evidence entry")

            relative = item.get("path")
            digest = item.get("sha256")

            if (
                not isinstance(relative, str)
                or not relative
                or relative in seen
                or Path(relative).is_absolute()
                or "\\" in relative
                or ".." in Path(relative).parts
            ):
                raise ValueError("Unsafe or duplicate evidence path")

            seen.add(relative)
            path = (root / relative).resolve()

            if (
                not path.is_relative_to(root)
                or (root / relative).is_symlink()
                or not path.is_file()
            ):
                raise ValueError("Evidence file missing or unsafe")

            if (
                not isinstance(digest, str)
                or len(digest) != 64
                or _hash_bytes(path.read_bytes()) != digest
            ):
                raise ValueError("Evidence hash mismatch")

        required = {"results.json", "summary.json", "metrics.json"}
        if seen != required:
            raise ValueError("Evidence inventory mismatch")

        results = json.loads(
            (root / "results.json").read_text(encoding="utf-8")
        )
        schedule_digest = manifest.get("schedule_sha256")
        if (
            not isinstance(schedule_digest, str)
            or len(schedule_digest) != 64
            or any(
                c not in "0123456789abcdefABCDEF"
                for c in schedule_digest
            )
            or not isinstance(results, dict)
            or results.get("schedule_manifest") is None
            or schedule_digest
            != _hash_value(results.get("schedule_manifest"))
        ):
            raise ValueError("Evidence schedule identity mismatch")

        return {
            "valid": True,
            "files_verified": len(seen),
            "failures": [],
        }

    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
        return {
            "valid": False,
            "files_verified": 0,
            "failures": [str(exc)],
        }


def run_comparison_experiment(
    *,
    repo_root,
    authorization_path,
    initial,
    episode_runner,
    output_dir,
    schedule=None,
    resume=False,
):
    """
    Execute a gated, deterministic, checkpointed optimizer comparison.

    episode_runner(vector, seed) must return:
        {"seed": int, "success": bool, "steps": int}

    Ordinary method exceptions are isolated. BaseException subclasses,
    including KeyboardInterrupt, propagate after the last durable checkpoint.
    """
    schedule = normalize_schedule(schedule)
    initial = initial.detach().cpu().clone()

    if initial.ndim != 1 or initial.numel() < 1:
        raise ValueError("Initial vector must be a nonempty 1-D tensor")

    if not torch.isfinite(initial).all():
        raise ValueError("Initial vector must be finite")

    if not callable(episode_runner):
        raise TypeError("episode_runner must be callable")

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "checkpoint.json"

    manifest = schedule_manifest(schedule)

    authorization = inspect_authorization(
        repo_root=repo_root,
        authorization_path=authorization_path,
        schedule={
            "methods": schedule["methods"],
            "generations": schedule["generations"],
            "population": schedule["population"],
            "sigma": schedule["sigma"],
            "seed": schedule["seed"],
            "search_seeds": schedule["search_seeds"],
            "heldout_seeds": schedule["heldout_seeds"],
        },
        candidate_budget=manifest["candidate_budget"],
    )

    if authorization.get("authorized") is not True:
        raise PermissionError(
            "Comparison experiment authorization denied: "
            + json.dumps(authorization.get("failures", []), sort_keys=True)
        )

    expected_identity = _identity(initial, schedule)

    if resume:
        if not checkpoint_path.is_file():
            raise FileNotFoundError("Resume requested without checkpoint")

        state = read_checkpoint(checkpoint_path)

        stored_identity = state.get("identity")
        if isinstance(stored_identity, dict):
            stored_identity = dict(stored_identity)
            stored_torch_version = stored_identity.get("torch_version")

            if isinstance(stored_torch_version, str):
                stored_identity["torch_version"] = _normalize_torch_version(
                    stored_torch_version
                )

        if stored_identity != expected_identity:
            raise ValueError("Checkpoint identity mismatch")

        if state.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Unsupported comparison checkpoint")

        if state.get("schedule") != schedule:
            raise ValueError("Checkpoint schedule mismatch")
    else:
        if checkpoint_path.exists():
            raise FileExistsError(
                "Output already contains a checkpoint; use resume=True"
            )
        state = _new_state(initial, schedule)
        _save_checkpoint(checkpoint_path, state)

    for name in schedule["methods"]:
        method_state = state["methods"][name]

        if method_state["status"] in ("completed", "failed"):
            continue

        try:
            _run_method(
                name,
                method_state,
                initial,
                schedule,
                episode_runner,
                state,
                checkpoint_path,
            )
        except Exception as exc:
            method_state["status"] = "failed"
            method_state["error"] = (
                f"{type(exc).__name__}: {exc}"
            )
            _save_checkpoint(checkpoint_path, state)

    return _write_evidence(output_dir, state, schedule)
