#!/usr/bin/env python3
"""
Standalone CPU-vs-CUDA benchmark for LAWLESS S0 episode workload.

Run from the repository root:

    python scripts/colab_gpu_benchmark.py

Optional:

    python scripts/colab_gpu_benchmark.py \
        --max-steps 2400 \
        --warmup-episodes 1 \
        --cpu-threads 0

The default seed set is the S0 search and held-out seed set:
    search:  11, 23, 37
    heldout: 101, 211, 307

Each episode uses one world and one agent, matching the S0 PilotAdapter
episode shape. The controller is initialized with seed 7. One parameter
vector is generated once and loaded into fresh CPU and CUDA controllers,
so both devices evaluate the same controller parameters.

This script is benchmark-only. It does not alter LAWLESS source files,
checkpoints, experiment schedules, or promotion gates.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


S0_SEARCH_SEEDS = (11, 23, 37)
S0_HELDOUT_SEEDS = (101, 211, 307)
CONTROLLER_SEED = 7


@dataclass
class EpisodeResult:
    seed: int
    steps: int
    total_reward: float
    terminated: bool
    truncated: bool
    elapsed_seconds: float

    @property
    def steps_per_second(self) -> float:
        return self.steps / max(self.elapsed_seconds, 1e-12)


@dataclass
class DeviceResult:
    device: str
    episodes: list[EpisodeResult]
    elapsed_seconds: float

    @property
    def total_steps(self) -> int:
        return sum(item.steps for item in self.episodes)

    @property
    def steps_per_second(self) -> float:
        return self.total_steps / max(self.elapsed_seconds, 1e-12)

    @property
    def total_reward(self) -> float:
        return sum(item.total_reward for item in self.episodes)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def scalar_bool(value: Any) -> bool:
    if isinstance(value, torch.Tensor):
        return bool(value.any().item())
    return bool(value)


def scalar_reward(value: Any) -> float:
    if isinstance(value, torch.Tensor):
        return float(value.detach().to("cpu", dtype=torch.float64).sum().item())
    return float(value)


def make_initial_parameter_vector():
    """
    Build the deterministic initial controller vector used by both devices.
    """
    from lawless.controllers.memory import MemoryController
    from lawless.optimization.evaluator import flatten_parameters

    reference_controller = MemoryController(seed=CONTROLLER_SEED)
    return flatten_parameters(reference_controller).detach().to(
        device="cpu",
        dtype=torch.float64,
    ).clone()


def run_one_episode(
    *,
    device: torch.device,
    seed: int,
    max_steps: int,
    parameter_vector: torch.Tensor,
) -> EpisodeResult:
    from lawless.controllers.memory import MemoryController
    from lawless.environment import reset, step
    from lawless.optimization.evaluator import load_parameters
    from lawless.world.config import EnvironmentConfig

    config = EnvironmentConfig(seed=int(seed))

    state, observation, _ = reset(
        config,
        num_worlds=1,
        num_agents=1,
        device=device,
    )

    controller = MemoryController(seed=CONTROLLER_SEED)
    controller = controller.to(device)
    load_parameters(controller, parameter_vector)
    controller.reset_episode()

    total_reward = 0.0
    terminated_at_end = False
    truncated_at_end = False
    completed_steps = 0

    synchronize(device)
    started = time.perf_counter()

    for _ in range(max_steps):
        actions = controller.act(observation)

        (
            state,
            observation,
            reward,
            terminated,
            truncated,
            _info,
        ) = step(state, actions)

        completed_steps += 1
        total_reward += scalar_reward(reward)

        terminated_at_end = scalar_bool(terminated)
        truncated_at_end = scalar_bool(truncated)

        if terminated_at_end or truncated_at_end:
            break

    synchronize(device)
    elapsed = max(time.perf_counter() - started, 1e-12)

    return EpisodeResult(
        seed=int(seed),
        steps=completed_steps,
        total_reward=total_reward,
        terminated=terminated_at_end,
        truncated=truncated_at_end,
        elapsed_seconds=elapsed,
    )


def run_device(
    *,
    device_name: str,
    seeds: tuple[int, ...],
    max_steps: int,
    warmup_episodes: int,
    parameter_vector: torch.Tensor,
) -> DeviceResult:
    device = torch.device(device_name)

    print()
    print("=" * 72)
    print(f"DEVICE: {device}")
    print("=" * 72)

    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested, but torch.cuda.is_available() is false."
            )

        print(
            f"GPU: {torch.cuda.get_device_name(device)}",
            flush=True,
        )
        print(
            f"CUDA runtime reported by PyTorch: {torch.version.cuda}",
            flush=True,
        )

    # Warmup is deliberately excluded from the timed measurement.
    for index in range(warmup_episodes):
        warmup_seed = seeds[index % len(seeds)]
        result = run_one_episode(
            device=device,
            seed=warmup_seed,
            max_steps=max_steps,
            parameter_vector=parameter_vector,
        )
        print(
            f"Warmup {index + 1}/{warmup_episodes}: "
            f"seed={warmup_seed}, steps={result.steps}",
            flush=True,
        )

    synchronize(device)
    device_started = time.perf_counter()

    results = []
    for index, seed in enumerate(seeds, start=1):
        result = run_one_episode(
            device=device,
            seed=seed,
            max_steps=max_steps,
            parameter_vector=parameter_vector,
        )
        results.append(result)

        print(
            f"Episode {index}/{len(seeds)} "
            f"seed={result.seed} "
            f"steps={result.steps} "
            f"reward={result.total_reward:.12g} "
            f"elapsed={result.elapsed_seconds:.3f}s "
            f"episode_steps/s={result.steps_per_second:.2f} "
            f"terminated={result.terminated} "
            f"truncated={result.truncated}",
            flush=True,
        )

    synchronize(device)
    elapsed = max(time.perf_counter() - device_started, 1e-12)

    summary = DeviceResult(
        device=str(device),
        episodes=results,
        elapsed_seconds=elapsed,
    )

    print("-" * 72)
    print(
        f"{device}: episodes={len(results)}, "
        f"steps={summary.total_steps}, "
        f"elapsed={summary.elapsed_seconds:.3f}s, "
        f"aggregate_steps/s={summary.steps_per_second:.2f}, "
        f"reward_sum={summary.total_reward:.12g}",
        flush=True,
    )

    return summary


def compare_results(
    cpu: DeviceResult,
    cuda: DeviceResult,
    *,
    reward_abs_tolerance: float,
    reward_rel_tolerance: float,
) -> bool:
    print()
    print("=" * 72)
    print("CPU / CUDA COMPARISON")
    print("=" * 72)

    if len(cpu.episodes) != len(cuda.episodes):
        print("FAIL: episode counts differ.")
        return False

    all_match = True

    for cpu_episode, cuda_episode in zip(
        cpu.episodes,
        cuda.episodes,
    ):
        steps_match = cpu_episode.steps == cuda_episode.steps
        reward_match = math.isclose(
            cpu_episode.total_reward,
            cuda_episode.total_reward,
            abs_tol=reward_abs_tolerance,
            rel_tol=reward_rel_tolerance,
        )
        terminal_match = (
            cpu_episode.terminated == cuda_episode.terminated
            and cpu_episode.truncated == cuda_episode.truncated
        )

        episode_match = steps_match and reward_match and terminal_match
        all_match = all_match and episode_match

        print(
            f"seed={cpu_episode.seed}: "
            f"steps={'MATCH' if steps_match else 'MISMATCH'} "
            f"reward={'MATCH' if reward_match else 'MISMATCH'} "
            f"terminal={'MATCH' if terminal_match else 'MISMATCH'} "
            f"cpu_reward={cpu_episode.total_reward:.12g} "
            f"cuda_reward={cuda_episode.total_reward:.12g}",
            flush=True,
        )

    print("-" * 72)
    print(f"CPU aggregate:  {cpu.steps_per_second:.2f} steps/s")
    print(f"CUDA aggregate: {cuda.steps_per_second:.2f} steps/s")

    if cpu.steps_per_second > 0:
        ratio = cuda.steps_per_second / cpu.steps_per_second
        print(f"CUDA / CPU throughput ratio: {ratio:.3f}x")

    print(
        "Correctness comparison: "
        + ("PASS" if all_match else "FAIL"),
        flush=True,
    )

    if not all_match:
        print(
            "Do not use this run as a clean device-performance comparison "
            "until the CPU/CUDA behavioral difference is understood.",
            flush=True,
        )

    return all_match


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark LAWLESS S0 episode throughput on CPU and CUDA."
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=2400,
        help="Maximum environment steps per episode (default: 2400).",
    )
    parser.add_argument(
        "--warmup-episodes",
        type=int,
        default=1,
        help="Unmeasured warmup episodes per device (default: 1).",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=0,
        help=(
            "CPU intra-op thread count. 0 preserves the PyTorch default "
            "(default: 0)."
        ),
    )
    parser.add_argument(
        "--reward-abs-tolerance",
        type=float,
        default=1e-8,
        help="Absolute reward comparison tolerance.",
    )
    parser.add_argument(
        "--reward-rel-tolerance",
        type=float,
        default=1e-7,
        help="Relative reward comparison tolerance.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.max_steps <= 0:
        raise ValueError("--max-steps must be positive.")

    if args.warmup_episodes < 0:
        raise ValueError("--warmup-episodes cannot be negative.")

    if args.cpu_threads < 0:
        raise ValueError("--cpu-threads cannot be negative.")

    if args.cpu_threads:
        torch.set_num_threads(args.cpu_threads)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable in this PyTorch runtime. "
            "Run this benchmark in the Colab T4 runtime."
        )

    seeds = S0_SEARCH_SEEDS + S0_HELDOUT_SEEDS

    print("LAWLESS S0 CPU-vs-CUDA benchmark")
    print(f"Repository: {REPO_ROOT}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"CUDA version: {torch.version.cuda}")
    print(f"CPU threads: {torch.get_num_threads()}")
    print(f"Seeds: {seeds}")
    print(f"Controller seed: {CONTROLLER_SEED}")
    print("Episode shape: num_worlds=1, num_agents=1")
    print(f"Maximum steps per episode: {args.max_steps}")
    print(f"Warmup episodes per device: {args.warmup_episodes}")
    print(
        "Note: environment/controller scalar reads can synchronize CUDA "
        "during each step. This benchmark measures the actual end-to-end "
        "episode path, not isolated GPU kernel throughput.",
        flush=True,
    )

    parameter_vector = make_initial_parameter_vector()

    print(
        f"Shared controller parameter vector: "
        f"shape={tuple(parameter_vector.shape)}, "
        f"dtype={parameter_vector.dtype}",
        flush=True,
    )

    cpu_result = run_device(
        device_name="cpu",
        seeds=seeds,
        max_steps=args.max_steps,
        warmup_episodes=args.warmup_episodes,
        parameter_vector=parameter_vector,
    )

    cuda_result = run_device(
        device_name="cuda",
        seeds=seeds,
        max_steps=args.max_steps,
        warmup_episodes=args.warmup_episodes,
        parameter_vector=parameter_vector,
    )

    matched = compare_results(
        cpu_result,
        cuda_result,
        reward_abs_tolerance=args.reward_abs_tolerance,
        reward_rel_tolerance=args.reward_rel_tolerance,
    )

    return 0 if matched else 2


if __name__ == "__main__":
    raise SystemExit(main())