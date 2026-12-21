"""Identical-condition evaluation harness for CarRacing-v3 agents.

Validation seeds (1000..1009) are used for tuning and checkpoint selection.
Held-out test seeds (2000..2019) are reserved for final report numbers. The
starter validation seeds (42 and 123) are never used here.
"""

from __future__ import annotations

import csv
import importlib.metadata
import json
import os
import platform
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from vision_racing.envs.wrappers import make_eval_env  # noqa: E402

FORBIDDEN_SEEDS = frozenset({42, 123})


def _gib(mem_bytes: float) -> float:
    return round(float(mem_bytes) / (1024.0**3), 2)


def _mib(mem_bytes: float) -> float:
    return round(float(mem_bytes) / (1024.0**2), 1)


def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as handle:
            for line in handle:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine() or "unknown"


def _ram_gib() -> float | None:
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    kib = float(line.split()[1])
                    return _gib(kib * 1024.0)
    except OSError:
        pass
    return None


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def hardware_specs() -> dict[str, Any]:
    """Collect CPU, RAM, GPU/VRAM, OS, and library version information."""
    specs: dict[str, Any] = {
        "cpu": _cpu_model(),
        "cpu_count": os.cpu_count(),
        "ram_gib": _ram_gib(),
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu": None,
        "gpu_vram_mib": None,
        "gpu_count": 0,
        "gymnasium": _package_version("gymnasium"),
        "numpy": _package_version("numpy"),
        "pygame": _package_version("pygame"),
        "box2d": _package_version("box2d-py"),
        "pyyaml": _package_version("pyyaml"),
    }
    if torch.cuda.is_available():
        try:
            props = torch.cuda.get_device_properties(0)
            specs["gpu"] = props.name
            specs["gpu_vram_mib"] = _mib(props.total_memory)
            specs["gpu_count"] = int(torch.cuda.device_count())
            specs["gpu_capability"] = f"{props.major}.{props.minor}"
        except Exception as exc:  # pragma: no cover - hardware dependent
            specs["gpu_error"] = str(exc)
    return specs


def load_eval_config(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Evaluation config must be a mapping: {path}")
    validate_eval_config(config)
    return config


def validate_eval_config(config: dict[str, Any]) -> None:
    validation = list(config.get("validation_seeds", []))
    test = list(config.get("test_seeds", []))
    if not validation or not test:
        raise ValueError("evaluation config requires validation_seeds and test_seeds")
    if FORBIDDEN_SEEDS.intersection(validation) or FORBIDDEN_SEEDS.intersection(test):
        raise ValueError("starter validation seeds 42 and 123 must not be used")
    if set(validation).intersection(test):
        raise ValueError("validation and test seed sets must be disjoint")
    regimes = config.get("regimes", {})
    if not regimes:
        raise ValueError("evaluation config requires at least one regime")
    for name, regime in regimes.items():
        if "domain_randomize" not in regime or "lap_complete_percent" not in regime:
            raise ValueError(f"regime {name!r} is missing required fields")


def _latency_stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean_ms": float("nan"), "p95_ms": float("nan")}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean_ms": float(arr.mean()),
        "p95_ms": float(np.percentile(arr, 95)),
    }


def evaluate_episode(
    agent: Any,
    env: Any,
    seed: int,
    max_steps: int | None = None,
    predict_latencies: list[float] | None = None,
    frame_latencies: list[float] | None = None,
) -> dict[str, Any]:
    """Run one unmodified evaluation episode and return metrics."""
    if seed in FORBIDDEN_SEEDS:
        raise ValueError(f"Seed {seed} is reserved for starter validation")
    obs, _ = env.reset(seed=seed)
    agent.reset(seed)
    episode_predict: list[float] = []
    total_reward = 0.0
    steps = 0
    terminated = False
    truncated = False
    lap_finished: bool | None = None
    started = time.perf_counter()
    limit = max_steps
    while True:
        if limit is not None and steps >= limit:
            break
        t0 = time.perf_counter()
        action = np.asarray(agent.predict(obs), dtype=np.float32)
        t1 = time.perf_counter()
        if action.shape != (3,) or not np.isfinite(action).all():
            raise ValueError(f"Agent returned invalid action {action!r} at seed {seed}")
        if not env.action_space.contains(action):
            raise ValueError(f"Agent action out of bounds {action!r} at seed {seed}")
        predict_ms = (t1 - t0) * 1000.0
        episode_predict.append(predict_ms)
        if predict_latencies is not None:
            predict_latencies.append(predict_ms)
        obs, reward, terminated, truncated, info = env.step(action)
        t2 = time.perf_counter()
        if frame_latencies is not None:
            frame_latencies.append((t2 - t0) * 1000.0)
        total_reward += float(reward)
        steps += 1
        if terminated or truncated:
            lap_finished = info.get("lap_finished")
            break
    elapsed = time.perf_counter() - started
    unwrapped = env.unwrapped
    track_len = len(unwrapped.track)
    visited = int(unwrapped.tile_visited_count)
    completion_fraction = float(visited) / float(track_len) if track_len else 0.0
    completion_percent = 100.0 * completion_fraction
    return {
        "seed": int(seed),
        "reward": float(total_reward),
        "steps": int(steps),
        "completion_fraction": completion_fraction,
        "completion_percent": completion_percent,
        "reached_95_percent": bool(completion_percent >= 95.0),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "lap_finished": lap_finished,
        "hit_step_limit": bool(
            limit is not None and steps >= limit and not (terminated or truncated)
        ),
        "elapsed_s": float(elapsed),
        "predict_ms_mean": float(np.mean(episode_predict)) if episode_predict else 0.0,
        "predict_ms_p95": (
            float(np.percentile(episode_predict, 95)) if episode_predict else 0.0
        ),
    }


def aggregate_episodes(
    records: list[dict[str, Any]],
    predict_latencies: list[float] | None = None,
    frame_latencies: list[float] | None = None,
) -> dict[str, Any]:
    """Aggregate per-episode records into summary statistics."""
    rewards = np.asarray([r["reward"] for r in records], dtype=np.float64)
    completions = np.asarray(
        [r["completion_percent"] for r in records], dtype=np.float64
    )
    steps = np.asarray([r["steps"] for r in records], dtype=np.float64)
    elapsed = np.asarray([r["elapsed_s"] for r in records], dtype=np.float64)
    if predict_latencies is None:
        predict_latencies = [
            r["predict_ms_mean"] for r in records if r["steps"] > 0
        ]
    if frame_latencies is None:
        frame_latencies = []
    latency = _latency_stats(predict_latencies)
    frame_latency = _latency_stats(frame_latencies)
    return {
        "n_episodes": len(records),
        "reward_mean": float(rewards.mean()) if len(rewards) else float("nan"),
        "reward_std": float(rewards.std()) if len(rewards) else float("nan"),
        "reward_median": float(np.median(rewards)) if len(rewards) else float("nan"),
        "reward_min": float(rewards.min()) if len(rewards) else float("nan"),
        "reward_max": float(rewards.max()) if len(rewards) else float("nan"),
        "completion_percent_mean": (
            float(completions.mean()) if len(completions) else float("nan")
        ),
        "completion_percent_std": (
            float(completions.std()) if len(completions) else float("nan")
        ),
        "completion_percent_median": (
            float(np.median(completions)) if len(completions) else float("nan")
        ),
        "completion_percent_min": (
            float(completions.min()) if len(completions) else float("nan")
        ),
        "completion_percent_max": (
            float(completions.max()) if len(completions) else float("nan")
        ),
        "pct_tracks_ge_95": (
            float(100.0 * np.mean([r["reached_95_percent"] for r in records]))
            if records
            else float("nan")
        ),
        "steps_mean": float(steps.mean()) if len(steps) else float("nan"),
        "episode_elapsed_s_mean": float(elapsed.mean()) if len(elapsed) else float("nan"),
        "latency_ms_per_step_mean": latency["mean_ms"],
        "latency_ms_per_step_p95": latency["p95_ms"],
        "frame_ms_mean": frame_latency["mean_ms"],
        "frame_ms_p95": frame_latency["p95_ms"],
    }


def collect_observation_sequence(
    n_frames: int = 200,
    seed: int = 1000,
    domain_randomize: bool = True,
    action_repeat: int = 2,
) -> list[np.ndarray]:
    """Collect a deterministic raw-observation stream for latency probing."""
    if seed in FORBIDDEN_SEEDS:
        raise ValueError(f"Seed {seed} is reserved for starter validation")
    rng = np.random.default_rng(0)
    env = make_eval_env(domain_randomize=domain_randomize, lap_complete_percent=0.95)
    observations: list[np.ndarray] = []
    try:
        obs, _ = env.reset(seed=seed)
        observations.append(np.asarray(obs).copy())
        action = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        while len(observations) < n_frames:
            for _ in range(action_repeat):
                if len(observations) >= n_frames:
                    break
                if len(observations) % 40 == 0 and len(observations) > 0:
                    action = np.array(
                        [
                            float(rng.uniform(-0.5, 0.5)),
                            float(rng.uniform(0.0, 1.0)),
                            0.0,
                        ],
                        dtype=np.float32,
                    )
                obs, _, terminated, truncated, _ = env.step(action)
                observations.append(np.asarray(obs).copy())
                if terminated or truncated:
                    obs, _ = env.reset(seed=seed + 1 + len(observations))
                    observations.append(np.asarray(obs).copy())
                    break
    finally:
        env.close()
    return observations[:n_frames]


def measure_predict_latency(
    agent: Any,
    observations: list[np.ndarray],
    warmup: int = 10,
    seed: int = 0,
) -> dict[str, float]:
    """Measure pure ``Agent.predict`` latency over a raw observation stream."""
    if not observations:
        raise ValueError("observations must not be empty")
    agent.reset(seed)
    n_warm = min(max(warmup, 0), len(observations))
    for i in range(n_warm):
        agent.predict(observations[i])
    agent.reset(seed)
    latencies: list[float] = []
    for obs in observations:
        t0 = time.perf_counter()
        agent.predict(obs)
        latencies.append((time.perf_counter() - t0) * 1000.0)
    stats = _latency_stats(latencies)
    arr = np.asarray(latencies, dtype=np.float64)
    stats.update(
        {
            "n_steps": int(len(observations)),
            "total_s": float(arr.sum() / 1000.0),
            "median_ms": float(np.median(arr)),
            "max_ms": float(arr.max()),
        }
    )
    return stats


def evaluate_agent(
    agent: Any,
    config: dict[str, Any],
    split: str = "test",
    regime_names: Sequence[str] | None = None,
    max_seeds: int | None = None,
    max_steps: int | None = None,
    collect_latency: bool = True,
    latency_observation_count: int = 200,
    gpu_agent_factory: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Evaluate an agent across configured regimes and seeds."""
    validate_eval_config(config)
    if split == "validation":
        seeds = list(config["validation_seeds"])
    elif split == "test":
        seeds = list(config["test_seeds"])
    elif split == "all":
        seeds = list(config["validation_seeds"]) + list(config["test_seeds"])
    else:
        raise ValueError(f"Unknown split {split!r}")
    if max_seeds is not None:
        seeds = seeds[: int(max_seeds)]
    regimes_cfg = config["regimes"]
    names = list(regime_names) if regime_names is not None else list(regimes_cfg)
    for name in names:
        if name not in regimes_cfg:
            raise ValueError(f"Unknown evaluation regime {name!r}")

    result: dict[str, Any] = {
        "split": split,
        "seeds": seeds,
        "hardware": hardware_specs(),
        "regimes": {},
        "latency": {},
    }
    for regime_name in names:
        regime = regimes_cfg[regime_name]
        env = make_eval_env(
            domain_randomize=bool(regime["domain_randomize"]),
            lap_complete_percent=float(regime["lap_complete_percent"]),
        )
        records: list[dict[str, Any]] = []
        predict_latencies: list[float] = []
        frame_latencies: list[float] = []
        started = time.perf_counter()
        try:
            for seed in seeds:
                records.append(
                    evaluate_episode(
                        agent,
                        env,
                        int(seed),
                        max_steps=max_steps,
                        predict_latencies=predict_latencies,
                        frame_latencies=frame_latencies,
                    )
                )
        finally:
            env.close()
        wall_s = time.perf_counter() - started
        summary = aggregate_episodes(records, predict_latencies, frame_latencies)
        summary.update(
            {
                "domain_randomize": bool(regime["domain_randomize"]),
                "lap_complete_percent": float(regime["lap_complete_percent"]),
                "wall_clock_s": float(wall_s),
            }
        )
        result["regimes"][regime_name] = {
            "summary": summary,
            "episodes": records,
        }

    if collect_latency:
        observations = collect_observation_sequence(
            n_frames=latency_observation_count,
            seed=int(seeds[0]) if seeds else int(config["validation_seeds"][0]),
            domain_randomize=True,
        )
        result["latency"]["cpu"] = measure_predict_latency(
            agent, observations, warmup=10, seed=0
        )
        if gpu_agent_factory is not None and torch.cuda.is_available():
            try:
                gpu_agent = gpu_agent_factory()
                result["latency"]["gpu"] = measure_predict_latency(
                    gpu_agent, observations, warmup=10, seed=0
                )
                result["latency"]["gpu"]["device"] = torch.cuda.get_device_name(0)
            except Exception as exc:  # pragma: no cover - GPU dependent
                result["latency"]["gpu"] = {"error": str(exc)}
        else:
            result["latency"]["gpu"] = None
    return result


def flatten_summary_rows(
    results: dict[str, Any], algorithm: str, weights_path: str | None = None
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    hardware = results.get("hardware", {})
    cpu_lat = results.get("latency", {}).get("cpu") or {}
    gpu_lat = results.get("latency", {}).get("gpu") or {}
    for regime_name, block in results.get("regimes", {}).items():
        summary = block["summary"]
        rows.append(
            {
                "algorithm": algorithm,
                "weights": weights_path or "",
                "split": results.get("split", ""),
                "n_episodes": summary.get("n_episodes", 0),
                "regime": regime_name,
                "domain_randomize": summary.get("domain_randomize"),
                "lap_complete_percent": summary.get("lap_complete_percent"),
                "reward_mean": summary.get("reward_mean"),
                "reward_std": summary.get("reward_std"),
                "reward_median": summary.get("reward_median"),
                "reward_min": summary.get("reward_min"),
                "reward_max": summary.get("reward_max"),
                "completion_percent_mean": summary.get("completion_percent_mean"),
                "completion_percent_std": summary.get("completion_percent_std"),
                "completion_percent_median": summary.get("completion_percent_median"),
                "pct_tracks_ge_95": summary.get("pct_tracks_ge_95"),
                "steps_mean": summary.get("steps_mean"),
                "wall_clock_s": summary.get("wall_clock_s"),
                "latency_cpu_ms_mean": cpu_lat.get("mean_ms"),
                "latency_cpu_ms_p95": cpu_lat.get("p95_ms"),
                "latency_gpu_ms_mean": gpu_lat.get("mean_ms") if gpu_lat else None,
                "latency_gpu_ms_p95": gpu_lat.get("p95_ms") if gpu_lat else None,
                "cpu": hardware.get("cpu"),
                "ram_gib": hardware.get("ram_gib"),
                "gpu": hardware.get("gpu"),
                "gpu_vram_mib": hardware.get("gpu_vram_mib"),
                "python": hardware.get("python"),
                "torch": hardware.get("torch"),
                "gymnasium": hardware.get("gymnasium"),
            }
        )
    return rows


def write_results(
    results: dict[str, Any],
    output_dir: str | Path,
    algorithm: str,
    weights_path: str | None = None,
) -> dict[str, Path]:
    """Export evaluation JSON and CSV files into ``output_dir``."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "results.json"
    episodes_csv = out / "episodes.csv"
    summary_csv = out / "summary.csv"
    payload = dict(results)
    payload["algorithm"] = algorithm
    payload["weights"] = weights_path
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
    episode_rows: list[dict[str, Any]] = []
    for regime_name, block in results.get("regimes", {}).items():
        for rec in block["episodes"]:
            row = {"algorithm": algorithm, "split": results.get("split", ""), "regime": regime_name}
            row.update(rec)
            episode_rows.append(row)
    if episode_rows:
        with open(episodes_csv, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(episode_rows[0].keys()))
            writer.writeheader()
            writer.writerows(episode_rows)
    summary_rows = flatten_summary_rows(results, algorithm, weights_path)
    if summary_rows:
        with open(summary_csv, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
    return {
        "json": json_path,
        "episodes_csv": episodes_csv,
        "summary_csv": summary_csv,
    }


__all__ = [
    "FORBIDDEN_SEEDS",
    "aggregate_episodes",
    "collect_observation_sequence",
    "evaluate_agent",
    "evaluate_episode",
    "flatten_summary_rows",
    "hardware_specs",
    "load_eval_config",
    "measure_predict_latency",
    "validate_eval_config",
    "write_results",
]
