#!/usr/bin/env python3
"""Empirically inspect CarRacing-v3 HUD pixels and verify the 7D extractor.

Runs at least 20 seeds for both ``domain_randomize=False`` and ``True`` with
varied driving maneuvers, reports the exact bar columns and behavior, and
compares ``extract_hud(obs)`` with the true CarRacing car state.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from vision_racing.envs.wrappers import make_eval_env  # noqa: E402
from vision_racing.features.extractor import extract_hud  # noqa: E402

HUD_NAMES = ["speed", "abs_1", "abs_2", "abs_3", "abs_4", "steering", "gyro"]


def _true_state(env: Any) -> np.ndarray:
    car = env.unwrapped.car
    speed = float(np.hypot(*car.hull.linearVelocity))
    omegas = [float(wheel.omega) for wheel in car.wheels]
    steering = float(car.wheels[0].joint.angle)
    gyro = float(car.hull.angularVelocity)
    return np.array([speed, *omegas, steering, gyro], dtype=np.float64)


def _maneuver_action(t: int, rng: np.random.Generator) -> np.ndarray:
    if t < 30:
        return np.array([0.0, 1.0, 0.0], dtype=np.float32)
    phase = (t // 22) % 5
    if phase == 0:
        return np.array([1.0, 0.7, 0.0], dtype=np.float32)
    if phase == 1:
        return np.array([-1.0, 0.7, 0.0], dtype=np.float32)
    if phase == 2:
        return np.array([1.0, 0.0, 1.0], dtype=np.float32)
    if phase == 3:
        return np.array([-1.0, 0.0, 1.0], dtype=np.float32)
    action = rng.uniform([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]).astype(np.float32)
    action[1] = abs(float(action[1])) if rng.random() < 0.6 else 0.0
    action[2] = abs(float(action[2])) if rng.random() < 0.3 else 0.0
    return action


def inspect_mode(domain_randomize: bool, seeds: list[int], steps: int) -> dict[str, Any]:
    rng = np.random.default_rng(777)
    env = make_eval_env(domain_randomize=domain_randomize, lap_complete_percent=0.95)
    truth: list[np.ndarray] = []
    estimate: list[np.ndarray] = []
    col_presence: dict[str, set[int]] = {
        "speed_white": set(),
        "abs_blue": set(),
        "abs_purple": set(),
        "steering_green": set(),
        "gyro_red": set(),
    }
    bg_max = 0
    row84_max = 0
    hud_colors: dict[str, list[int]] = {}
    try:
        for seed in seeds:
            obs, _ = env.reset(seed=int(seed))
            for t in range(steps):
                action = _maneuver_action(t, rng)
                obs, _, terminated, truncated, _ = env.step(action)
                if terminated or truncated:
                    break
                truth.append(_true_state(env))
                estimate.append(extract_hud(obs))
                hud = obs[84:96].astype(np.int16)
                red, green, blue = hud[..., 0], hud[..., 1], hud[..., 2]
                masks = {
                    "speed_white": (red > 25) & (np.abs(red - green) < 8)
                    & (np.abs(green - blue) < 8)
                    & (np.arange(96)[None, :] >= 11)
                    & (np.arange(96)[None, :] <= 15),
                    "abs_blue": (blue > 25) & (red < 15) & (green < 15),
                    "abs_purple": (blue > 25) & (red >= 30) & (red < 80) & (green < 15),
                    "steering_green": (green > 25) & (red < 15) & (blue < 15),
                    "gyro_red": (red > 25) & (green < 15) & (blue < 15),
                }
                for name, mask in masks.items():
                    if mask.any():
                        col_presence[name].update(np.where(mask.any(axis=0))[0].tolist())
                bg_max = max(bg_max, int(hud[:, 0:11].max()), int(hud[:, 27:30].max()))
                row84_max = max(row84_max, int(hud[0].max()))
                for name, mask in masks.items():
                    if name in hud_colors or not mask.any():
                        continue
                    ys, xs = np.where(mask)
                    idx = len(ys) // 2
                    hud_colors[name] = hud[ys[idx], xs[idx]].tolist()
    finally:
        env.close()
    truth_arr = np.asarray(truth, dtype=np.float64)
    est_arr = np.asarray(estimate, dtype=np.float64)
    metrics: dict[str, Any] = {}
    for j, name in enumerate(HUD_NAMES):
        if len(truth_arr) == 0:
            continue
        gt = truth_arr[:, j]
        pred = est_arr[:, j]
        err = np.abs(pred - gt)
        corr = (
            float(np.corrcoef(gt, pred)[0, 1])
            if np.std(gt) > 1e-12 and np.std(pred) > 1e-12
            else 1.0
        )
        metrics[name] = {
            "true_min": float(gt.min()),
            "true_max": float(gt.max()),
            "corr": corr,
            "rmse": float(np.sqrt(np.mean((pred - gt) ** 2))),
            "mae": float(err.mean()),
            "p95_abs_error": float(np.percentile(err, 95)),
            "max_abs_error": float(err.max()),
        }
    return {
        "domain_randomize": domain_randomize,
        "n_seeds": len(seeds),
        "n_steps": int(len(truth_arr)),
        "bar_columns": {name: sorted(cols) for name, cols in col_presence.items()},
        "hud_background_max_rgb": int(bg_max),
        "hud_row84_max_rgb": int(row84_max),
        "sample_bar_rgb": hud_colors,
        "extractor_metrics": metrics,
    }


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--steps", type=int, default=220)
    parser.add_argument("--seed-start", type=int, default=1000)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    report = {
        "seeds": seeds,
        "steps_per_seed_cap": args.steps,
        "domains": [
            inspect_mode(False, seeds, args.steps),
            inspect_mode(True, seeds, args.steps),
        ],
    }
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    main()
