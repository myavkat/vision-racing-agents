"""Unit tests for the evaluation benchmark, metrics, and exports."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from vision_racing.eval.benchmark import (
    aggregate_episodes,
    collect_observation_sequence,
    evaluate_agent,
    evaluate_episode,
    hardware_specs,
    load_eval_config,
    measure_predict_latency,
    validate_eval_config,
    write_results,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class ConstantAgent:
    def __init__(self, action: np.ndarray | None = None) -> None:
        self.action = (
            action
            if action is not None
            else np.array([0.0, 0.3, 0.0], dtype=np.float32)
        )
        self.reset_seeds: list[int] = []

    def reset(self, seed: int) -> None:
        self.reset_seeds.append(int(seed))

    def predict(self, observation: np.ndarray) -> np.ndarray:
        assert observation.shape == (96, 96, 3)
        assert observation.dtype == np.uint8
        return self.action


def test_eval_config_seed_hygiene_and_regimes() -> None:
    config = load_eval_config(REPO_ROOT / "configs" / "eval.yaml")
    assert config["validation_seeds"] == list(range(1000, 1010))
    assert config["test_seeds"] == list(range(2000, 2020))
    assert 42 not in config["validation_seeds"] + config["test_seeds"]
    assert 123 not in config["validation_seeds"] + config["test_seeds"]
    assert set(config["regimes"]) == {"standard", "randomized", "strict_full_lap"}
    assert config["regimes"]["standard"]["domain_randomize"] is False
    assert config["regimes"]["randomized"]["domain_randomize"] is True
    assert config["regimes"]["strict_full_lap"]["lap_complete_percent"] == 1.0
    bad = dict(config)
    bad["validation_seeds"] = list(config["validation_seeds"]) + [42]
    with pytest.raises(ValueError):
        validate_eval_config(bad)


def test_evaluate_episode_metrics_and_completion() -> None:
    from vision_racing.envs.wrappers import make_eval_env

    env = make_eval_env(domain_randomize=False)
    agent = ConstantAgent()
    try:
        record = evaluate_episode(agent, env, seed=1000, max_steps=5)
        assert record["seed"] == 1000
        assert record["steps"] == 5
        assert agent.reset_seeds == [1000]
        assert record["hit_step_limit"] is True
        assert np.isfinite(record["reward"])
        track_len = len(env.unwrapped.track)
        expected_pct = 100.0 * env.unwrapped.tile_visited_count / track_len
        assert np.isclose(record["completion_percent"], expected_pct, atol=1e-6)
        assert 0.0 <= record["completion_percent"] <= 100.0
        assert record["predict_ms_mean"] >= 0.0
        assert record["predict_ms_p95"] >= 0.0
        with pytest.raises(ValueError):
            evaluate_episode(agent, env, seed=42, max_steps=1)
    finally:
        env.close()


def test_evaluate_episode_rejects_invalid_action() -> None:
    from vision_racing.envs.wrappers import make_eval_env

    env = make_eval_env(domain_randomize=False)
    bad = ConstantAgent(np.array([2.0, 0.0, 0.0], dtype=np.float32))
    try:
        with pytest.raises(ValueError):
            evaluate_episode(bad, env, seed=1000, max_steps=2)
    finally:
        env.close()


def test_aggregate_episodes_statistics() -> None:
    records = [
        {
            "reward": 10.0,
            "completion_percent": 50.0,
            "reached_95_percent": False,
            "steps": 100,
            "elapsed_s": 1.0,
            "predict_ms_mean": 1.0,
        },
        {
            "reward": 20.0,
            "completion_percent": 100.0,
            "reached_95_percent": True,
            "steps": 200,
            "elapsed_s": 2.0,
            "predict_ms_mean": 1.5,
        },
    ]
    summary = aggregate_episodes(records)
    assert summary["reward_mean"] == 15.0
    assert summary["reward_median"] == 15.0
    assert summary["reward_std"] == pytest.approx(5.0)
    assert summary["reward_min"] == 10.0 and summary["reward_max"] == 20.0
    assert summary["completion_percent_mean"] == 75.0
    assert summary["pct_tracks_ge_95"] == 50.0
    assert summary["latency_ms_per_step_mean"] == pytest.approx(1.25)


def test_observe_latency_and_hardware_specs() -> None:
    specs = hardware_specs()
    for key in ("cpu", "ram_gib", "os", "python", "torch", "gymnasium", "cuda_available"):
        assert key in specs
    observations = collect_observation_sequence(6, seed=1000, domain_randomize=True)
    assert len(observations) == 6
    assert all(o.shape == (96, 96, 3) and o.dtype == np.uint8 for o in observations)
    again = collect_observation_sequence(6, seed=1000, domain_randomize=True)
    assert all(np.array_equal(a, b) for a, b in zip(observations, again, strict=True))
    latency = measure_predict_latency(ConstantAgent(), observations, warmup=1)
    assert latency["n_steps"] == 6
    assert latency["mean_ms"] >= 0.0 and latency["p95_ms"] >= latency["mean_ms"] * 0.5
    with pytest.raises(ValueError):
        collect_observation_sequence(2, seed=42)


def test_evaluate_agent_and_write_results(tmp_path: Path) -> None:
    config = load_eval_config(REPO_ROOT / "configs" / "eval.yaml")
    agent = ConstantAgent()
    results = evaluate_agent(
        agent,
        config,
        split="validation",
        regime_names=["standard"],
        max_seeds=1,
        max_steps=3,
        collect_latency=True,
        latency_observation_count=8,
    )
    assert results["seeds"] == [1000]
    assert results["split"] == "validation"
    block = results["regimes"]["standard"]
    assert block["summary"]["n_episodes"] == 1
    assert block["summary"]["steps_mean"] == 3.0
    assert results["latency"]["cpu"]["n_steps"] == 8
    paths = write_results(results, tmp_path, "dummy", "weights.pt")
    assert paths["json"].is_file()
    assert paths["episodes_csv"].is_file()
    assert paths["summary_csv"].is_file()
    payload = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert payload["algorithm"] == "dummy"
    assert payload["hardware"]["python"]
    with open(paths["summary_csv"], encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["algorithm"] == "dummy"
    assert rows[0]["regime"] == "standard"
    assert float(rows[0]["reward_mean"]) == pytest.approx(
        block["summary"]["reward_mean"]
    )
    with open(paths["episodes_csv"], encoding="utf-8", newline="") as handle:
        episode_rows = list(csv.DictReader(handle))
    assert len(episode_rows) == 1 and episode_rows[0]["seed"] == "1000"
