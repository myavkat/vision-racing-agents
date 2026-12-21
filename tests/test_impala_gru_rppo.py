"""Tests for IMPALA CNN + GRU + Recurrent PPO model, adapter, and trainer."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from vision_racing.algos.impala_gru_rppo.agent_adapter import RppoAgent
from vision_racing.algos.impala_gru_rppo.model import (
    ActionDistribution,
    ImpalaGruRppo,
    InferencePolicy,
    export_inference_state_dict,
    load_inference_model,
    normalize_inference_config,
    save_inference_model,
)
from vision_racing.algos.impala_gru_rppo.trainer import (
    TrainerConfig,
    load_config,
    main,
)
from vision_racing.eval.benchmark import (
    collect_observation_sequence,
    measure_predict_latency,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "impala_gru_rppo.yaml"
ACTION_BOUNDS = {
    "2d_split": ([-1.0, -1.0], [1.0, 1.0]),
    "3d_raw": ([-1.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
}


@pytest.fixture(scope="module")
def default_model() -> ImpalaGruRppo:
    torch.manual_seed(0)
    model = ImpalaGruRppo()
    model.eval()
    return model


@pytest.fixture(scope="module")
def exported_checkpoint(
    default_model: ImpalaGruRppo, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    path = tmp_path_factory.mktemp("checkpoint") / "model_inference.pt"
    save_inference_model(default_model, path)
    return path


def _random_frames(count: int, seed: int = 5) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [
        rng.integers(0, 256, size=(96, 96, 3), dtype=np.uint8) for _ in range(count)
    ]


def _assert_finite_json(value: Any, path: str = "$") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            _assert_finite_json(item, f"{path}.{key}")
    elif isinstance(value, list):
        for idx, item in enumerate(value):
            _assert_finite_json(item, f"{path}[{idx}]")
    elif isinstance(value, float):
        assert math.isfinite(value), f"Non-finite float at {path}: {value}"
    elif value is None or isinstance(value, (int, str, bool)):
        return
    else:
        raise AssertionError(f"Unsupported JSON value type at {path}: {type(value)}")


def test_model_shapes_and_param_count() -> None:
    torch.manual_seed(0)
    model = ImpalaGruRppo()
    total_params = sum(p.numel() for p in model.parameters())
    inference_params = sum(
        p.numel()
        for module in (model.encoder, model.gru, model.actor)
        for p in module.parameters()
    )
    critic_params = sum(p.numel() for p in model.critic.parameters())
    assert 1_000_000 <= total_params <= 1_400_000
    assert total_params - inference_params == critic_params
    assert model.encoder.flat_dim == 32 * 8 * 8
    assert model.gru.input_size == 266
    assert model.gru.hidden_size == 256
    assert model.action_dim == 2 and model.action_mode == "2d_split"

    x = torch.randn(1, 4, 64, 64)
    for stage, expected_size in zip(model.encoder.stages, (32, 16, 8), strict=True):
        x = stage(x)
        assert tuple(x.shape[-2:]) == (expected_size, expected_size)
    spatial = torch.randn(3, 4, 64, 64)
    hud = torch.randn(3, 7) * 0.1
    embedding = model.encode(spatial, hud)
    assert tuple(embedding.shape) == (3, 256)
    assert torch.isfinite(embedding).all()

    raw_model = ImpalaGruRppo(action_mode="3d_raw", dist="squashed_normal")
    assert raw_model.action_dim == 3 and raw_model.dist_type == "squashed_normal"
    assert raw_model.gru.input_size == 266


def test_beta_distribution_bounds_mode_logprob_entropy() -> None:
    torch.manual_seed(1)
    params = torch.randn(5, 4, requires_grad=True)
    low = torch.tensor([-1.0, -1.0])
    high = torch.tensor([1.0, 1.0])
    dist = ActionDistribution("beta", params, low, high)
    alpha, beta = dist.alpha, dist.beta
    assert (alpha >= 1.0).all() and (beta >= 1.0).all()
    assert torch.allclose(alpha, torch.nn.functional.softplus(params[:, :2]) + 1.0)
    assert torch.allclose(beta, torch.nn.functional.softplus(params[:, 2:]) + 1.0)

    samples = dist.sample()
    assert samples.shape == (5, 2)
    assert (samples >= -1.0).all() and (samples <= 1.0).all()
    expected_mode = torch.clamp((alpha / (alpha + beta)) * 2.0 - 1.0, low, high)
    assert torch.allclose(dist.mode(), expected_mode)

    base = torch.distributions.Beta(alpha, beta)
    u = ((samples + 1.0) * 0.5).clamp(1e-6, 1.0 - 1e-6)
    expected_log_prob = (base.log_prob(u) - math.log(2.0)).sum(dim=-1)
    expected_entropy = (base.entropy() + math.log(2.0)).sum(dim=-1)
    assert torch.allclose(dist.log_prob(samples), expected_log_prob, atol=1e-5)
    assert torch.allclose(dist.entropy(), expected_entropy, atol=1e-5)
    assert (dist.entropy() >= 0.0).all()

    loss = -(dist.log_prob(samples).mean() + 0.01 * dist.entropy().mean())
    loss.backward()
    assert params.grad is not None and torch.isfinite(params.grad).all()


def test_squashed_normal_mode_and_logprob() -> None:
    params = torch.tensor([[0.3, -0.2, 0.0, 0.5]], requires_grad=True)
    low = torch.tensor([-1.0, -1.0])
    high = torch.tensor([1.0, 1.0])
    dist = ActionDistribution("squashed_normal", params, low, high)
    assert torch.allclose(dist.mode(), torch.tanh(params[:, :2]))
    samples = dist.sample()
    assert samples.shape == (1, 2)
    assert (samples >= -1.0).all() and (samples <= 1.0).all()

    mean = params[:, :2]
    std = params[:, 2:].exp()
    z = torch.atanh(samples.clamp(-1.0 + 1e-6, 1.0 - 1e-6))
    normal_lp = torch.distributions.Normal(mean, std).log_prob(z)
    log_det = 2.0 * (math.log(2.0) - z - torch.nn.functional.softplus(-2.0 * z))
    expected_log_prob = (normal_lp - log_det).sum(dim=-1)
    assert torch.allclose(dist.log_prob(samples), expected_log_prob, atol=1e-5)
    expected_entropy = torch.distributions.Normal(mean, std).entropy().sum(dim=-1)
    assert torch.allclose(dist.entropy(), expected_entropy, atol=1e-5)

    loss = -(dist.log_prob(samples).mean() + 0.01 * dist.entropy().mean())
    loss.backward()
    assert params.grad is not None and torch.isfinite(params.grad).all()


@pytest.mark.parametrize("dist", ["beta", "squashed_normal"])
def test_forward_sequence_matches_act_step_with_resets(dist: str) -> None:
    torch.manual_seed(2)
    model = ImpalaGruRppo(dist=dist)
    model.eval()
    batch_size, seq_len = 3, 6
    spatial = torch.randn(batch_size, seq_len, 4, 64, 64)
    hud = torch.randn(batch_size, seq_len, 7) * 0.2
    prev_actions = torch.zeros(batch_size, seq_len, 3)
    prev_actions[:, :, 1:] = torch.rand(batch_size, seq_len, 2)
    hidden0 = torch.randn(1, batch_size, 256)
    reset_mask = torch.tensor(
        [
            [False, True, False, False, True, False],
            [True, False, False, True, False, False],
            [False, False, True, False, False, True],
        ]
    )
    seq_out = model.forward_sequence(
        spatial, hud, prev_actions, hidden0, reset_mask=reset_mask
    )
    assert tuple(seq_out.actor_params.shape) == (batch_size, seq_len, 4)
    assert tuple(seq_out.values.shape) == (batch_size, seq_len)
    assert tuple(seq_out.hidden_final.shape) == (1, batch_size, 256)

    hidden = hidden0.clone()
    params_steps: list[torch.Tensor] = []
    value_steps: list[torch.Tensor] = []
    with torch.no_grad():
        for step in range(seq_len):
            zero = torch.zeros_like(hidden)
            hidden = torch.where(reset_mask[:, step].view(1, batch_size, 1), zero, hidden)
            step_out = model.act_step(
                spatial[:, step],
                hud[:, step],
                prev_actions[:, step],
                hidden,
                deterministic=True,
            )
            hidden = step_out.hidden
            params_steps.append(model.actor(hidden[0]))
            value_steps.append(step_out.value)
    step_params = torch.stack(params_steps, dim=1)
    step_values = torch.stack(value_steps, dim=1)
    assert torch.allclose(seq_out.actor_params, step_params, atol=1e-5, rtol=1e-4)
    assert torch.allclose(seq_out.values, step_values, atol=1e-5, rtol=1e-4)
    assert torch.allclose(seq_out.hidden_final, hidden, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize(
    ("dist", "action_mode"),
    [
        ("beta", "2d_split"),
        ("beta", "3d_raw"),
        ("squashed_normal", "2d_split"),
        ("squashed_normal", "3d_raw"),
    ],
)
def test_act_step_bounds_and_finite_gradients(dist: str, action_mode: str) -> None:
    torch.manual_seed(3)
    model = ImpalaGruRppo(dist=dist, action_mode=action_mode)
    spatial = torch.randn(2, 4, 64, 64)
    hud = torch.randn(2, 7) * 0.1
    prev_action = torch.zeros(2, 3)
    hidden = torch.zeros(1, 2, 256)
    out = model.act_step(spatial, hud, prev_action, hidden)
    action_dim = 2 if action_mode == "2d_split" else 3
    assert tuple(out.action.shape) == (2, action_dim)
    assert tuple(out.log_prob.shape) == (2,)
    assert tuple(out.entropy.shape) == (2,)
    assert tuple(out.value.shape) == (2,)
    assert tuple(out.hidden.shape) == (1, 2, 256)
    assert torch.isfinite(out.action).all()
    assert torch.isfinite(out.log_prob).all()
    assert torch.isfinite(out.entropy).all()
    assert torch.isfinite(out.value).all()
    low, high = ACTION_BOUNDS[action_mode]
    assert (out.action >= torch.tensor(low)).all() and (out.action <= torch.tensor(high)).all()

    dist_obj = model.make_distribution(model.actor(out.hidden[0]))
    loss = (
        -(
            dist_obj.log_prob(out.action.detach()).mean()
            + 0.01 * dist_obj.entropy().mean()
        )
        + 0.5 * out.value.pow(2).mean()
        + 0.1 * out.hidden.pow(2).mean()
    )
    model.zero_grad(set_to_none=True)
    loss.backward()
    grads = [p.grad for p in model.parameters()]
    assert all(g is None or torch.isfinite(g).all() for g in grads)
    for module in (model.encoder, model.gru, model.actor, model.critic):
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters()
        )


def test_export_load_stripped_and_deterministic(
    default_model: ImpalaGruRppo, exported_checkpoint: Path
) -> None:
    payload = torch.load(exported_checkpoint, map_location="cpu", weights_only=True)
    assert set(payload.keys()) == {"state_dict", "config"}
    state_dict = payload["state_dict"]
    assert state_dict
    assert all(key.startswith(("encoder.", "gru.", "actor.")) for key in state_dict)
    assert not any(key.startswith("critic.") for key in state_dict)
    assert all(
        tensor.dtype == torch.float32 and tensor.device.type == "cpu"
        for tensor in state_dict.values()
    )
    config = payload["config"]
    for key in (
        "spatial_size",
        "action_dim",
        "action_mode",
        "action_repeat",
        "dist",
        "channels",
        "embed_dim",
        "hidden_dim",
    ):
        assert key in config
    assert config["channels"] == [16, 32, 32]
    json.dumps(config)
    assert exported_checkpoint.stat().st_size < 6 * 1024 * 1024

    loaded = load_inference_model(exported_checkpoint, device="cpu")
    assert isinstance(loaded, InferencePolicy)
    assert not loaded.training
    assert all(
        p.dtype == torch.float32 and p.device.type == "cpu" for p in loaded.parameters()
    )
    assert not any(key.startswith("critic.") for key in loaded.state_dict())

    torch.manual_seed(11)
    spatial = torch.randn(2, 4, 64, 64)
    hud = torch.randn(2, 7) * 0.1
    prev_action = torch.zeros(2, 3)
    hidden = torch.zeros(1, 2, 256)
    with torch.inference_mode():
        action_a, hidden_a = loaded.act(spatial, hud, prev_action, hidden)
        action_b, hidden_b = loaded.act(spatial, hud, prev_action, hidden)
        reference = default_model.act_step(
            spatial, hud, prev_action, hidden, deterministic=True
        )
    assert torch.equal(action_a, action_b)
    assert torch.equal(hidden_a, hidden_b)
    assert torch.allclose(action_a, reference.deterministic_action, atol=1e-6)
    assert torch.allclose(hidden_a, reference.hidden, atol=1e-6)


def test_inference_config_normalization_and_fallback(tmp_path: Path) -> None:
    cfg = normalize_inference_config(
        {"action_mode": "3d_raw", "channels": (8, 16), "embed_dim": 32, "hidden_dim": 32}
    )
    assert cfg["action_dim"] == 3
    assert cfg["channels"] == [8, 16]
    assert cfg["spatial_size"] == 64 and cfg["dist"] == "beta"
    with pytest.raises(ValueError):
        normalize_inference_config({"action_mode": "3d_raw", "action_dim": 2})
    with pytest.raises(ValueError):
        normalize_inference_config({"dist": "gaussian"})

    model = ImpalaGruRppo(action_mode="3d_raw", dist="squashed_normal", action_repeat=4)
    payload = export_inference_state_dict(model)
    payload["config"] = {"action_mode": "3d_raw", "dist": "squashed_normal"}
    path = tmp_path / "partial_config.pt"
    torch.save(payload, path)
    loaded = load_inference_model(path, device="cpu", config_overrides={"action_repeat": 4})
    assert loaded.action_repeat == 4
    assert loaded.action_mode == "3d_raw" and loaded.action_dim == 3
    assert loaded.dist_type == "squashed_normal"
    assert loaded.spatial_size == 64 and loaded.hidden_dim == 256


def test_rppo_agent_contract_and_action_repeat_cache(exported_checkpoint: Path) -> None:
    agent = RppoAgent(exported_checkpoint, device="cpu")
    assert agent.action_repeat == 2
    assert agent.action_mode == "2d_split"
    assert agent.spatial_size == 64
    frames = _random_frames(6, seed=5)
    extreme = [
        np.zeros((96, 96, 3), dtype=np.uint8),
        np.full((96, 96, 3), 255, dtype=np.uint8),
    ]
    with pytest.raises(ValueError):
        agent.predict(np.zeros((96, 96, 2), dtype=np.uint8))
    with pytest.raises(ValueError):
        agent.predict(np.zeros((64, 64, 3), dtype=np.uint8))

    agent.reset(0)
    for obs in frames + extreme:
        action = agent.predict(obs)
        assert isinstance(action, np.ndarray)
        assert action.shape == (3,) and action.dtype == np.float32
        assert np.isfinite(action).all()
        assert -1.0 <= float(action[0]) <= 1.0
        assert 0.0 <= float(action[1]) <= 1.0
        assert 0.0 <= float(action[2]) <= 1.0

    agent.reset(7)
    calls = {"count": 0}
    original_extract = agent.extractor.extract

    def spy(observation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        calls["count"] += 1
        return original_extract(observation)

    agent.extractor.extract = spy  # type: ignore[method-assign]
    actions = [agent.predict(obs) for obs in frames[:4]]
    assert calls["count"] == 2
    assert np.array_equal(actions[1], actions[0])
    assert np.array_equal(actions[3], actions[2])

    second_agent = RppoAgent(exported_checkpoint, device="cpu")
    second_agent.reset(3)
    first_action = second_agent.predict(frames[0])
    cached_action = second_agent.predict(np.zeros((96, 96, 3), dtype=np.uint8))
    assert np.array_equal(cached_action, first_action)


def test_rppo_agent_uses_checkpoint_config(tmp_path: Path) -> None:
    model = ImpalaGruRppo(action_mode="3d_raw", dist="squashed_normal", action_repeat=3)
    path = tmp_path / "raw_config.pt"
    save_inference_model(model, path)
    agent = RppoAgent(
        path,
        config={"action_repeat": 1, "action_mode": "2d_split", "dist": "beta"},
        device="cpu",
    )
    assert agent.action_repeat == 3
    assert agent.action_mode == "3d_raw"
    assert agent.dist_type == "squashed_normal"
    assert agent.policy_action_dim == 3
    agent.reset(1)
    calls = {"count": 0}
    original_extract = agent.extractor.extract

    def spy(observation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        calls["count"] += 1
        return original_extract(observation)

    agent.extractor.extract = spy  # type: ignore[method-assign]
    for obs in _random_frames(6, seed=8):
        action = agent.predict(obs)
        assert action.shape == (3,) and action.dtype == np.float32
        assert np.isfinite(action).all()
        assert -1.0 <= float(action[0]) <= 1.0
        assert 0.0 <= float(action[1]) <= 1.0 and 0.0 <= float(action[2]) <= 1.0
    assert calls["count"] == 2


def test_rppo_agent_reset_determinism(exported_checkpoint: Path) -> None:
    agent = RppoAgent(exported_checkpoint, device="cpu")
    stream = _random_frames(7, seed=9)
    agent.reset(123)
    first = [agent.predict(obs) for obs in stream]
    agent.reset(999)
    for obs in reversed(stream):
        agent.predict(obs)
    agent.reset(123)
    second = [agent.predict(obs) for obs in stream]
    for action_a, action_b in zip(first, second, strict=True):
        assert action_a.dtype == np.float32
        assert np.array_equal(action_a, action_b)
    other = RppoAgent(exported_checkpoint, device="cpu")
    other.reset(123)
    third = [other.predict(obs) for obs in stream]
    for action_a, action_b in zip(first, third, strict=True):
        assert np.array_equal(action_a, action_b)
    agent.reset(5)
    assert agent._step_idx == 0 and agent._cached_action is None
    assert int(torch.count_nonzero(agent._hidden)) == 0
    assert int(torch.count_nonzero(agent._prev_action)) == 0


def test_rppo_agent_cpu_latency(exported_checkpoint: Path) -> None:
    agent = RppoAgent(exported_checkpoint, device="cpu")
    observations = collect_observation_sequence(n_frames=80, seed=1000, domain_randomize=True)
    stats = measure_predict_latency(agent, observations, warmup=10, seed=0)
    assert stats["n_steps"] == 80
    assert stats["mean_ms"] < 6.0
    assert stats["p95_ms"] < 8.0


def test_config_yaml_matches_defaults() -> None:
    cfg = load_config(CONFIG_PATH)
    assert isinstance(cfg, TrainerConfig)
    assert cfg.total_env_steps == 2_000_000
    assert cfg.num_envs == 10 and cfg.vector_mode == "async"
    assert cfg.rollout_steps == 128 and cfg.chunk_len == 32
    assert cfg.minibatch_chunks == 8 and cfg.epochs == 4
    assert cfg.gamma == 0.99 and cfg.gae_lambda == 0.95 and cfg.clip_coef == 0.2
    assert cfg.clip_vf == 0.2 and cfg.vf_coef == 0.5
    assert cfg.ent_coef_start == 0.005 and cfg.ent_coef_end == 0.001
    assert cfg.lr_start == 3e-4 and cfg.lr_end == 3e-5
    assert cfg.max_grad_norm == 0.5 and cfg.adam_eps == 1e-5
    assert cfg.spatial_size == 64
    assert cfg.action_mode == "2d_split" and cfg.action_repeat == 2
    assert cfg.dist == "beta" and cfg.channels == (16, 32, 32)
    assert cfg.embed_dim == 256 and cfg.hidden_dim == 256
    assert cfg.randomize_fraction == 0.8 and cfg.lap_complete_percent == 0.95
    assert cfg.stall_enabled is True and cfg.stall_min_step == 50
    assert cfg.stall_no_reward_steps == 100 and cfg.stall_min_cum_reward == -25.0
    assert cfg.export_interval_updates == 50 and cfg.log_interval == 1


def test_trainer_smoke_real_carracing(tmp_path: Path) -> None:
    run_dir = tmp_path / "smoke"
    summary = main(
        default_config=CONFIG_PATH,
        argv=[
            "--env-steps",
            "64",
            "--run-dir",
            str(run_dir),
            "--num-envs",
            "2",
            "--vector-mode",
            "sync",
            "--rollout-steps",
            "8",
            "--chunk-len",
            "4",
            "--minibatch-chunks",
            "2",
            "--epochs",
            "2",
            "--device",
            "cpu",
            "--seed",
            "0",
            "--export-interval-updates",
            "1",
            "--log-interval",
            "1",
        ],
    )
    assert summary["env_frames"] == 64
    assert summary["agent_steps"] == 32
    assert summary["updates"] == 2
    assert summary["total_env_steps_target"] == 64
    assert summary["collect_time_s"] > 0.0
    assert summary["update_time_s"] > 0.0
    assert summary["wall_time_s"] > 0.0
    assert summary["all_metrics_finite"] is True
    assert 1_000_000 <= summary["model_params"] <= 1_400_000
    assert summary["inference_params"] < summary["model_params"]

    metrics_path = run_dir / "metrics.jsonl"
    rows = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 2
    for row in rows:
        for key in (
            "loss",
            "policy_loss",
            "value_loss",
            "entropy",
            "approx_kl",
            "clipfrac",
            "grad_norm",
            "lr",
            "ent_coef",
        ):
            assert isinstance(row[key], float) and math.isfinite(row[key])
        assert row["grad_norm"] >= 0.0
        assert row["entropy"] >= 0.0
        assert 0.0 <= row["clipfrac"] <= 1.0
        assert row["approx_kl"] >= -1e-6
        assert row["collect_time_s"] > 0.0 and row["update_time_s"] > 0.0
        assert row["env_frames"] == row["update"] * 32
    assert rows[-1]["env_frames"] == 64 and rows[-1]["agent_steps"] == 32

    export_path = Path(summary["export_path"])
    assert export_path == run_dir / "model_inference.pt"
    assert export_path.exists()
    assert 0 < export_path.stat().st_size < 6 * 1024 * 1024
    summary_path = run_dir / "summary.json"
    loaded_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    _assert_finite_json(loaded_summary)
    _assert_finite_json(rows)
    for text in (
        summary_path.read_text(encoding="utf-8"),
        metrics_path.read_text(encoding="utf-8"),
    ):
        assert "NaN" not in text and "Infinity" not in text
    assert loaded_summary["final_metrics"]["env_frames"] == 64
    assert loaded_summary["hardware"]["python"]

    observations = collect_observation_sequence(n_frames=3, seed=1000, domain_randomize=True)
    agent = RppoAgent(export_path, config=summary["config"], device="cpu")
    agent.reset(0)
    action = agent.predict(observations[0])
    assert action.shape == (3,) and action.dtype == np.float32
    assert np.isfinite(action).all()
    assert -1.0 <= float(action[0]) <= 1.0
    assert 0.0 <= float(action[1]) <= 1.0 and 0.0 <= float(action[2]) <= 1.0
