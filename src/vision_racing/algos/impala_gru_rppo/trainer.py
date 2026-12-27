"""Recurrent PPO trainer for the IMPALA CNN + GRU agent on CarRacing-v3.

Pure PyTorch CleanRL-style Recurrent PPO:
    * vectorized training envs with 80/20 domain-randomization mix,
    * recurrent rollout collection storing features and hidden states on CPU,
    * chunked sequence PPO updates with exact done-masked GRU resets,
    * linear schedules for learning rate and entropy coefficient,
    * separate data-collection and learner-update wall-clock accounting,
    * stripped float32 inference checkpoint export for CPU evaluation.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from vision_racing.algos.impala_gru_rppo.model import (  # noqa: E402
    DIST_TYPES,
    ENV_ACTION_DIM,
    ImpalaGruRppo,
    save_inference_model,
)
from vision_racing.envs.wrappers import (  # noqa: E402
    ACTION_MODES,
    VECTOR_MODES,
    make_training_vec_env,
    map_policy_action_batch,
    reset_training_env,
)
from vision_racing.eval.benchmark import hardware_specs  # noqa: E402
from vision_racing.features.extractor import (  # noqa: E402
    HUD_DIM,
    SPATIAL_CHANNELS,
    FeatureExtractor,
    normalize_hud,
)


@dataclass
class TrainerConfig:
    """Training configuration loaded from YAML with code fallbacks."""

    seed: int = 0
    device: str = "auto"
    run_dir: str = "runs/impala_gru_rppo"
    total_env_steps: int = 2_000_000
    num_envs: int = 10
    vector_mode: str = "async"
    rollout_steps: int = 128
    chunk_len: int = 32
    minibatch_chunks: int = 8
    epochs: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    clip_vf: float = 0.2
    vf_coef: float = 0.5
    ent_coef_start: float = 0.005
    ent_coef_end: float = 0.001
    lr_start: float = 3e-4
    lr_end: float = 3e-5
    max_grad_norm: float = 0.5
    adam_eps: float = 1e-5
    spatial_size: int = 64
    action_mode: str = "2d_split"
    action_repeat: int = 2
    dist: str = "beta"
    channels: tuple[int, ...] = (16, 32, 32)
    embed_dim: int = 256
    hidden_dim: int = 256
    randomize_fraction: float = 0.8
    lap_complete_percent: float = 0.95
    stall_enabled: bool = True
    stall_min_step: int = 50
    stall_no_reward_steps: int = 100
    stall_min_cum_reward: float = -25.0
    track_repeat: int = 1
    offtrack_penalty_coef: float = 0.0
    offtrack_exp_scale: float = 0.25
    loiter_penalty: float = 0.0
    loiter_window: int = 30
    loiter_min_disp: float = 12.0
    loiter_min_step: int = 40
    export_interval_updates: int = 50
    save_snapshots: bool = False
    save_full_checkpoints: bool = False
    log_interval: int = 1
    init_actor_from: str = ""
    resume_from: str = ""
    reset_optimizer: bool = False
    critic_warmup_updates: int = 0
    detach_critic: bool = False
    huber_critic_delta: float = 0.0


_INT_FIELDS = frozenset(
    {
        "seed",
        "total_env_steps",
        "num_envs",
        "rollout_steps",
        "chunk_len",
        "minibatch_chunks",
        "epochs",
        "spatial_size",
        "action_repeat",
        "embed_dim",
        "hidden_dim",
        "stall_min_step",
        "stall_no_reward_steps",
        "track_repeat",
        "loiter_window",
        "loiter_min_step",
        "export_interval_updates",
        "log_interval",
        "critic_warmup_updates",
    }
)
_FLOAT_FIELDS = frozenset(
    {
        "gamma",
        "gae_lambda",
        "clip_coef",
        "clip_vf",
        "vf_coef",
        "ent_coef_start",
        "ent_coef_end",
        "lr_start",
        "lr_end",
        "max_grad_norm",
        "adam_eps",
        "randomize_fraction",
        "lap_complete_percent",
        "stall_min_cum_reward",
        "offtrack_penalty_coef",
        "offtrack_exp_scale",
        "loiter_penalty",
        "loiter_min_disp",
        "huber_critic_delta",
    }
)
_BOOL_FIELDS = frozenset(
    {
        "stall_enabled",
        "save_snapshots",
        "save_full_checkpoints",
        "reset_optimizer",
        "detach_critic",
    }
)
_STR_FIELDS = frozenset(
    {
        "device",
        "run_dir",
        "vector_mode",
        "action_mode",
        "dist",
        "init_actor_from",
        "resume_from",
    }
)
_FIELD_NAMES = frozenset(field.name for field in fields(TrainerConfig))
_STAT_KEYS = (
    "loss",
    "policy_loss",
    "value_loss",
    "entropy",
    "approx_kl",
    "clipfrac",
    "grad_norm",
)


def _coerce_value(name: str, value: Any) -> Any:
    if name == "channels":
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise ValueError(f"channels must be a sequence of ints, got {value!r}")
        channels = tuple(int(v) for v in value)
        if len(channels) < 1 or any(v < 1 for v in channels):
            raise ValueError(f"channels must be positive, got {channels}")
        return channels
    if name in _INT_FIELDS:
        if isinstance(value, bool):
            raise ValueError(f"{name} must be an int, got bool")
        try:
            return int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be an int, got {value!r}") from exc
    if name in _FLOAT_FIELDS:
        if isinstance(value, bool):
            raise ValueError(f"{name} must be a float, got bool")
        try:
            out = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a float, got {value!r}") from exc
        if not math.isfinite(out):
            raise ValueError(f"{name} must be finite, got {value!r}")
        return out
    if name in _BOOL_FIELDS:
        if not isinstance(value, bool):
            raise ValueError(f"{name} must be a bool, got {value!r}")
        return value
    if name in _STR_FIELDS:
        if not isinstance(value, str):
            raise ValueError(f"{name} must be a string, got {value!r}")
        return value
    raise ValueError(f"Unknown config field {name!r}")


def _config_from_mapping(mapping: Mapping[str, Any], base: TrainerConfig) -> TrainerConfig:
    unknown = sorted(str(key) for key in (set(mapping) - _FIELD_NAMES))
    if unknown:
        raise ValueError(f"Unknown config keys: {unknown}")
    values = {field.name: getattr(base, field.name) for field in fields(TrainerConfig)}
    for key, value in mapping.items():
        values[key] = _coerce_value(key, value)
    return TrainerConfig(**values)


def load_config(path: str | Path) -> TrainerConfig:
    """Load a YAML training config and validate its fields."""
    with open(path, encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"Training config must be a mapping: {path}")
    config = _config_from_mapping(raw, TrainerConfig())
    validate_config(config)
    return config


def override_config(config: TrainerConfig, overrides: Mapping[str, Any]) -> TrainerConfig:
    """Apply validated overrides on top of an existing config."""
    updated = _config_from_mapping(overrides, config)
    validate_config(updated)
    return updated


def config_to_dict(config: TrainerConfig) -> dict[str, Any]:
    out = {field.name: getattr(config, field.name) for field in fields(TrainerConfig)}
    out["channels"] = list(config.channels)
    return out


def validate_config(config: TrainerConfig) -> None:
    """Validate hyperparameter ranges and rollout/chunk geometry."""
    if config.total_env_steps < 1:
        raise ValueError("total_env_steps must be >= 1")
    if config.num_envs < 1:
        raise ValueError("num_envs must be >= 1")
    if config.vector_mode not in VECTOR_MODES:
        raise ValueError(f"vector_mode must be one of {VECTOR_MODES}, got {config.vector_mode!r}")
    if config.rollout_steps < 1:
        raise ValueError("rollout_steps must be >= 1")
    if config.chunk_len < 1 or config.chunk_len > config.rollout_steps:
        raise ValueError("chunk_len must be in [1, rollout_steps]")
    if config.rollout_steps % config.chunk_len != 0:
        raise ValueError(
            f"rollout_steps ({config.rollout_steps}) must be divisible by "
            f"chunk_len ({config.chunk_len})"
        )
    if config.minibatch_chunks < 1:
        raise ValueError("minibatch_chunks must be >= 1")
    if config.epochs < 1:
        raise ValueError("epochs must be >= 1")
    if not 0.0 <= config.gamma <= 1.0:
        raise ValueError("gamma must be in [0, 1]")
    if not 0.0 <= config.gae_lambda <= 1.0:
        raise ValueError("gae_lambda must be in [0, 1]")
    if config.clip_coef < 0.0:
        raise ValueError("clip_coef must be >= 0")
    if config.clip_vf < 0.0:
        raise ValueError("clip_vf must be >= 0")
    if config.vf_coef < 0.0:
        raise ValueError("vf_coef must be >= 0")
    if config.ent_coef_start < 0.0 or config.ent_coef_end < 0.0:
        raise ValueError("entropy coefficients must be >= 0")
    if config.lr_start <= 0.0 or config.lr_end <= 0.0:
        raise ValueError("learning rates must be > 0")
    if config.max_grad_norm <= 0.0:
        raise ValueError("max_grad_norm must be > 0")
    if config.adam_eps <= 0.0:
        raise ValueError("adam_eps must be > 0")
    if config.spatial_size < 8:
        raise ValueError("spatial_size must be >= 8")
    if config.action_mode not in ACTION_MODES:
        raise ValueError(f"action_mode must be one of {ACTION_MODES}, got {config.action_mode!r}")
    if config.action_repeat < 1:
        raise ValueError("action_repeat must be >= 1")
    if config.dist not in DIST_TYPES:
        raise ValueError(f"dist must be one of {DIST_TYPES}, got {config.dist!r}")
    if len(config.channels) < 1 or any(c < 1 for c in config.channels):
        raise ValueError(f"channels must be positive, got {config.channels}")
    if config.embed_dim < 1 or config.hidden_dim < 1:
        raise ValueError("embed_dim and hidden_dim must be >= 1")
    if not 0.0 <= config.randomize_fraction <= 1.0:
        raise ValueError("randomize_fraction must be in [0, 1]")
    if not 0.0 < config.lap_complete_percent <= 1.0:
        raise ValueError("lap_complete_percent must be in (0, 1]")
    if config.stall_min_step < 0:
        raise ValueError("stall_min_step must be >= 0")
    if config.stall_no_reward_steps < 1:
        raise ValueError("stall_no_reward_steps must be >= 1")
    if config.track_repeat < 1:
        raise ValueError("track_repeat must be >= 1")
    if config.offtrack_penalty_coef < 0.0:
        raise ValueError("offtrack_penalty_coef must be >= 0")
    if config.offtrack_exp_scale < 0.0:
        raise ValueError("offtrack_exp_scale must be >= 0")
    if config.loiter_penalty < 0.0:
        raise ValueError("loiter_penalty must be >= 0")
    if config.loiter_window < 2:
        raise ValueError("loiter_window must be >= 2")
    if config.loiter_min_disp < 0.0:
        raise ValueError("loiter_min_disp must be >= 0")
    if config.export_interval_updates < 1:
        raise ValueError("export_interval_updates must be >= 1")
    if config.log_interval < 1:
        raise ValueError("log_interval must be >= 1")
    if config.critic_warmup_updates < 0:
        raise ValueError("critic_warmup_updates must be >= 0")


def resolve_device(spec: str) -> torch.device:
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if spec.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"Device {spec!r} requested but CUDA is not available; pass --device cpu"
        )
    try:
        return torch.device(spec)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"Invalid device {spec!r}") from exc


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _linear_value(start: float, end: float, progress: float) -> float:
    clamped = min(max(progress, 0.0), 1.0)
    return float(start + (end - start) * clamped)


def _json_line(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, allow_nan=False, sort_keys=False)


def train(config: TrainerConfig | Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Run Recurrent PPO training and return the written summary dict."""
    if config is None:
        cfg = TrainerConfig()
    elif isinstance(config, TrainerConfig):
        cfg = config
    elif isinstance(config, Mapping):
        cfg = _config_from_mapping(config, TrainerConfig())
    else:
        raise TypeError(f"config must be TrainerConfig, mapping, or None, got {type(config)}")
    validate_config(cfg)
    seed_everything(cfg.seed)
    device = resolve_device(cfg.device)

    run_dir = Path(cfg.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"
    summary_path = run_dir / "summary.json"
    export_path = run_dir / "model_inference.pt"
    metrics_path.write_text("", encoding="utf-8")

    wall_start = time.perf_counter()
    hardware = hardware_specs()

    num_envs = cfg.num_envs
    rollout_steps = cfg.rollout_steps
    chunk_len = cfg.chunk_len
    action_repeat = cfg.action_repeat
    frames_per_update = num_envs * rollout_steps * action_repeat
    num_updates = max(1, math.ceil(cfg.total_env_steps / frames_per_update))
    chunks_per_env = rollout_steps // chunk_len
    total_chunks = num_envs * chunks_per_env

    model = ImpalaGruRppo(
        spatial_size=cfg.spatial_size,
        channels=cfg.channels,
        embed_dim=cfg.embed_dim,
        hidden_dim=cfg.hidden_dim,
        action_mode=cfg.action_mode,
        dist=cfg.dist,
        action_repeat=cfg.action_repeat,
    ).to(device=device, dtype=torch.float32)
    if cfg.resume_from:
        ckpt = torch.load(cfg.resume_from, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer = torch.optim.Adam(
            model.parameters(), lr=cfg.lr_start, eps=cfg.adam_eps
        )
        if not cfg.reset_optimizer:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        print(
            f"Resumed full checkpoint from {cfg.resume_from} "
            f"(update={ckpt.get('update', '?')}, env_frames={ckpt.get('env_frames', '?')}, "
            f"reset_optimizer={cfg.reset_optimizer})",
            flush=True,
        )
    else:
        if cfg.init_actor_from:
            ckpt = torch.load(cfg.init_actor_from, map_location=device, weights_only=False)
            state = ckpt.get("state_dict", ckpt)
            missing, unexpected = model.load_state_dict(state, strict=False)
            print(
                f"Initialized weights from {cfg.init_actor_from} "
                f"(missing={len(missing)}, unexpected={len(unexpected)}, "
                f"critic_warmup={cfg.critic_warmup_updates})",
                flush=True,
            )
        optimizer = torch.optim.Adam(
            model.parameters(), lr=cfg.lr_start, eps=cfg.adam_eps
        )
    extractor = FeatureExtractor(cfg.spatial_size)

    model_params = int(sum(p.numel() for p in model.parameters()))
    inference_params = int(
        sum(p.numel() for p in model.encoder.parameters())
        + sum(p.numel() for p in model.gru.parameters())
        + sum(p.numel() for p in model.actor.parameters())
    )

    envs = make_training_vec_env(
        num_envs=cfg.num_envs,
        randomize_fraction=cfg.randomize_fraction,
        vector_mode=cfg.vector_mode,
        action_mode=cfg.action_mode,
        action_repeat=cfg.action_repeat,
        lap_complete_percent=cfg.lap_complete_percent,
        stall_enabled=cfg.stall_enabled,
        stall_min_step=cfg.stall_min_step,
        stall_no_reward_steps=cfg.stall_no_reward_steps,
        stall_min_cum_reward=cfg.stall_min_cum_reward,
        track_repeat=cfg.track_repeat,
        offtrack_penalty_coef=cfg.offtrack_penalty_coef,
        offtrack_exp_scale=cfg.offtrack_exp_scale,
        loiter_penalty=cfg.loiter_penalty,
        loiter_window=cfg.loiter_window,
        loiter_min_disp=cfg.loiter_min_disp,
        loiter_min_step=cfg.loiter_min_step,
    )

    spatial_buf = torch.empty(
        (rollout_steps, num_envs, SPATIAL_CHANNELS, cfg.spatial_size, cfg.spatial_size),
        dtype=torch.float32,
        device="cpu",
    )
    hud_buf = torch.empty(
        (rollout_steps, num_envs, HUD_DIM), dtype=torch.float32, device="cpu"
    )
    action_buf = torch.empty(
        (rollout_steps, num_envs, model.action_dim), dtype=torch.float32, device="cpu"
    )
    logprob_buf = torch.empty(
        (rollout_steps, num_envs), dtype=torch.float32, device="cpu"
    )
    value_buf = torch.empty((rollout_steps, num_envs), dtype=torch.float32, device="cpu")
    reward_buf = torch.empty((rollout_steps, num_envs), dtype=torch.float32, device="cpu")
    done_buf = torch.zeros((rollout_steps, num_envs), dtype=torch.bool, device="cpu")
    prev_action_buf = torch.empty(
        (rollout_steps, num_envs, ENV_ACTION_DIM), dtype=torch.float32, device="cpu"
    )
    hidden_buf = torch.empty(
        (rollout_steps, num_envs, cfg.hidden_dim), dtype=torch.float32, device="cpu"
    )

    chunk_envs = torch.from_numpy(
        np.repeat(np.arange(num_envs, dtype=np.int64), chunks_per_env)
    )
    chunk_starts = torch.from_numpy(
        np.tile(np.arange(0, rollout_steps, chunk_len, dtype=np.int64), num_envs)
    )
    local_steps = torch.arange(chunk_len, dtype=torch.int64)

    episode_returns_all: list[float] = []
    episode_lengths_all: list[int] = []
    recent_returns: deque[float] = deque(maxlen=100)
    total_collect_time = 0.0
    total_update_time = 0.0
    total_export_time = 0.0
    last_row: dict[str, Any] | None = None
    loss_first: float | None = None
    loss_last: float | None = None

    try:
        obs, _ = reset_training_env(envs, seed=cfg.seed, randomize=True)
        setup_time = time.perf_counter() - wall_start

        hidden = torch.zeros(
            (1, num_envs, cfg.hidden_dim), dtype=torch.float32, device=device
        )
        zero_hidden = torch.zeros_like(hidden)
        prev_action = torch.zeros(
            (num_envs, ENV_ACTION_DIM), dtype=torch.float32, device=device
        )
        zero_prev_action = torch.zeros_like(prev_action)
        ep_returns = np.zeros(num_envs, dtype=np.float64)
        ep_lengths = np.zeros(num_envs, dtype=np.int64)

        for update_idx in range(num_updates):
            warmup = update_idx < cfg.critic_warmup_updates
            if cfg.critic_warmup_updates > 0 and update_idx in (0, cfg.critic_warmup_updates):
                for name, param in model.named_parameters():
                    param.requires_grad = (not warmup) or name.startswith("critic")
            progress = update_idx / (num_updates - 1) if num_updates > 1 else 0.0
            lr = _linear_value(cfg.lr_start, cfg.lr_end, progress)
            ent_coef = _linear_value(cfg.ent_coef_start, cfg.ent_coef_end, progress)
            for group in optimizer.param_groups:
                group["lr"] = lr

            completed_returns_update: list[float] = []
            completed_lengths_update: list[int] = []

            collect_start = time.perf_counter()
            with torch.no_grad():
                for step in range(rollout_steps):
                    spatial_np, hud_phys_np = extractor.extract_batch(obs)
                    hud_norm_np = normalize_hud(hud_phys_np).astype(
                        np.float32, copy=False
                    )
                    spatial_buf[step].copy_(
                        torch.from_numpy(np.ascontiguousarray(spatial_np))
                    )
                    hud_buf[step].copy_(
                        torch.from_numpy(np.ascontiguousarray(hud_norm_np))
                    )
                    prev_action_buf[step].copy_(prev_action.detach().cpu())
                    hidden_buf[step].copy_(hidden[0].detach().cpu())

                    spatial_t = spatial_buf[step].to(device)
                    hud_t = hud_buf[step].to(device)
                    step_out = model.act_step(
                        spatial_t, hud_t, prev_action, hidden, deterministic=False
                    )
                    action_buf[step].copy_(step_out.action.detach().cpu())
                    logprob_buf[step].copy_(step_out.log_prob.detach().cpu())
                    value_buf[step].copy_(step_out.value.detach().cpu())

                    policy_actions = (
                        step_out.action.detach().cpu().numpy().astype(np.float32, copy=False)
                    )
                    env_actions = map_policy_action_batch(policy_actions, cfg.action_mode)
                    # The training env wrapper owns action mapping and repeat, so
                    # it receives policy actions; prev_action stores the mapped 3D
                    # environment action that was actually applied.
                    next_obs, rewards, terminated, truncated, _ = envs.step(policy_actions)
                    rewards_np = np.asarray(rewards, dtype=np.float32)
                    done_np = np.logical_or(
                        np.asarray(terminated, dtype=bool),
                        np.asarray(truncated, dtype=bool),
                    )
                    reward_buf[step].copy_(torch.from_numpy(rewards_np))
                    done_buf[step].copy_(torch.from_numpy(done_np))

                    ep_returns += rewards_np.astype(np.float64)
                    ep_lengths += 1
                    for env_idx in np.flatnonzero(done_np):
                        idx = int(env_idx)
                        completed_returns_update.append(float(ep_returns[idx]))
                        completed_lengths_update.append(int(ep_lengths[idx]))
                        ep_returns[idx] = 0.0
                        ep_lengths[idx] = 0

                    done_t = torch.from_numpy(done_np).to(device)
                    env_action_t = torch.from_numpy(env_actions).to(device)
                    prev_action = torch.where(
                        done_t.unsqueeze(1), zero_prev_action, env_action_t
                    )
                    hidden = torch.where(
                        done_t.view(1, num_envs, 1), zero_hidden, step_out.hidden
                    )
                    obs = next_obs

                spatial_np, hud_phys_np = extractor.extract_batch(obs)
                hud_norm_np = normalize_hud(hud_phys_np).astype(np.float32, copy=False)
                bootstrap_out = model.act_step(
                    torch.from_numpy(np.ascontiguousarray(spatial_np)).to(device),
                    torch.from_numpy(np.ascontiguousarray(hud_norm_np)).to(device),
                    prev_action,
                    hidden,
                    deterministic=True,
                )
                last_values = (
                    bootstrap_out.value.detach().cpu().numpy().astype(np.float32, copy=False)
                )

            rewards_np = reward_buf.numpy()
            values_np = value_buf.numpy()
            dones_np = done_buf.numpy().astype(np.float32)
            advantages = np.zeros((rollout_steps, num_envs), dtype=np.float32)
            last_gae = np.zeros(num_envs, dtype=np.float32)
            for step in range(rollout_steps - 1, -1, -1):
                next_value = last_values if step == rollout_steps - 1 else values_np[step + 1]
                nonterminal = 1.0 - dones_np[step]
                delta = (
                    rewards_np[step] + cfg.gamma * next_value * nonterminal - values_np[step]
                )
                last_gae = (
                    delta + cfg.gamma * cfg.gae_lambda * nonterminal * last_gae
                )
                advantages[step] = last_gae
            returns_np = advantages + values_np
            adv_std = float(advantages.std())
            advantages = (advantages - float(advantages.mean())) / (adv_std + 1e-8)
            advantages_t = torch.from_numpy(advantages)
            returns_t = torch.from_numpy(returns_np)
            collect_time = time.perf_counter() - collect_start
            total_collect_time += collect_time

            update_start = time.perf_counter()
            model.train()
            stat_sums: dict[str, torch.Tensor] = {}
            num_minibatches = 0
            for _ in range(cfg.epochs):
                perm = torch.randperm(total_chunks)
                for start in range(0, total_chunks, cfg.minibatch_chunks):
                    batch_indices = perm[start : start + cfg.minibatch_chunks]
                    batch_size = int(batch_indices.numel())
                    t_idx = chunk_starts[batch_indices].unsqueeze(1) + local_steps.unsqueeze(0)
                    n_idx = chunk_envs[batch_indices].unsqueeze(1).expand(-1, chunk_len)

                    spatial_mb = spatial_buf[t_idx, n_idx].to(device=device)
                    hud_mb = hud_buf[t_idx, n_idx].to(device=device)
                    prev_mb = prev_action_buf[t_idx, n_idx].to(device=device)
                    actions_mb = action_buf[t_idx, n_idx].to(device=device)
                    old_logp_mb = logprob_buf[t_idx, n_idx].to(device=device)
                    old_values_mb = value_buf[t_idx, n_idx].to(device=device)
                    adv_mb = advantages_t[t_idx, n_idx].to(device=device)
                    returns_mb = returns_t[t_idx, n_idx].to(device=device)

                    chunk_start_index = chunk_starts[batch_indices]
                    chunk_env_index = chunk_envs[batch_indices]
                    hidden0_mb = (
                        hidden_buf[chunk_start_index, chunk_env_index]
                        .unsqueeze(0)
                        .to(device=device)
                    )
                    reset_mask_mb = torch.zeros(
                        (batch_size, chunk_len), dtype=torch.bool, device="cpu"
                    )
                    if chunk_len > 1:
                        reset_mask_mb[:, 1:] = done_buf[
                            t_idx[:, :-1], n_idx[:, :-1]
                        ]
                    reset_mask_mb = reset_mask_mb.to(device=device)

                    seq_out = model.forward_sequence(
                        spatial_mb,
                        hud_mb,
                        prev_mb,
                        hidden0_mb,
                        reset_mask_mb,
                        detach_critic=cfg.detach_critic and update_idx >= cfg.critic_warmup_updates,
                    )
                    dist = model.make_distribution(seq_out.actor_params)
                    new_log_prob = dist.log_prob(actions_mb)
                    entropy = dist.entropy()
                    new_values = seq_out.values

                    log_ratio = new_log_prob - old_logp_mb
                    ratio = torch.exp(log_ratio)
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    clipfrac = ((ratio - 1.0).abs() > cfg.clip_coef).float().mean()
                    policy_loss = torch.max(
                        -adv_mb * ratio,
                        -adv_mb * ratio.clamp(1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef),
                    ).mean()
                    if cfg.huber_critic_delta > 0.0:
                        value_loss = torch.nn.functional.huber_loss(
                            new_values, returns_mb, delta=float(cfg.huber_critic_delta)
                        )
                    elif cfg.clip_vf > 0.0:
                        clipped_values = old_values_mb + (
                            new_values - old_values_mb
                        ).clamp(-cfg.clip_vf, cfg.clip_vf)
                        value_loss = 0.5 * torch.max(
                            (new_values - returns_mb).pow(2),
                            (clipped_values - returns_mb).pow(2),
                        ).mean()
                    else:
                        value_loss = 0.5 * (new_values - returns_mb).pow(2).mean()
                    entropy_mean = entropy.mean()
                    if update_idx < cfg.critic_warmup_updates:
                        loss = cfg.vf_coef * value_loss
                    else:
                        loss = policy_loss - ent_coef * entropy_mean + cfg.vf_coef * value_loss

                    finite_ok = (
                        torch.isfinite(new_log_prob).all()
                        & torch.isfinite(entropy).all()
                        & torch.isfinite(new_values).all()
                        & torch.isfinite(loss)
                    )
                    if not bool(finite_ok):
                        raise FloatingPointError(
                            f"Non-finite PPO loss terms at update {update_idx + 1}"
                        )

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    if cfg.detach_critic:
                        policy_params = [
                            p
                            for n, p in model.named_parameters()
                            if not n.startswith("critic")
                        ]
                        critic_params = [
                            p
                            for n, p in model.named_parameters()
                            if n.startswith("critic")
                        ]
                        grad_norm_raw = torch.nn.utils.clip_grad_norm_(
                            policy_params, cfg.max_grad_norm
                        )
                        torch.nn.utils.clip_grad_norm_(critic_params, cfg.max_grad_norm)
                    else:
                        grad_norm_raw = torch.nn.utils.clip_grad_norm_(
                            model.parameters(), cfg.max_grad_norm
                        )
                    grad_norm = torch.as_tensor(
                        grad_norm_raw, dtype=torch.float32, device=device
                    )
                    if not bool(torch.isfinite(grad_norm)):
                        raise FloatingPointError(
                            f"Non-finite gradient norm at update {update_idx + 1}"
                        )
                    optimizer.step()

                    stats = {
                        "loss": loss.detach().float(),
                        "policy_loss": policy_loss.detach().float(),
                        "value_loss": value_loss.detach().float(),
                        "entropy": entropy_mean.detach().float(),
                        "approx_kl": approx_kl.detach().float(),
                        "clipfrac": clipfrac.detach().float(),
                        "grad_norm": grad_norm.detach().float(),
                    }
                    if num_minibatches == 0:
                        stat_sums = dict(stats)
                    else:
                        for key in _STAT_KEYS:
                            stat_sums[key] = stat_sums[key] + stats[key]
                    num_minibatches += 1
            update_time = time.perf_counter() - update_start
            total_update_time += update_time

            stacked_avg = (
                torch.stack([stat_sums[key] / float(num_minibatches) for key in _STAT_KEYS])
                .detach()
                .cpu()
                .tolist()
            )
            avg = {
                key: float(value) for key, value in zip(_STAT_KEYS, stacked_avg, strict=True)
            }
            if not all(math.isfinite(value) for value in avg.values()):
                raise FloatingPointError(
                    f"Non-finite averaged PPO metrics at update {update_idx + 1}"
                )

            episode_returns_all.extend(completed_returns_update)
            episode_lengths_all.extend(completed_lengths_update)
            recent_returns.extend(completed_returns_update)
            update_episode_mean = (
                float(np.mean(completed_returns_update)) if completed_returns_update else None
            )
            update_episode_length = (
                float(np.mean(completed_lengths_update)) if completed_lengths_update else None
            )
            recent_mean = float(np.mean(list(recent_returns))) if recent_returns else None

            env_frames = (update_idx + 1) * frames_per_update
            agent_steps = (update_idx + 1) * num_envs * rollout_steps
            row: dict[str, Any] = {
                "update": update_idx + 1,
                "env_frames": env_frames,
                "agent_steps": agent_steps,
                "lr": float(lr),
                "ent_coef": float(ent_coef),
                "loss": avg["loss"],
                "policy_loss": avg["policy_loss"],
                "value_loss": avg["value_loss"],
                "entropy": avg["entropy"],
                "approx_kl": avg["approx_kl"],
                "clipfrac": avg["clipfrac"],
                "grad_norm": avg["grad_norm"],
                "episodes_completed": len(completed_returns_update),
                "episode_return_mean": update_episode_mean,
                "episode_length_mean": update_episode_length,
                "episode_return_recent_mean": recent_mean,
                "collect_time_s": float(collect_time),
                "update_time_s": float(update_time),
                "total_time_s": float(time.perf_counter() - wall_start),
            }
            with open(metrics_path, "a", encoding="utf-8") as handle:
                handle.write(_json_line(row) + "\n")

            if update_idx % cfg.log_interval == 0 or update_idx == num_updates - 1:
                episode_note = (
                    f" ep_return={update_episode_mean:.2f}"
                    if update_episode_mean is not None
                    else ""
                )
                print(
                    f"update {update_idx + 1}/{num_updates} env_frames={env_frames} "
                    f"loss={avg['loss']:.4f} pg={avg['policy_loss']:.4f} "
                    f"vf={avg['value_loss']:.4f} ent={avg['entropy']:.4f} "
                    f"kl={avg['approx_kl']:.5f} clipfrac={avg['clipfrac']:.3f} "
                    f"grad_norm={avg['grad_norm']:.3f} collect_s={collect_time:.2f} "
                    f"update_s={update_time:.2f}{episode_note}",
                    flush=True,
                )

            if update_idx == 0:
                loss_first = avg["loss"]
            loss_last = avg["loss"]
            last_row = row

            if (update_idx + 1) % cfg.export_interval_updates == 0 or (
                update_idx == num_updates - 1
            ):
                export_start = time.perf_counter()
                save_inference_model(model, export_path)
                if cfg.save_snapshots:
                    snap_dir = run_dir / "checkpoints"
                    snap_dir.mkdir(parents=True, exist_ok=True)
                    save_inference_model(model, snap_dir / f"u{update_idx + 1:04d}.pt")
                if cfg.save_full_checkpoints:
                    full_dir = run_dir / "train_checkpoints"
                    full_dir.mkdir(parents=True, exist_ok=True)
                    full_payload = {
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "update": update_idx + 1,
                        "env_frames": env_frames,
                        "agent_steps": agent_steps,
                        "lr": float(lr),
                        "ent_coef": float(ent_coef),
                        "config": {f.name: getattr(cfg, f.name) for f in fields(cfg)},
                    }
                    torch.save(full_payload, full_dir / f"u{update_idx + 1:04d}.pt")
                    torch.save(full_payload, run_dir / "train_latest.pt")
                total_export_time += time.perf_counter() - export_start
    finally:
        envs.close()

    if not export_path.exists():
        export_start = time.perf_counter()
        save_inference_model(model, export_path)
        total_export_time += time.perf_counter() - export_start
    if last_row is None:  # pragma: no cover - loop always runs at least once
        raise RuntimeError("Training loop did not produce any update")

    all_returns_arr = np.asarray(episode_returns_all, dtype=np.float64)
    all_lengths_arr = np.asarray(episode_lengths_all, dtype=np.float64)
    if len(all_returns_arr):
        episode_summary: dict[str, Any] = {
            "episodes_completed": int(len(all_returns_arr)),
            "episode_return_mean": float(all_returns_arr.mean()),
            "episode_return_std": float(all_returns_arr.std()),
            "episode_return_min": float(all_returns_arr.min()),
            "episode_return_max": float(all_returns_arr.max()),
            "episode_length_mean": float(all_lengths_arr.mean()),
            "episode_return_recent_100_mean": (
                float(np.mean(list(recent_returns))) if recent_returns else None
            ),
        }
    else:
        episode_summary = {
            "episodes_completed": 0,
            "episode_return_mean": None,
            "episode_return_std": None,
            "episode_return_min": None,
            "episode_return_max": None,
            "episode_length_mean": None,
            "episode_return_recent_100_mean": None,
        }

    wall_time = time.perf_counter() - wall_start
    final_env_frames = int(last_row["env_frames"])
    final_agent_steps = int(last_row["agent_steps"])
    summary: dict[str, Any] = {
        "algorithm": "impala_gru_rppo",
        "config": config_to_dict(cfg),
        "device": str(device),
        "hardware": hardware,
        "run_dir": str(run_dir),
        "metrics_path": str(metrics_path),
        "export_path": str(export_path),
        "export_size_bytes": int(export_path.stat().st_size),
        "model_params": model_params,
        "inference_params": inference_params,
        "total_env_steps_target": int(cfg.total_env_steps),
        "env_frames": final_env_frames,
        "agent_steps": final_agent_steps,
        "updates": int(num_updates),
        "epochs": int(cfg.epochs),
        "chunks_per_env": int(chunks_per_env),
        "total_chunks": int(total_chunks),
        "minibatch_chunks": int(cfg.minibatch_chunks),
        "episodes": episode_summary,
        "loss_first": loss_first,
        "loss_last": loss_last,
        "final_metrics": last_row,
        "wall_time_s": float(wall_time),
        "setup_time_s": float(setup_time),
        "collect_time_s": float(total_collect_time),
        "update_time_s": float(total_update_time),
        "export_time_s": float(total_export_time),
        "all_metrics_finite": True,
    }
    summary_text = json.dumps(summary, allow_nan=False, indent=2)
    summary_path.write_text(summary_text + "\n", encoding="utf-8")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train IMPALA CNN + GRU Recurrent PPO on CarRacing-v3"
    )
    parser.add_argument("--config", type=Path, default=None, help="YAML config path")
    parser.add_argument(
        "--env-steps",
        "--total-env-steps",
        dest="total_env_steps",
        type=int,
        default=None,
        help="Target environment frames (rounded up to whole rollouts)",
    )
    parser.add_argument("--run-dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default=None, help="auto, cpu, or cuda")
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--vector-mode", type=str, default=None, choices=list(VECTOR_MODES))
    parser.add_argument("--rollout-steps", type=int, default=None)
    parser.add_argument("--chunk-len", type=int, default=None)
    parser.add_argument("--minibatch-chunks", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--export-interval-updates", type=int, default=None)
    parser.add_argument("--log-interval", type=int, default=None)
    parser.add_argument("--lr-start", type=float, default=None)
    parser.add_argument("--lr-end", type=float, default=None)
    parser.add_argument("--ent-coef-start", type=float, default=None)
    parser.add_argument("--ent-coef-end", type=float, default=None)
    parser.add_argument("--clip-coef", type=float, default=None)
    parser.add_argument("--clip-vf", type=float, default=None)
    parser.add_argument("--vf-coef", type=float, default=None)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--gae-lambda", type=float, default=None)
    parser.add_argument("--max-grad-norm", type=float, default=None)
    return parser


def main(
    default_config: str | Path | None = None, argv: list[str] | None = None
) -> dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    config_path = args.config if args.config is not None else default_config
    config = load_config(config_path) if config_path is not None else TrainerConfig()
    overrides = {
        key: value
        for key, value in vars(args).items()
        if key != "config" and value is not None
    }
    if overrides:
        config = override_config(config, overrides)
    else:
        validate_config(config)
    return train(config)


__all__ = [
    "TrainerConfig",
    "build_arg_parser",
    "config_to_dict",
    "load_config",
    "main",
    "override_config",
    "resolve_device",
    "seed_everything",
    "train",
    "validate_config",
]
