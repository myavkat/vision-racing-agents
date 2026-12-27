"""Training loop for Compact R2-Dreamer on CarRacing-v3.

Highlights:
    * ``EpisodeReplayBuffer``: RAM replay of resized uint8 RGB (64x64x3),
      float16 HUD physical telemetry, mapped 3D env actions (float32), rewards
      (float32) and done flags. Capacity is configured in environment frames
      (``replay_capacity_frames``) and converted to
      ``capacity_frames // action_repeat`` stored transitions. Completed
      episodes are evicted FIFO when over capacity; the in-progress episode is
      part of the sampling pool once it holds at least ``batch_length`` entries.
      Each episode stores an extra final entry with the terminal observation
      returned by the environment so terminal transitions can train the
      continue head.
    * ``MixedTrainingEnv``: episode-level palette mix (default 80% randomized
      ``domain_randomize=True`` / 20% default ``domain_randomize=False``) built
      from two single training envs; only the active env is stepped and both
      carry the training-only stall termination.
    * ``R2DreamerTrainer``: single-env collection at ~25 Hz (``action_repeat``
      frames per agent step) interleaved with one world-model optimizer update
      and (every ``ac_every`` updates) one actor-critic latent imagination
      update per ``train_ratio`` collected agent steps.
    * AMP uses bfloat16 autocast on CUDA when supported (float32 fallback, or
      float16 with GradScaler on older GPUs); all losses are computed and
      checked in float32. Any non-finite loss or gradient raises ``RuntimeError``.
    * Writes ``metrics.jsonl``, ``summary.json`` and the stripped float32
      inference export ``model_inference.pt`` into the run directory.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from vision_racing.algos.compact_r2dreamer.model import (  # noqa: E402
    Actor,
    Critic,
    ModelConfig,
    WorldModel,
    count_parameters,
    map_policy_action_torch,
    save_inference_checkpoint,
    twohot_cross_entropy,
    twohot_expect,
    world_model_loss,
)
from vision_racing.algos.compact_r2dreamer.rssm import RSSMState  # noqa: E402
from vision_racing.envs.wrappers import (  # noqa: E402
    make_training_env,
    make_training_vec_env,
    map_policy_action,
    map_policy_action_batch,
    reset_training_env,
)
from vision_racing.eval.benchmark import hardware_specs  # noqa: E402
from vision_racing.features.extractor import (  # noqa: E402
    FeatureExtractor,
    spatial_features_from_rgb_torch,
)

LOSS_TREND_KEYS = (
    "wm_total",
    "wm_kl_dyn",
    "wm_kl_rep",
    "wm_reward",
    "wm_continue",
    "wm_barlow",
    "actor_loss",
    "critic_loss",
)

EMPTY_AC_STATS: dict[str, float] = {
    "actor_loss": 0.0,
    "critic_loss": 0.0,
    "entropy": 0.0,
    "actor_log_prob": 0.0,
    "imagined_reward_mean": 0.0,
    "imagined_continue_mean": 0.0,
    "imagined_return_mean": 0.0,
    "target_value_mean": 0.0,
    "return_norm_low": 0.0,
    "return_norm_high": 0.0,
    "grad_norm_actor": 0.0,
    "grad_norm_critic": 0.0,
}


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class TrainConfig:
    """Full trainer config (flat YAML file with model + optimisation keys)."""

    model: ModelConfig = field(default_factory=ModelConfig)
    seed: int = 0
    device: str = "auto"
    amp: bool = True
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
    horizon: int = 15
    gamma: float = 0.99
    lam: float = 0.95
    ent_coef: float = 3e-4
    target_ema: float = 0.98
    return_norm_low_percentile: float = 5.0
    return_norm_high_percentile: float = 95.0
    return_norm_momentum: float = 0.01
    ac_every: int = 1
    lr_wm: float = 3e-4
    lr_actor: float = 3e-4
    lr_critic: float = 3e-4
    adam_eps: float = 1e-5
    weight_decay: float = 0.0
    grad_clip: float = 10.0
    batch_size: int = 16
    batch_length: int = 32
    train_ratio: int = 32
    replay_capacity_frames: int = 250000
    pretrain_steps: int = 64
    total_env_steps: int = 400000
    log_interval: int = 10
    export_interval: int = 0
    lr_final_scale: float = 1.0
    save_snapshots: bool = False
    save_full_checkpoints: bool = False
    resume_from: str = ""
    optimizer_type: str = "adam"
    actor_mode: str = "reinforce"
    all_states_imagination: bool = True
    actor_warmup_updates: int = 0
    resume_wm_critic_only: bool = False
    slow_critic_reg: bool = False
    num_envs: int = 1
    vector_mode: str = "async"

    def __post_init__(self) -> None:
        device = str(self.device).lower()
        if device != "auto" and device != "cpu" and not device.startswith("cuda"):
            raise ValueError(f"device must be auto, cpu or cuda[:idx], got {self.device!r}")
        if not 0.0 <= float(self.randomize_fraction) <= 1.0:
            raise ValueError(f"randomize_fraction must be in [0, 1], got {self.randomize_fraction}")
        if not 0.0 < float(self.lap_complete_percent) <= 1.0:
            raise ValueError("lap_complete_percent must be in (0, 1]")
        if int(self.stall_min_step) < 0 or int(self.stall_no_reward_steps) < 1:
            raise ValueError("stall thresholds must be non-negative (no_reward_steps >= 1)")
        if int(self.track_repeat) < 1:
            raise ValueError(f"track_repeat must be >= 1, got {self.track_repeat}")
        if float(self.offtrack_penalty_coef) < 0.0:
            raise ValueError(
                f"offtrack_penalty_coef must be >= 0, got {self.offtrack_penalty_coef}"
            )
        if float(self.offtrack_exp_scale) < 0.0:
            raise ValueError(f"offtrack_exp_scale must be >= 0, got {self.offtrack_exp_scale}")
        if float(self.loiter_penalty) < 0.0:
            raise ValueError(f"loiter_penalty must be >= 0, got {self.loiter_penalty}")
        if int(self.loiter_window) < 2:
            raise ValueError(f"loiter_window must be >= 2, got {self.loiter_window}")
        if int(self.horizon) < 1:
            raise ValueError(f"horizon must be >= 1, got {self.horizon}")
        if not 0.0 <= float(self.gamma) <= 1.0:
            raise ValueError(f"gamma must be in [0, 1], got {self.gamma}")
        if not 0.0 <= float(self.lam) <= 1.0:
            raise ValueError(f"lambda must be in [0, 1], got {self.lam}")
        if float(self.ent_coef) < 0.0:
            raise ValueError("ent_coef must be >= 0")
        if not 0.0 <= float(self.target_ema) <= 1.0:
            raise ValueError(f"target_ema must be in [0, 1], got {self.target_ema}")
        low_p = float(self.return_norm_low_percentile)
        high_p = float(self.return_norm_high_percentile)
        if not (0.0 <= low_p < high_p <= 100.0):
            raise ValueError("return norm percentiles must satisfy 0 <= low < high <= 100")
        if not 0.0 < float(self.return_norm_momentum) <= 1.0:
            raise ValueError("return_norm_momentum must be in (0, 1]")
        if int(self.ac_every) < 1:
            raise ValueError("ac_every must be >= 1")
        for name in ("lr_wm", "lr_actor", "lr_critic", "adam_eps", "grad_clip"):
            if float(getattr(self, name)) <= 0.0:
                raise ValueError(f"{name} must be > 0")
        if float(self.weight_decay) < 0.0:
            raise ValueError("weight_decay must be >= 0")
        if int(self.batch_size) < 1:
            raise ValueError("batch_size must be >= 1")
        if int(self.batch_length) < 2:
            raise ValueError("batch_length must be >= 2 (needs at least one transition)")
        if int(self.train_ratio) < 1:
            raise ValueError("train_ratio must be >= 1")
        if int(self.replay_capacity_frames) < 1:
            raise ValueError("replay_capacity_frames must be >= 1")
        if int(self.pretrain_steps) < 0:
            raise ValueError("pretrain_steps must be >= 0")
        if int(self.total_env_steps) < int(self.model.action_repeat):
            raise ValueError("total_env_steps must be >= action_repeat")
        if int(self.log_interval) < 1:
            raise ValueError("log_interval must be >= 1")
        if int(self.export_interval) < 0:
            raise ValueError("export_interval must be >= 0")
        if str(self.actor_mode) not in ("reinforce", "dynamics"):
            raise ValueError(
                f"actor_mode must be 'reinforce' or 'dynamics', got {self.actor_mode!r}"
            )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> TrainConfig:
        if data is None:
            return cls()
        if not isinstance(data, Mapping):
            raise TypeError(f"TrainConfig.from_dict expects a mapping, got {type(data).__name__}")
        data = dict(data)
        model = ModelConfig.from_dict(data)
        model_keys = {f.name for f in fields(ModelConfig)}
        train_keys = {f.name for f in fields(cls)} - {"model"}
        allowed = model_keys | train_keys | {"lambda", "algorithm"}
        unknown = sorted(set(data.keys()) - allowed)
        if unknown:
            raise ValueError(f"Unknown config keys: {unknown}")
        if "algorithm" in data and str(data["algorithm"]) != "compact_r2dreamer":
            raise ValueError(f"Unsupported algorithm {data['algorithm']!r}")
        int_keys = {
            "seed",
            "stall_min_step",
            "stall_no_reward_steps",
            "track_repeat",
            "loiter_window",
            "loiter_min_step",
            "horizon",
            "ac_every",
            "batch_size",
            "batch_length",
            "train_ratio",
            "replay_capacity_frames",
            "pretrain_steps",
            "total_env_steps",
            "log_interval",
            "export_interval",
            "actor_warmup_updates",
            "num_envs",
        }
        float_keys = {
            "randomize_fraction",
            "lap_complete_percent",
            "stall_min_cum_reward",
            "offtrack_penalty_coef",
            "offtrack_exp_scale",
            "loiter_penalty",
            "loiter_min_disp",
            "gamma",
            "lam",
            "ent_coef",
            "target_ema",
            "return_norm_low_percentile",
            "return_norm_high_percentile",
            "return_norm_momentum",
            "lr_wm",
            "lr_actor",
            "lr_critic",
            "adam_eps",
            "weight_decay",
            "grad_clip",
            "lr_final_scale",
        }
        kwargs: dict[str, Any] = {}
        for key in train_keys:
            if key == "lam":
                if "lambda" in data:
                    kwargs["lam"] = float(data["lambda"])
                elif "lam" in data:
                    kwargs["lam"] = float(data["lam"])
            elif key in data:
                value = data[key]
                if key in int_keys:
                    kwargs[key] = int(value)
                elif key in float_keys:
                    kwargs[key] = float(value)
                elif key in (
                    "amp",
                    "stall_enabled",
                    "save_snapshots",
                    "save_full_checkpoints",
                    "all_states_imagination",
                    "resume_wm_critic_only",
                    "slow_critic_reg",
                ):
                    kwargs[key] = bool(value)
                else:
                    kwargs[key] = value
        return cls(model=model, **kwargs)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = self.model.to_dict()
        for f in fields(self):
            if f.name == "model":
                continue
            key = "lambda" if f.name == "lam" else f.name
            out[key] = getattr(self, f.name)
        return out


# ---------------------------------------------------------------------------
# Replay buffer
# ---------------------------------------------------------------------------


class EpisodeBuffer:
    """Storage for one episode using fixed-size chunks to limit slack memory."""

    def __init__(
        self,
        spatial_size: int,
        hud_dim: int = 7,
        action_dim: int = 3,
        chunk_size: int = 64,
    ) -> None:
        self.spatial_size = int(spatial_size)
        self.hud_dim = int(hud_dim)
        self.action_dim = int(action_dim)
        self.chunk_size = int(chunk_size)
        self._chunks: dict[str, list[np.ndarray]] = {
            "rgb": [],
            "hud": [],
            "action": [],
            "reward": [],
            "done": [],
        }
        self.length = 0
        self.meta: dict[str, Any] = {}
        self._finalized: dict[str, np.ndarray] | None = None

    def __len__(self) -> int:
        return self.length

    def _ensure_chunk(self) -> None:
        if self.length % self.chunk_size == 0:
            s = self.spatial_size
            cs = self.chunk_size
            self._chunks["rgb"].append(np.empty((cs, s, s, 3), dtype=np.uint8))
            self._chunks["hud"].append(np.empty((cs, self.hud_dim), dtype=np.float16))
            self._chunks["action"].append(np.empty((cs, self.action_dim), dtype=np.float32))
            self._chunks["reward"].append(np.empty((cs,), dtype=np.float32))
            self._chunks["done"].append(np.empty((cs,), dtype=bool))

    def append(
        self,
        rgb: np.ndarray,
        hud: np.ndarray,
        action: np.ndarray,
        reward: float,
        done: bool,
    ) -> None:
        self._finalized = None
        self._ensure_chunk()
        idx = self.length
        ci, off = divmod(idx, self.chunk_size)
        self._chunks["rgb"][ci][off] = rgb
        self._chunks["hud"][ci][off] = np.asarray(hud, dtype=np.float32).astype(np.float16)
        self._chunks["action"][ci][off] = action
        self._chunks["reward"][ci][off] = float(reward)
        self._chunks["done"][ci][off] = bool(done)
        self.length += 1

    def finalize(self) -> None:
        """Collapse chunks into exact-length contiguous arrays (frees slack)."""
        if self._finalized is not None:
            return
        empty_shapes = {
            "rgb": (0, self.spatial_size, self.spatial_size, 3),
            "hud": (0, self.hud_dim),
            "action": (0, self.action_dim),
            "reward": (0,),
            "done": (0,),
        }
        empty_dtypes = {
            "rgb": np.uint8,
            "hud": np.float16,
            "action": np.float32,
            "reward": np.float32,
            "done": bool,
        }
        final: dict[str, np.ndarray] = {}
        for key, chunks in self._chunks.items():
            parts: list[np.ndarray] = []
            remaining = self.length
            for ch in chunks:
                take = min(self.chunk_size, remaining)
                if take <= 0:
                    break
                parts.append(ch[:take])
                remaining -= take
            if parts:
                final[key] = np.concatenate(parts, axis=0)
            else:
                final[key] = np.empty(empty_shapes[key], dtype=empty_dtypes[key])
        self._finalized = final
        self._chunks = {"rgb": [], "hud": [], "action": [], "reward": [], "done": []}

    def get_range(self, key: str, start: int, length: int) -> np.ndarray:
        end = start + length
        if start < 0 or end > self.length:
            raise IndexError(
                f"Range [{start}, {end}) out of bounds for episode of length {self.length}"
            )
        if self._finalized is not None:
            return self._finalized[key][start:end]
        chunks = self._chunks[key]
        parts: list[np.ndarray] = []
        pos = start
        while pos < end:
            ci, off = divmod(pos, self.chunk_size)
            take = min(self.chunk_size - off, end - pos)
            parts.append(chunks[ci][off : off + take])
            pos += take
        return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)


class EpisodeReplayBuffer:
    """Episode-based circular replay buffer stored in system RAM.

    Each transition entry holds obs_t (uint8 RGB 64x64x3), HUD physical float16,
    env_action_t (3D mapped, float32), reward_t (float32) and done_t (bool).
    When an episode ends, a final observation-only entry with the terminal
    observation (zero action/reward, done False) is appended so a sampled
    sequence can include the terminal transition (obs_t --a_t--> reward r_t,
    done True, obs_{t+1}=terminal obs).

    Capacity semantics: ``capacity_transitions = max(1, capacity_frames //
    action_repeat)``. Completed episodes are evicted FIFO while total stored
    entries exceed capacity. The current in-progress episode is never evicted
    and joins the sampling pool once it has at least ``batch_length`` entries,
    so total stored entries can transiently exceed capacity by one episode.
    """

    def __init__(
        self,
        capacity_frames: int,
        action_repeat: int,
        spatial_size: int = 64,
        hud_dim: int = 7,
        action_dim: int = 3,
        chunk_size: int = 64,
    ) -> None:
        if int(capacity_frames) < 1:
            raise ValueError(f"capacity_frames must be >= 1, got {capacity_frames}")
        if int(action_repeat) < 1:
            raise ValueError(f"action_repeat must be >= 1, got {action_repeat}")
        self.capacity_frames = int(capacity_frames)
        self.action_repeat = int(action_repeat)
        self.capacity_transitions = max(1, self.capacity_frames // self.action_repeat)
        self.spatial_size = int(spatial_size)
        self.hud_dim = int(hud_dim)
        self.action_dim = int(action_dim)
        self.chunk_size = int(chunk_size)
        self.completed: deque[EpisodeBuffer] = deque()
        self.current = self._new_episode()
        self.total_stored = 0
        self.completed_episodes = 0
        self.randomized_episodes = 0
        self.default_episodes = 0
        self.episode_summaries: deque[dict[str, Any]] = deque(maxlen=1000)

    def _new_episode(self) -> EpisodeBuffer:
        return EpisodeBuffer(
            spatial_size=self.spatial_size,
            hud_dim=self.hud_dim,
            action_dim=self.action_dim,
            chunk_size=self.chunk_size,
        )

    @property
    def next_episode_id(self) -> int:
        return self.completed_episodes

    def add_transition(
        self,
        rgb: np.ndarray,
        hud: np.ndarray,
        action: np.ndarray,
        reward: float,
        done: bool,
        meta: Mapping[str, Any] | None = None,
    ) -> None:
        if len(self.current) == 0 and meta is not None:
            self.current.meta = dict(meta)
        rgb_arr = np.asarray(rgb, dtype=np.uint8)
        expected = (self.spatial_size, self.spatial_size, 3)
        if rgb_arr.shape != expected:
            raise ValueError(f"Expected rgb shape {expected}, got {rgb_arr.shape}")
        hud_arr = np.asarray(hud, dtype=np.float32)
        if hud_arr.shape != (self.hud_dim,):
            raise ValueError(f"Expected hud shape {(self.hud_dim,)}, got {hud_arr.shape}")
        act_arr = np.asarray(action, dtype=np.float32)
        if act_arr.shape != (self.action_dim,):
            raise ValueError(f"Expected action shape {(self.action_dim,)}, got {act_arr.shape}")
        self.current.append(rgb_arr, hud_arr, act_arr, float(reward), bool(done))
        self.total_stored += 1

    def finish_episode(self, terminal_rgb: np.ndarray, terminal_hud: np.ndarray) -> dict[str, Any]:
        """Append the terminal observation entry, close the episode, evict FIFO."""
        if len(self.current) == 0:
            raise RuntimeError("Cannot finish an episode with no transitions")
        rgb_arr = np.asarray(terminal_rgb, dtype=np.uint8)
        expected = (self.spatial_size, self.spatial_size, 3)
        if rgb_arr.shape != expected:
            raise ValueError(f"Expected terminal rgb shape {expected}, got {rgb_arr.shape}")
        hud_arr = np.asarray(terminal_hud, dtype=np.float32)
        if hud_arr.shape != (self.hud_dim,):
            raise ValueError(f"Expected terminal hud shape {(self.hud_dim,)}, got {hud_arr.shape}")
        ep = self.current
        ep.append(
            rgb_arr,
            hud_arr,
            np.zeros(self.action_dim, dtype=np.float32),
            0.0,
            False,
        )
        self.total_stored += 1
        ep.finalize()
        rewards = ep.get_range("reward", 0, ep.length)
        meta = dict(ep.meta)
        meta.update(
            {
                "episode_id": int(self.completed_episodes),
                "length": int(ep.length),
                "transitions": int(ep.length - 1),
                "return": float(np.sum(rewards, dtype=np.float64)),
                "completed": True,
            }
        )
        ep.meta = meta
        self.completed.append(ep)
        self.completed_episodes += 1
        if bool(meta.get("randomized", False)):
            self.randomized_episodes += 1
        else:
            self.default_episodes += 1
        self.episode_summaries.append(dict(meta))
        self.current = self._new_episode()
        while self.total_stored > self.capacity_transitions and len(self.completed) > 0:
            evicted = self.completed.popleft()
            self.total_stored -= evicted.length
        return meta

    def add_completed_episode(
        self, ep: EpisodeBuffer, terminal_rgb: np.ndarray, terminal_hud: np.ndarray
    ) -> dict[str, Any]:
        """Finalize and ingest a completed episode buffer from a parallel env stream."""
        if len(ep) == 0:
            raise RuntimeError("Cannot finish an empty episode buffer")
        ep.append(
            np.asarray(terminal_rgb, dtype=np.uint8),
            np.asarray(terminal_hud, dtype=np.float32),
            np.zeros(self.action_dim, dtype=np.float32),
            0.0,
            False,
        )
        ep.finalize()
        rewards = ep.get_range("reward", 0, ep.length)
        meta = dict(ep.meta)
        meta.update(
            {
                "episode_id": int(self.completed_episodes),
                "length": int(ep.length),
                "transitions": int(ep.length - 1),
                "return": float(np.sum(rewards, dtype=np.float64)),
                "completed": True,
            }
        )
        ep.meta = meta
        self.completed.append(ep)
        self.total_stored += ep.length
        self.completed_episodes += 1
        if bool(meta.get("randomized", False)):
            self.randomized_episodes += 1
        else:
            self.default_episodes += 1
        self.episode_summaries.append(dict(meta))
        while self.total_stored > self.capacity_transitions and len(self.completed) > 0:
            evicted = self.completed.popleft()
            self.total_stored -= evicted.length
        return meta

    def _eligible_episodes(self, batch_length: int) -> list[EpisodeBuffer]:
        episodes = [ep for ep in self.completed if ep.length >= batch_length]
        if self.current.length >= batch_length:
            episodes.append(self.current)
        return episodes

    def can_sample(self, batch_length: int) -> bool:
        if int(batch_length) < 1:
            return False
        if self.current.length >= batch_length:
            return True
        return any(ep.length >= batch_length for ep in self.completed)

    def sample(
        self, batch_size: int, batch_length: int, rng: np.random.Generator
    ) -> dict[str, np.ndarray]:
        """Sample contiguous per-episode sequences without crossing episodes.

        Sequences are drawn uniformly over all valid (episode, start) pairs with
        replacement. Returns dict with ``rgb`` ``(B,T,S,S,3)`` uint8, ``hud``
        ``(B,T,7)`` float32 physical, ``actions`` ``(B,T,3)`` float32 (env
        action aligned with obs_t), ``rewards`` ``(B,T)`` float32, ``dones``
        ``(B,T)`` bool, ``episode_ids`` ``(B,)`` and ``starts`` ``(B,)``.
        """
        batch = int(batch_size)
        length = int(batch_length)
        if batch < 1 or length < 1:
            raise ValueError("batch_size and batch_length must be >= 1")
        episodes = self._eligible_episodes(length)
        if not episodes:
            raise ValueError(
                f"Replay buffer has no episode with >= {length} entries "
                f"(completed={self.completed_episodes}, current={self.current.length})"
            )
        counts = np.asarray([ep.length - length + 1 for ep in episodes], dtype=np.int64)
        cumulative = np.cumsum(counts)
        total = int(cumulative[-1])
        choices = rng.integers(0, total, size=batch)
        ep_indices = np.searchsorted(cumulative, choices, side="right")
        prev_cum = np.where(ep_indices > 0, cumulative[ep_indices - 1], 0)
        starts = (choices - prev_cum).astype(np.int64)
        s = self.spatial_size
        rgb_out = np.empty((batch, length, s, s, 3), dtype=np.uint8)
        hud_out = np.empty((batch, length, self.hud_dim), dtype=np.float32)
        act_out = np.empty((batch, length, self.action_dim), dtype=np.float32)
        rew_out = np.empty((batch, length), dtype=np.float32)
        done_out = np.empty((batch, length), dtype=bool)
        episode_ids = np.empty((batch,), dtype=np.int64)
        for i in range(batch):
            ep = episodes[int(ep_indices[i])]
            start = int(starts[i])
            rgb_out[i] = ep.get_range("rgb", start, length)
            hud_out[i] = ep.get_range("hud", start, length).astype(np.float32)
            act_out[i] = ep.get_range("action", start, length)
            rew_out[i] = ep.get_range("reward", start, length)
            done_out[i] = ep.get_range("done", start, length)
            episode_ids[i] = int(ep.meta.get("episode_id", -1))
        return {
            "rgb": rgb_out,
            "hud": hud_out,
            "actions": act_out,
            "rewards": rew_out,
            "dones": done_out,
            "episode_ids": episode_ids,
            "starts": starts,
        }

    def status(self) -> dict[str, int]:
        return {
            "completed_episodes": self.completed_episodes,
            "randomized_episodes": self.randomized_episodes,
            "default_episodes": self.default_episodes,
            "current_length": self.current.length,
            "stored_entries": self.total_stored,
            "capacity_transitions": self.capacity_transitions,
            "stored_completed_episodes": len(self.completed),
        }


# ---------------------------------------------------------------------------
# Mixed palette environment
# ---------------------------------------------------------------------------


class MixedTrainingEnv:
    """Episode-level randomized/default palette mix over two training envs.

    The wrapper chooses the palette family once per episode with probability
    ``randomize_fraction`` (randomized env instance with
    ``domain_randomize=True``, reset with ``options={"randomize": True}``),
    otherwise uses the ``domain_randomize=False`` default-palette instance.
    Only the active instance is stepped. Both instances include action mapping,
    action repeat and the training-only stall termination wrapper. Episode
    reset seeds increase monotonically so each randomized episode gets a fresh
    palette and track.
    """

    def __init__(
        self,
        action_mode: str = "2d_split",
        action_repeat: int = 2,
        randomize_fraction: float = 0.8,
        lap_complete_percent: float = 0.95,
        stall_enabled: bool = True,
        stall_min_step: int = 50,
        stall_no_reward_steps: int = 100,
        stall_min_cum_reward: float = -25.0,
        track_repeat: int = 1,
        offtrack_penalty_coef: float = 0.0,
        offtrack_exp_scale: float = 0.25,
        loiter_penalty: float = 0.0,
        loiter_window: int = 30,
        loiter_min_disp: float = 12.0,
        loiter_min_step: int = 40,
    ) -> None:
        if not 0.0 <= float(randomize_fraction) <= 1.0:
            raise ValueError(f"randomize_fraction must be in [0, 1], got {randomize_fraction}")
        self.randomize_fraction = float(randomize_fraction)
        self.track_repeat = max(1, int(track_repeat))
        common: dict[str, Any] = {
            "action_mode": action_mode,
            "action_repeat": action_repeat,
            "lap_complete_percent": lap_complete_percent,
            "stall_enabled": stall_enabled,
            "stall_min_step": stall_min_step,
            "stall_no_reward_steps": stall_no_reward_steps,
            "stall_min_cum_reward": stall_min_cum_reward,
            "offtrack_penalty_coef": offtrack_penalty_coef,
            "offtrack_exp_scale": offtrack_exp_scale,
            "loiter_penalty": loiter_penalty,
            "loiter_window": loiter_window,
            "loiter_min_disp": loiter_min_disp,
            "loiter_min_step": loiter_min_step,
        }
        self.env_random = make_training_env(domain_randomize=True, **common)
        self.env_default = make_training_env(domain_randomize=False, **common)
        self.action_space = self.env_random.action_space
        self.active_env = self.env_random
        self.active_randomized = False
        self.episode_counter = 0

    def reset(
        self, rng: np.random.Generator, seed: int
    ) -> tuple[np.ndarray, dict[str, Any], bool]:
        if self.randomize_fraction <= 0.0:
            use_random = False
        elif self.randomize_fraction >= 1.0:
            use_random = True
        else:
            use_random = bool(rng.random() < self.randomize_fraction)
        env = self.env_random if use_random else self.env_default
        env_seed = int(seed) + (int(self.episode_counter) // self.track_repeat)
        self.episode_counter += 1
        obs, info = reset_training_env(env, seed=env_seed, randomize=use_random)
        self.active_env = env
        self.active_randomized = use_random
        return obs, info, use_random

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        return self.active_env.step(action)

    def close(self) -> None:
        self.env_random.close()
        self.env_default.close()


# ---------------------------------------------------------------------------
# Return normalizer and actor-critic imagination
# ---------------------------------------------------------------------------


class ReturnNormalizer:
    """Running percentile estimate (EMA of batch quantiles) of lambda-returns.

    On each update the batch 5th/95th percentiles (configurable) are computed and
    blended into the running estimates with ``momentum`` (initialized from the
    first batch). Actor-loss returns are normalized as
    ``(G - low) / max(1.0, high - low)`` (DreamerV3/R2-Dreamer scaling, avoiding
    exploding gradients when early returns have a tiny spread).
    """

    def __init__(
        self,
        low_percentile: float = 5.0,
        high_percentile: float = 95.0,
        momentum: float = 0.01,
        eps: float = 1e-8,
    ) -> None:
        if not (0.0 <= float(low_percentile) < float(high_percentile) <= 100.0):
            raise ValueError("percentiles must satisfy 0 <= low < high <= 100")
        if not 0.0 < float(momentum) <= 1.0:
            raise ValueError("momentum must be in (0, 1]")
        if float(eps) <= 0.0:
            raise ValueError("eps must be > 0")
        self.low_percentile = float(low_percentile)
        self.high_percentile = float(high_percentile)
        self.momentum = float(momentum)
        self.eps = float(eps)
        self.low: float | None = None
        self.high: float | None = None

    @property
    def initialized(self) -> bool:
        return self.low is not None and self.high is not None

    def update(self, returns: torch.Tensor) -> None:
        flat = returns.detach().float().reshape(-1)
        if flat.numel() == 0:
            raise ValueError("returns must not be empty")
        q = torch.tensor(
            [self.low_percentile / 100.0, self.high_percentile / 100.0],
            device=flat.device,
            dtype=flat.dtype,
        )
        quantiles = torch.quantile(flat, q)
        lo = float(quantiles[0].item())
        hi = float(quantiles[1].item())
        if not (math.isfinite(lo) and math.isfinite(hi)):
            raise RuntimeError(f"Non-finite return quantiles: low={lo}, high={hi}")
        if not self.initialized:
            self.low = lo
            self.high = hi
        else:
            assert self.low is not None and self.high is not None
            self.low = (1.0 - self.momentum) * self.low + self.momentum * lo
            self.high = (1.0 - self.momentum) * self.high + self.momentum * hi

    def normalize(self, returns: torch.Tensor) -> torch.Tensor:
        if not self.initialized:
            raise RuntimeError("ReturnNormalizer.update must be called before normalize")
        assert self.low is not None and self.high is not None
        low = torch.as_tensor(self.low, device=returns.device, dtype=torch.float32)
        high = torch.as_tensor(self.high, device=returns.device, dtype=torch.float32)
        scale = torch.clamp(high - low, min=1.0)
        return (returns.float() - low) / scale


def imagination_discount_weights(conts: torch.Tensor, gamma: float) -> torch.Tensor:
    """Detached cumulative discount weights along the imagination horizon.

    ``weights[:, 0] = 1`` and ``weights[:, k] = prod_{j=0..k-1} (gamma * conts[:, j])``.
    """
    if conts.ndim != 2:
        raise ValueError(f"conts must have shape (batch, horizon), got {tuple(conts.shape)}")
    if not 0.0 <= float(gamma) <= 1.0:
        raise ValueError(f"gamma must be in [0, 1], got {gamma}")
    weights = torch.ones_like(conts.float())
    if conts.shape[1] > 1:
        step = float(gamma) * conts[:, :-1].float().detach()
        weights[:, 1:] = torch.cumprod(step, dim=1)
    return weights.detach()


def compute_actor_critic_losses(
    world_model: WorldModel,
    actor: Actor,
    critic: Critic,
    target_critic: Critic,
    start_state: RSSMState,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    return_normalizer: ReturnNormalizer | None = None,
    generator: torch.Generator | None = None,
) -> dict[str, Any]:
    """Unroll latent imagination (H steps) and return actor/critic losses.

    World-model and target-critic parameters are temporarily frozen
    (``requires_grad=False``, restored in ``finally``) so gradients flow through
    the prior transition, reward/continue heads, differentiable action mapping
    and target-critic bootstrap values to the actor, but never into world-model
    or target-critic parameters. Starting posterior state is detached. Online
    critic inputs are detached features, so critic gradients touch only critic
    parameters.

    Lambda-returns (differentiable through imagined rewards, continuations and
    target-critic value predictions, with frozen target-critic weights)::

        G_H = V_target(s_H)
        G_k = r_k + gamma * c_k * ((1 - lambda) * V_target(s_{k+1}) + lambda * G_{k+1})

    Cumulative detached discount weights are
    ``weights[:, 0] = 1`` and ``weights[:, k] = prod_{j=0..k-1}(gamma * c_j)``.
    Both actor and critic losses weight the horizon with these weights using
    ``(weights * ...).mean()``.

    Actor loss = ``-(weights * normalized_returns).mean()
    - ent_coef * (weights * entropy).mean()``.
    Critic loss = weighted mean of twohot symlog cross-entropy between online
    critic logits at ``s_k`` and detached lambda-returns. The target critic is
    not updated here.
    """
    if return_normalizer is None:
        return_normalizer = ReturnNormalizer(
            train_cfg.return_norm_low_percentile,
            train_cfg.return_norm_high_percentile,
            train_cfg.return_norm_momentum,
        )
    previous_flags = [p.requires_grad for p in world_model.parameters()]
    previous_target_flags = [p.requires_grad for p in target_critic.parameters()]
    for param in world_model.parameters():
        param.requires_grad_(False)
    for param in target_critic.parameters():
        param.requires_grad_(False)
    try:
        state = RSSMState(start_state.deter.detach(), start_state.stoch.detach())
        horizon = int(train_cfg.horizon)
        if str(train_cfg.actor_mode) == "reinforce":
            feat_list: list[torch.Tensor] = []
            raw_act_list: list[torch.Tensor] = []
            rewards: list[torch.Tensor] = []
            conts: list[torch.Tensor] = []
            target_values: list[torch.Tensor] = []
            with torch.no_grad():
                for _ in range(horizon):
                    features_k = state.features().detach()
                    mean_k, log_std_k = actor.forward(features_k)
                    loc_k = torch.tanh(mean_k)
                    std_k = torch.exp(log_std_k)
                    noise_k = torch.randn(
                        loc_k.shape,
                        generator=generator,
                        device=loc_k.device,
                        dtype=loc_k.dtype,
                    )
                    raw_action_k = (loc_k + std_k * noise_k).detach()
                    action_k = raw_action_k.clamp(-1.0, 1.0)
                    target_value_k = twohot_expect(
                        target_critic(features_k),
                        bins=model_cfg.critic_bins,
                        symlog_min=model_cfg.symlog_min,
                        symlog_max=model_cfg.symlog_max,
                    )
                    env_action_k = map_policy_action_torch(action_k, model_cfg.action_mode)
                    next_state, _prior_probs = world_model.rssm.img_step(
                        state, env_action_k, generator=generator
                    )
                    next_features = next_state.features()
                    reward_k = twohot_expect(
                        world_model.reward_head(next_features),
                        bins=model_cfg.reward_bins,
                        symlog_min=model_cfg.symlog_min,
                        symlog_max=model_cfg.symlog_max,
                    )
                    cont_k = torch.sigmoid(world_model.continue_head(next_features))
                    feat_list.append(features_k)
                    raw_act_list.append(raw_action_k)
                    rewards.append(reward_k)
                    conts.append(cont_k)
                    target_values.append(target_value_k)
                    state = RSSMState(next_state.deter.detach(), next_state.stoch.detach())
                bootstrap = twohot_expect(
                    target_critic(state.features()),
                    bins=model_cfg.critic_bins,
                    symlog_min=model_cfg.symlog_min,
                    symlog_max=model_cfg.symlog_max,
                )
                target_values.append(bootstrap)
                target_values_detached = torch.stack(target_values, dim=1)
                rewards_t = torch.stack(rewards, dim=1)
                conts_t = torch.stack(conts, dim=1)
                weights = imagination_discount_weights(conts_t, float(train_cfg.gamma))
                running = target_values_detached[:, horizon]
                return_list: list[torch.Tensor] = []
                for k in range(horizon - 1, -1, -1):
                    running = rewards_t[:, k] + float(train_cfg.gamma) * conts_t[:, k] * (
                        (1.0 - float(train_cfg.lam)) * target_values_detached[:, k + 1]
                        + float(train_cfg.lam) * running
                    )
                    return_list.append(running)
                returns_detached = torch.stack(return_list[::-1], dim=1)
                return_normalizer.update(returns_detached)
                assert return_normalizer.low is not None and return_normalizer.high is not None
                scale = max(1.0, float(return_normalizer.high - return_normalizer.low))
                normalized_returns = return_normalizer.normalize(returns_detached)
                features_t = torch.stack(feat_list, dim=1)
                raw_actions_t = torch.stack(raw_act_list, dim=1)

            online_logits_t = critic(features_t)
            with torch.no_grad():
                online_values = twohot_expect(
                    online_logits_t.detach(),
                    bins=model_cfg.critic_bins,
                    symlog_min=model_cfg.symlog_min,
                    symlog_max=model_cfg.symlog_max,
                )
                adv = (returns_detached - online_values) / scale
                adv = adv - adv.mean()

            mean_all, log_std_all = actor.forward(features_t)
            dist_all = torch.distributions.Normal(torch.tanh(mean_all), torch.exp(log_std_all))
            log_prob_all = dist_all.log_prob(raw_actions_t).sum(dim=-1)
            true_ent = dist_all.entropy().sum(dim=-1)
            entropy_mean = true_ent.mean()
            weighted_entropy = (weights * true_ent).mean()
            actor_loss = -(weights * adv * log_prob_all).mean() - float(
                train_cfg.ent_coef
            ) * weighted_entropy

            critic_ce = twohot_cross_entropy(
                online_logits_t,
                returns_detached,
                bins=model_cfg.critic_bins,
                symlog_min=model_cfg.symlog_min,
                symlog_max=model_cfg.symlog_max,
                unimix=model_cfg.twohot_unimix,
            )
            if bool(train_cfg.slow_critic_reg):
                critic_reg = twohot_cross_entropy(
                    online_logits_t,
                    target_values_detached[:, :-1],
                    bins=model_cfg.critic_bins,
                    symlog_min=model_cfg.symlog_min,
                    symlog_max=model_cfg.symlog_max,
                    unimix=model_cfg.twohot_unimix,
                )
                critic_loss = (weights * (critic_ce + critic_reg)).mean()
            else:
                critic_loss = (weights * critic_ce).mean()
            log_prob_t = log_prob_all.detach()
            returns = returns_detached
            target_values_t = target_values_detached
        else:
            log_probs: list[torch.Tensor] = []
            entropies: list[torch.Tensor] = []
            rewards = []
            conts = []
            online_logits: list[torch.Tensor] = []
            target_values = []
            for _ in range(horizon):
                features = state.features()
                dist = actor.distribution(features)
                action = dist.rsample(generator=generator)
                log_prob = dist.log_prob(action)
                entropy = dist.entropy()
                detached_features = features.detach()
                online_logits_k = critic(detached_features)
                # Keep features attached so bootstrapped target values deliver
                # gradients through RSSM.img_step and actor.rsample to the actor.
                target_value_k = twohot_expect(
                    target_critic(features),
                    bins=model_cfg.critic_bins,
                    symlog_min=model_cfg.symlog_min,
                    symlog_max=model_cfg.symlog_max,
                )
                env_action = map_policy_action_torch(action, model_cfg.action_mode)
                next_state, _prior_probs = world_model.rssm.img_step(
                    state, env_action, generator=generator
                )
                next_features = next_state.features()
                reward_k = twohot_expect(
                    world_model.reward_head(next_features),
                    bins=model_cfg.reward_bins,
                    symlog_min=model_cfg.symlog_min,
                    symlog_max=model_cfg.symlog_max,
                )
                cont_k = torch.sigmoid(world_model.continue_head(next_features))
                log_probs.append(log_prob)
                entropies.append(entropy)
                rewards.append(reward_k)
                conts.append(cont_k)
                online_logits.append(online_logits_k)
                target_values.append(target_value_k)
                state = next_state
            final_features = state.features()
            bootstrap = twohot_expect(
                target_critic(final_features),
                bins=model_cfg.critic_bins,
                symlog_min=model_cfg.symlog_min,
                symlog_max=model_cfg.symlog_max,
            )
            target_values.append(bootstrap)
            target_values_t = torch.stack(target_values, dim=1)
            rewards_t = torch.stack(rewards, dim=1)
            conts_t = torch.stack(conts, dim=1)
            weights = imagination_discount_weights(conts_t, float(train_cfg.gamma))
            running = target_values_t[:, horizon]
            return_list = []
            for k in range(horizon - 1, -1, -1):
                running = rewards_t[:, k] + float(train_cfg.gamma) * conts_t[:, k] * (
                    (1.0 - float(train_cfg.lam)) * target_values_t[:, k + 1]
                    + float(train_cfg.lam) * running
                )
                return_list.append(running)
            returns = torch.stack(return_list[::-1], dim=1)
            returns_detached = returns.detach()
            target_values_detached = target_values_t.detach()
            return_normalizer.update(returns_detached)
            normalized_returns = return_normalizer.normalize(returns)
            entropies_t = torch.stack(entropies, dim=1)
            entropy_mean = entropies_t.mean()
            weighted_entropy = (weights * entropies_t).mean()
            actor_loss = -(weights * normalized_returns).mean() - float(
                train_cfg.ent_coef
            ) * weighted_entropy
            online_logits_t = torch.stack(online_logits, dim=1)
            critic_ce = twohot_cross_entropy(
                online_logits_t,
                returns_detached,
                bins=model_cfg.critic_bins,
                symlog_min=model_cfg.symlog_min,
                symlog_max=model_cfg.symlog_max,
                unimix=model_cfg.twohot_unimix,
            )
            if bool(train_cfg.slow_critic_reg):
                critic_reg = twohot_cross_entropy(
                    online_logits_t,
                    target_values_detached[:, :-1],
                    bins=model_cfg.critic_bins,
                    symlog_min=model_cfg.symlog_min,
                    symlog_max=model_cfg.symlog_max,
                    unimix=model_cfg.twohot_unimix,
                )
                critic_loss = (weights * (critic_ce + critic_reg)).mean()
            else:
                critic_loss = (weights * critic_ce).mean()
            log_prob_t = torch.stack(log_probs, dim=1).detach()
        assert return_normalizer.low is not None and return_normalizer.high is not None
        stats = {
            "entropy": float(entropy_mean.detach().item()),
            "actor_log_prob": float(log_prob_t.mean().item()),
            "imagined_reward_mean": float(rewards_t.detach().mean().item()),
            "imagined_continue_mean": float(conts_t.detach().mean().item()),
            "imagined_return_mean": float(returns_detached.mean().item()),
            "target_value_mean": float(target_values_detached.mean().item()),
            "return_norm_low": float(return_normalizer.low),
            "return_norm_high": float(return_normalizer.high),
        }
        return {
            "actor_loss": actor_loss,
            "critic_loss": critic_loss,
            "returns": returns_detached,
            "target_values": target_values_detached,
            "rewards": rewards_t.detach(),
            "conts": conts_t.detach(),
            "weights": weights,
            "online_logits": online_logits_t.detach(),
            "normalized_returns": normalized_returns.detach(),
            "stats": stats,
            "return_normalizer": return_normalizer,
        }
    finally:
        for param, flag in zip(world_model.parameters(), previous_flags, strict=True):
            param.requires_grad_(flag)
        for param, flag in zip(target_critic.parameters(), previous_target_flags, strict=True):
            param.requires_grad_(flag)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def seed_everything(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed) % (2**32))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def resolve_device(device: str) -> torch.device:
    name = str(device).lower()
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cpu":
        return torch.device("cpu")
    if name.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"Device {device!r} requested but CUDA is not available")
        try:
            resolved = torch.device(name)
        except RuntimeError as exc:
            raise ValueError(f"Invalid CUDA device {device!r}: {exc}") from exc
        return resolved
    raise ValueError(f"Unsupported device {device!r}")


def make_torch_generator(device: torch.device, seed: int) -> torch.Generator:
    generator = torch.Generator(device="cuda" if device.type == "cuda" else "cpu")
    generator.manual_seed(int(seed))
    return generator


def peak_vram_mib(device: torch.device) -> tuple[float, float]:
    if device.type != "cuda":
        return 0.0, 0.0
    allocated = torch.cuda.max_memory_allocated(device) / (1024.0**2)
    reserved = torch.cuda.max_memory_reserved(device) / (1024.0**2)
    return round(float(allocated), 2), round(float(reserved), 2)


def _check_finite_tensor(name: str, value: torch.Tensor) -> float:
    tensor = value.detach()
    if tensor.numel() != 1:
        raise ValueError(f"Loss {name} must be scalar, got shape {tuple(tensor.shape)}")
    if not bool(torch.isfinite(tensor).all().item()):
        raise RuntimeError(f"Non-finite loss detected: {name}={tensor.item()}")
    return float(tensor.item())


def _check_finite_float(name: str, value: float) -> float:
    v = float(value)
    if not math.isfinite(v):
        raise RuntimeError(f"Non-finite metric detected: {name}={v}")
    return v


def _assert_json_finite(row: Mapping[str, Any]) -> None:
    for key, value in row.items():
        if isinstance(value, bool) or isinstance(value, str) or value is None:
            continue
        if isinstance(value, (int, float)):
            if not math.isfinite(float(value)):
                raise RuntimeError(f"Non-finite metric detected before logging: {key}={value}")


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


def _make_optimizer(
    optimizer_type: str,
    params: Any,
    lr: float,
    eps: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    name = str(optimizer_type).lower().strip()
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, eps=eps, weight_decay=weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, eps=eps, weight_decay=weight_decay)
    if name == "radam":
        return torch.optim.RAdam(params, lr=lr, eps=eps, weight_decay=weight_decay)
    if name == "nadam":
        return torch.optim.NAdam(params, lr=lr, eps=eps, weight_decay=weight_decay)
    if name == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr, eps=eps, weight_decay=weight_decay)
    raise ValueError(
        f"Unsupported optimizer_type {optimizer_type!r}; "
        "expected one of ('adam', 'adamw', 'radam', 'nadam', 'rmsprop')"
    )


class R2DreamerTrainer:
    """Owns models, optimizers, replay buffer, env mix and the training loop."""

    def __init__(self, config: TrainConfig, run_dir: str | Path) -> None:
        self.cfg = config
        self.model_cfg = config.model
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.device = resolve_device(config.device)
        seed_everything(config.seed)

        self.extractor = FeatureExtractor(self.model_cfg.spatial_size)
        self.world_model = WorldModel(self.model_cfg).to(self.device)
        self.actor = Actor(self.model_cfg).to(self.device)
        self.critic = Critic(self.model_cfg).to(self.device)
        self.target_critic = copy.deepcopy(self.critic).to(self.device)
        for param in self.target_critic.parameters():
            param.requires_grad_(False)
        self.target_critic.eval()

        self.opt_wm = _make_optimizer(
            config.optimizer_type,
            self.world_model.parameters(),
            lr=float(config.lr_wm),
            eps=float(config.adam_eps),
            weight_decay=float(config.weight_decay),
        )
        self.opt_actor = _make_optimizer(
            config.optimizer_type,
            self.actor.parameters(),
            lr=float(config.lr_actor),
            eps=float(config.adam_eps),
            weight_decay=float(config.weight_decay),
        )
        self.opt_critic = _make_optimizer(
            config.optimizer_type,
            self.critic.parameters(),
            lr=float(config.lr_critic),
            eps=float(config.adam_eps),
            weight_decay=float(config.weight_decay),
        )

        self.use_amp = bool(config.amp) and self.device.type == "cuda"
        if self.use_amp:
            self.amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            self.amp_dtype = torch.float32
        self.amp_enabled = self.use_amp
        use_fp16_scaler = self.amp_enabled and self.amp_dtype == torch.float16
        self.scaler_wm = torch.amp.GradScaler("cuda", enabled=use_fp16_scaler)
        self.scaler_actor = torch.amp.GradScaler("cuda", enabled=use_fp16_scaler)
        self.scaler_critic = torch.amp.GradScaler("cuda", enabled=use_fp16_scaler)

        self.buffer = EpisodeReplayBuffer(
            capacity_frames=config.replay_capacity_frames,
            action_repeat=self.model_cfg.action_repeat,
            spatial_size=self.model_cfg.spatial_size,
            hud_dim=self.model_cfg.hud_dim,
            action_dim=self.model_cfg.env_action_dim,
        )
        self.env_mix = MixedTrainingEnv(
            action_mode=self.model_cfg.action_mode,
            action_repeat=self.model_cfg.action_repeat,
            randomize_fraction=config.randomize_fraction,
            lap_complete_percent=config.lap_complete_percent,
            stall_enabled=config.stall_enabled,
            stall_min_step=config.stall_min_step,
            stall_no_reward_steps=config.stall_no_reward_steps,
            stall_min_cum_reward=config.stall_min_cum_reward,
            track_repeat=config.track_repeat,
            offtrack_penalty_coef=config.offtrack_penalty_coef,
            offtrack_exp_scale=config.offtrack_exp_scale,
            loiter_penalty=config.loiter_penalty,
            loiter_window=config.loiter_window,
            loiter_min_disp=config.loiter_min_disp,
            loiter_min_step=config.loiter_min_step,
        )
        self.vec_envs = None
        if int(config.num_envs) > 1:
            self.vec_envs = make_training_vec_env(
                num_envs=int(config.num_envs),
                randomize_fraction=config.randomize_fraction,
                vector_mode=str(config.vector_mode),
                action_mode=self.model_cfg.action_mode,
                action_repeat=self.model_cfg.action_repeat,
                lap_complete_percent=config.lap_complete_percent,
                stall_enabled=config.stall_enabled,
                stall_min_step=config.stall_min_step,
                stall_no_reward_steps=config.stall_no_reward_steps,
                stall_min_cum_reward=config.stall_min_cum_reward,
                track_repeat=config.track_repeat,
                offtrack_penalty_coef=config.offtrack_penalty_coef,
                offtrack_exp_scale=config.offtrack_exp_scale,
                loiter_penalty=config.loiter_penalty,
                loiter_window=config.loiter_window,
                loiter_min_disp=config.loiter_min_disp,
                loiter_min_step=config.loiter_min_step,
            )

        self.palette_rng = np.random.default_rng(int(config.seed) + 101)
        self.replay_rng = np.random.default_rng(int(config.seed) + 202)
        self.torch_gen = make_torch_generator(self.device, int(config.seed) + 303)
        self.return_normalizer = ReturnNormalizer(
            config.return_norm_low_percentile,
            config.return_norm_high_percentile,
            config.return_norm_momentum,
        )
        self.pretrain_steps = max(int(config.pretrain_steps), int(config.batch_length))
        self._cached_ac_stats: dict[str, float] = dict(EMPTY_AC_STATS)
        self._closed = False

    # -- helpers ------------------------------------------------------------

    def autocast(self) -> torch.autocast:
        device_type = "cuda" if self.amp_enabled else self.device.type
        dtype = self.amp_dtype if self.amp_enabled else torch.float32
        return torch.autocast(device_type=device_type, dtype=dtype, enabled=self.amp_enabled)

    def param_counts(self) -> dict[str, int]:
        wm = self.world_model
        params = {
            "encoder": count_parameters(wm.encoder),
            "rssm": count_parameters(wm.rssm),
            "reward_head": count_parameters(wm.reward_head),
            "continue_head": count_parameters(wm.continue_head),
            "posterior_projector": count_parameters(wm.posterior_projector),
            "world_model": count_parameters(wm),
            "actor": count_parameters(self.actor),
            "critic": count_parameters(self.critic),
            "target_critic": count_parameters(self.target_critic),
            "training_total": (
                count_parameters(wm)
                + count_parameters(self.actor)
                + count_parameters(self.critic)
                + count_parameters(self.target_critic)
            ),
            "inference": (
                count_parameters(wm.encoder)
                + count_parameters(wm.rssm)
                + count_parameters(self.actor)
            ),
        }
        return params

    def _select_action(
        self, obs: np.ndarray, state: RSSMState, prev_action: torch.Tensor
    ) -> tuple[np.ndarray, RSSMState, np.ndarray, np.ndarray]:
        spatial_np = self.extractor.extract_spatial(obs)
        hud_np = self.extractor.extract_hud(obs)
        rgb_np = self.extractor.resize_rgb_uint8(obs)
        with torch.no_grad():
            spatial_t = torch.from_numpy(spatial_np).unsqueeze(0).to(self.device)
            hud_t = torch.from_numpy(hud_np).unsqueeze(0).to(self.device)
            embed = self.world_model.encoder(spatial_t, hud_t)["embed"]
            state, _, _ = self.world_model.rssm.obs_step(
                state,
                prev_action,
                embed,
                deterministic=False,
                generator=self.torch_gen,
            )
            if str(self.cfg.actor_mode) == "reinforce":
                mean_t, log_std_t = self.actor.forward(state.features())
                loc_t = torch.tanh(mean_t)
                std_t = torch.exp(log_std_t)
                noise_t = torch.randn(
                    loc_t.shape,
                    generator=self.torch_gen,
                    device=loc_t.device,
                    dtype=loc_t.dtype,
                )
                policy_action_t = (loc_t + std_t * noise_t).clamp(-1.0, 1.0)
            else:
                dist = self.actor.distribution(state.features())
                policy_action_t = dist.rsample(generator=self.torch_gen)
        policy_action = policy_action_t.squeeze(0).detach().cpu().numpy().astype(np.float32)
        return policy_action, state.detach(), rgb_np, hud_np

    def _select_actions_batch(
        self, obs_batch: np.ndarray, state: RSSMState, prev_action: torch.Tensor
    ) -> tuple[np.ndarray, RSSMState, np.ndarray, np.ndarray]:
        spatial_np, hud_np = self.extractor.extract_batch(obs_batch)
        rgb_np = np.stack(
            [self.extractor.resize_rgb_uint8(obs_batch[i]) for i in range(obs_batch.shape[0])],
            axis=0,
        )
        with torch.no_grad():
            spatial_t = torch.from_numpy(np.ascontiguousarray(spatial_np)).to(self.device)
            hud_t = torch.from_numpy(np.ascontiguousarray(hud_np)).to(self.device)
            embed = self.world_model.encoder(spatial_t, hud_t)["embed"]
            state, _, _ = self.world_model.rssm.obs_step(
                state,
                prev_action,
                embed,
                deterministic=False,
                generator=self.torch_gen,
            )
            if str(self.cfg.actor_mode) == "reinforce":
                mean_t, log_std_t = self.actor.forward(state.features())
                loc_t = torch.tanh(mean_t)
                std_t = torch.exp(log_std_t)
                noise_t = torch.randn(
                    loc_t.shape,
                    generator=self.torch_gen,
                    device=loc_t.device,
                    dtype=loc_t.dtype,
                )
                policy_action_t = (loc_t + std_t * noise_t).clamp(-1.0, 1.0)
            else:
                dist = self.actor.distribution(state.features())
                policy_action_t = dist.rsample(generator=self.torch_gen)
        policy_actions = policy_action_t.detach().cpu().numpy().astype(np.float32)
        return policy_actions, state.detach(), rgb_np, hud_np

    def _assert_no_grads(self, module: torch.nn.Module, label: str, context: str) -> None:
        for name, param in module.named_parameters():
            if param.grad is not None:
                raise RuntimeError(f"Unexpected gradient on {label} parameter {name!r} {context}")

    def _backward_step(
        self,
        loss: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        scaler: torch.amp.GradScaler,
        params: list[torch.nn.Parameter],
        name: str,
    ) -> float:
        loss_value = _check_finite_tensor(f"{name}_loss", loss)
        optimizer.zero_grad(set_to_none=True)
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                params, float(self.cfg.grad_clip), error_if_nonfinite=True
            )
            _check_finite_tensor(f"{name}_grad_norm", grad_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                params, float(self.cfg.grad_clip), error_if_nonfinite=True
            )
            _check_finite_tensor(f"{name}_grad_norm", grad_norm)
            optimizer.step()
        grad_norm_value = float(grad_norm.detach().item())
        if not math.isfinite(grad_norm_value):
            raise RuntimeError(f"Non-finite grad norm for {name}: {grad_norm_value}")
        optimizer.zero_grad(set_to_none=True)
        _ = loss_value
        return grad_norm_value

    @torch.no_grad()
    def _update_target_critic(self) -> None:
        decay = float(self.cfg.target_ema)
        for target_param, param in zip(
            self.target_critic.parameters(), self.critic.parameters(), strict=True
        ):
            target_param.mul_(decay).add_(param.detach(), alpha=1.0 - decay)

    # -- updates ------------------------------------------------------------

    def _ac_update(self, start_state: RSSMState, update_index: int = 10**9) -> dict[str, float]:
        cfg = self.cfg
        model_cfg = self.model_cfg
        self.actor.train()
        self.critic.train()
        self.opt_actor.zero_grad(set_to_none=True)
        self.opt_critic.zero_grad(set_to_none=True)
        with self.autocast():
            ac = compute_actor_critic_losses(
                self.world_model,
                self.actor,
                self.critic,
                self.target_critic,
                start_state,
                model_cfg,
                cfg,
                self.return_normalizer,
                generator=self.torch_gen,
            )
        actor_loss_value = _check_finite_tensor("actor_loss", ac["actor_loss"])
        critic_loss_value = _check_finite_tensor("critic_loss", ac["critic_loss"])
        stats: dict[str, float] = {}
        for key, value in ac["stats"].items():
            stats[key] = _check_finite_float(f"ac_{key}", value)

        if update_index > int(cfg.actor_warmup_updates):
            grad_actor = self._backward_step(
                ac["actor_loss"],
                self.opt_actor,
                self.scaler_actor,
                list(self.actor.parameters()),
                "actor",
            )
        else:
            grad_actor = 0.0
        self._assert_no_grads(self.world_model, "world_model", "after actor backward")
        self._assert_no_grads(self.critic, "critic", "after actor backward")
        self._assert_no_grads(
            self.target_critic, "target_critic", "after actor backward"
        )
        grad_critic = self._backward_step(
            ac["critic_loss"],
            self.opt_critic,
            self.scaler_critic,
            list(self.critic.parameters()),
            "critic",
        )
        self._assert_no_grads(self.world_model, "world_model", "after critic backward")
        self._assert_no_grads(self.actor, "actor", "after critic backward")
        self._assert_no_grads(
            self.target_critic, "target_critic", "after critic backward"
        )
        self._update_target_critic()

        stats["actor_loss"] = actor_loss_value
        stats["critic_loss"] = critic_loss_value
        stats["grad_norm_actor"] = grad_actor
        stats["grad_norm_critic"] = grad_critic
        stats["ac_ran"] = 1.0
        self._cached_ac_stats.update(stats)
        return stats

    def _train_update(self, update_index: int) -> dict[str, float]:
        cfg = self.cfg
        model_cfg = self.model_cfg
        batch_size = int(cfg.batch_size)
        batch_length = int(cfg.batch_length)
        batch = self.buffer.sample(batch_size, batch_length, self.replay_rng)
        device = self.device
        rgb = torch.from_numpy(batch["rgb"]).to(device)
        hud = torch.from_numpy(batch["hud"]).to(device)
        actions = torch.from_numpy(batch["actions"][:, :-1]).to(device)
        rewards = torch.from_numpy(batch["rewards"][:, :-1]).to(device)
        dones = torch.from_numpy(batch["dones"][:, :-1]).to(device)
        s = int(model_cfg.spatial_size)
        with torch.no_grad():
            rgb_f = rgb.float().div_(255.0)
            flat_rgb = rgb_f.reshape(batch_size * batch_length, s, s, 3)
            flat_spatial = spatial_features_from_rgb_torch(flat_rgb)
            spatial = flat_spatial.reshape(
                batch_size, batch_length, model_cfg.spatial_channels, s, s
            )
        del rgb, rgb_f, flat_spatial

        self.world_model.train()
        self.opt_wm.zero_grad(set_to_none=True)
        with self.autocast():
            losses, aux = world_model_loss(
                self.world_model,
                spatial,
                hud,
                actions,
                rewards,
                dones,
                model_cfg,
                generator=self.torch_gen,
                return_aux=True,
            )
        wm_values = {key: _check_finite_tensor(f"wm/{key}", value) for key, value in losses.items()}
        grad_wm = self._backward_step(
            losses["total"],
            self.opt_wm,
            self.scaler_wm,
            list(self.world_model.parameters()),
            "world_model",
        )

        if update_index % int(cfg.ac_every) == 0:
            if cfg.all_states_imagination and "deter_seq" in aux:
                valid = ~dones.bool()
                deter_all = aux["deter_seq"][:, :-1][valid]
                stoch_all = aux["stoch_seq"][:, :-1][valid]
                if deter_all.shape[0] > 0:
                    start_state = RSSMState(deter_all.detach(), stoch_all.detach())
                else:
                    start_state = aux["last_state"].detach()
            else:
                start_state = aux["last_state"].detach()
            ac_stats = self._ac_update(start_state, update_index=update_index)
        else:
            ac_stats = dict(self._cached_ac_stats)
            ac_stats["ac_ran"] = 0.0

        result: dict[str, float] = {
            "wm_total": wm_values["total"],
            "wm_kl_dyn": wm_values["kl_dyn"],
            "wm_kl_rep": wm_values["kl_rep"],
            "wm_kl_total": wm_values["kl_total"],
            "wm_reward": wm_values["reward"],
            "wm_continue": wm_values["continue"],
            "wm_barlow": wm_values["barlow"],
            "wm_barlow_weighted": wm_values["barlow_weighted"],
            "grad_norm_wm": grad_wm,
        }
        for key in (
            "actor_loss",
            "critic_loss",
            "entropy",
            "actor_log_prob",
            "imagined_reward_mean",
            "imagined_continue_mean",
            "imagined_return_mean",
            "target_value_mean",
            "return_norm_low",
            "return_norm_high",
            "grad_norm_actor",
            "grad_norm_critic",
            "ac_ran",
        ):
            result[key] = float(ac_stats.get(key, EMPTY_AC_STATS.get(key, 0.0)))
        return result

    # -- logging ------------------------------------------------------------

    def _make_log_row(
        self,
        stats: Mapping[str, float],
        *,
        agent_steps: int,
        env_frames: int,
        updates: int,
        collect_dt: float,
        train_dt: float,
        total_collect_time: float,
        total_train_time: float,
        recent_returns: deque[float],
        recent_completions: deque[float] | None = None,
        lr_scale: float = 1.0,
    ) -> dict[str, Any]:
        allocated_mib, reserved_mib = peak_vram_mib(self.device)
        row: dict[str, Any] = {
            "env_frames": int(env_frames),
            "agent_steps": int(agent_steps),
            "updates": int(updates),
        }
        for key, value in stats.items():
            row[key] = float(value)
        row.update(
            {
                "target_ema": float(self.cfg.target_ema),
                "peak_vram_mib": float(allocated_mib),
                "peak_vram_reserved_mib": float(reserved_mib),
                "collect_time_s": float(collect_dt),
                "train_time_s": float(train_dt),
                "total_collect_time_s": float(total_collect_time),
                "total_train_time_s": float(total_train_time),
                "nan_count": 0,
                "episode_return_mean": (
                    float(np.mean(recent_returns)) if len(recent_returns) > 0 else 0.0
                ),
                "episode_completion_mean": (
                    float(np.mean(recent_completions))
                    if recent_completions is not None and len(recent_completions) > 0
                    else 0.0
                ),
                "lr_scale": float(lr_scale),
                "episodes_completed": int(self.buffer.completed_episodes),
                "randomized_episodes": int(self.buffer.randomized_episodes),
                "default_episodes": int(self.buffer.default_episodes),
                "buffer_stored_entries": int(self.buffer.total_stored),
                "buffer_current_length": int(self.buffer.current.length),
                "buffer_capacity_transitions": int(self.buffer.capacity_transitions),
            }
        )
        _assert_json_finite(row)
        return row

    def _write_metric(self, handle: Any, row: Mapping[str, Any]) -> None:
        handle.write(json.dumps(row, allow_nan=False) + "\n")
        handle.flush()

    # -- training loop ------------------------------------------------------

    def train(self) -> dict[str, Any]:
        cfg = self.cfg
        model_cfg = self.model_cfg
        device = self.device
        self.world_model.train()
        self.actor.train()
        self.critic.train()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        if cfg.resume_from:
            ckpt = torch.load(cfg.resume_from, map_location=device, weights_only=False)
            self.world_model.load_state_dict(ckpt["world_model_state_dict"])
            if not cfg.resume_wm_critic_only:
                self.actor.load_state_dict(ckpt["actor_state_dict"])
            self.critic.load_state_dict(ckpt["critic_state_dict"])
            self.target_critic.load_state_dict(ckpt["target_critic_state_dict"])
            self.opt_wm.load_state_dict(ckpt["opt_wm_state_dict"])
            if not cfg.resume_wm_critic_only:
                self.opt_actor.load_state_dict(ckpt["opt_actor_state_dict"])
            self.opt_critic.load_state_dict(ckpt["opt_critic_state_dict"])
            for opt, base_lr in (
                (self.opt_wm, float(cfg.lr_wm)),
                (self.opt_actor, float(cfg.lr_actor)),
                (self.opt_critic, float(cfg.lr_critic)),
            ):
                for group in opt.param_groups:
                    group["lr"] = base_lr
            if ckpt.get("return_norm_low") is not None:
                self.return_normalizer.low = ckpt["return_norm_low"]
            if ckpt.get("return_norm_high") is not None:
                self.return_normalizer.high = ckpt["return_norm_high"]
            print(
                f"Resumed full R2-Dreamer checkpoint from {cfg.resume_from} "
                f"(updates={ckpt.get('updates', '?')}, env_frames={ckpt.get('env_frames', '?')})",
                flush=True,
            )

        agent_budget = max(1, int(cfg.total_env_steps) // int(model_cfg.action_repeat))
        metrics_path = self.run_dir / "metrics.jsonl"
        start_time = time.perf_counter()
        total_collect_time = 0.0
        total_train_time = 0.0
        collect_since_update = 0.0
        agent_steps = 0
        env_frames = 0
        updates = 0
        steps_since_update = 0
        episode_steps = 0
        episode_return = 0.0
        loss_history: list[dict[str, Any]] = []
        logged_history: list[dict[str, Any]] = []
        last_logged_update = 0
        recent_returns: deque[float] = deque(maxlen=20)
        recent_completions: deque[float] = deque(maxlen=20)

        num_envs = int(cfg.num_envs)
        use_vec = self.vec_envs is not None and num_envs > 1
        if use_vec:
            assert self.vec_envs is not None
            obs_batch, _infos = self.vec_envs.reset(seed=int(cfg.seed))
            obs_batch = np.asarray(obs_batch, dtype=np.uint8)
            state = self.world_model.initial_state(num_envs, device=device)
            prev_action = torch.zeros(
                num_envs, model_cfg.env_action_dim, device=device, dtype=torch.float32
            )
            stream_bufs = [self.buffer._new_episode() for _ in range(num_envs)]
            stream_steps = [0] * num_envs
            obs = obs_batch[0]
        else:
            obs, _info, _randomized = self.env_mix.reset(self.palette_rng, seed=int(cfg.seed))
            state = self.world_model.initial_state(1, device=device)
            prev_action = torch.zeros(
                1, model_cfg.env_action_dim, device=device, dtype=torch.float32
            )
            obs_batch = np.empty((0,), dtype=np.uint8)
            stream_bufs = []
            stream_steps = []
        export_path = self.run_dir / "model_inference.pt"

        try:
            with open(metrics_path, "w", encoding="utf-8") as metrics_file:
                while agent_steps < agent_budget:
                    t0 = time.perf_counter()
                    if use_vec:
                        assert self.vec_envs is not None
                        policy_actions, state, rgb_batch, hud_batch = self._select_actions_batch(
                            obs_batch, state, prev_action
                        )
                        env_actions = map_policy_action_batch(policy_actions, model_cfg.action_mode)
                        next_obs_batch, rewards_arr, term_arr, trunc_arr, step_infos = (
                            self.vec_envs.step(policy_actions)
                        )
                        next_obs_batch = np.asarray(next_obs_batch, dtype=np.uint8)
                        dones_arr = np.logical_or(term_arr, trunc_arr)
                        new_deter = state.deter.clone()
                        new_stoch = state.stoch.clone()
                        new_prev = torch.from_numpy(env_actions).to(device).float()
                        final_obs_list = (
                            step_infos.get("final_observation")
                            if isinstance(step_infos, Mapping)
                            else None
                        )
                        rand_cutoff = int(round(num_envs * float(cfg.randomize_fraction)))
                        for i in range(num_envs):
                            if stream_steps[i] == 0:
                                stream_bufs[i].meta["randomized"] = bool(i < rand_cutoff)
                                stream_bufs[i].meta["palette"] = (
                                    "randomized" if stream_bufs[i].meta["randomized"] else "default"
                                )
                            stream_bufs[i].append(
                                rgb_batch[i],
                                hud_batch[i],
                                env_actions[i],
                                float(rewards_arr[i]),
                                bool(dones_arr[i]),
                            )
                            stream_steps[i] += 1
                            if bool(dones_arr[i]):
                                t_raw = (
                                    final_obs_list[i]
                                    if final_obs_list is not None and final_obs_list[i] is not None
                                    else next_obs_batch[i]
                                )
                                t_rgb = self.extractor.resize_rgb_uint8(t_raw)
                                t_hud = self.extractor.extract_hud(t_raw)
                                summary = self.buffer.add_completed_episode(
                                    stream_bufs[i], t_rgb, t_hud
                                )
                                recent_returns.append(float(summary["return"]))
                                # Approximate completion% from return + length
                                est_comp = (
                                    float(summary["return"]) + 0.1 * float(summary["length"])
                                ) / 9.0
                                recent_completions.append(max(0.0, min(100.0, est_comp)))
                                stream_bufs[i] = self.buffer._new_episode()
                                stream_steps[i] = 0
                                new_deter[i].zero_()
                                new_stoch[i].zero_()
                                new_prev[i].zero_()
                        obs_batch = next_obs_batch
                        state = RSSMState(new_deter, new_stoch)
                        prev_action = new_prev
                        step_inc = num_envs
                    else:
                        policy_action, state, rgb_np, hud_np = self._select_action(
                            obs, state, prev_action
                        )
                        env_action = map_policy_action(policy_action, model_cfg.action_mode)
                        next_obs, reward, terminated, truncated, _step_info = self.env_mix.step(
                            policy_action
                        )
                        done = bool(terminated or truncated)
                        reward_f = float(reward)
                        episode_return += reward_f
                        meta = None
                        if episode_steps == 0:
                            meta = {
                                "randomized": bool(self.env_mix.active_randomized),
                                "palette": (
                                    "randomized" if self.env_mix.active_randomized else "default"
                                ),
                            }
                        self.buffer.add_transition(
                            rgb_np, hud_np, env_action, reward_f, done, meta=meta
                        )
                        episode_steps += 1

                        if done:
                            terminal_rgb = self.extractor.resize_rgb_uint8(next_obs)
                            terminal_hud = self.extractor.extract_hud(next_obs)
                            summary = self.buffer.finish_episode(terminal_rgb, terminal_hud)
                            recent_returns.append(float(summary["return"]))
                            unwrapped = self.env_mix.active_env.unwrapped
                            track = getattr(unwrapped, "track", None)
                            if track:
                                comp = 100.0 * float(
                                    getattr(unwrapped, "tile_visited_count", 0)
                                ) / max(len(track), 1)
                                recent_completions.append(comp)
                            obs, _info, _randomized = self.env_mix.reset(
                                self.palette_rng, seed=int(cfg.seed)
                            )
                            state = self.world_model.initial_state(1, device=device)
                            prev_action = torch.zeros(
                                1, model_cfg.env_action_dim, device=device, dtype=torch.float32
                            )
                            episode_steps = 0
                            episode_return = 0.0
                        else:
                            obs = next_obs
                            prev_action = (
                                torch.from_numpy(env_action).unsqueeze(0).to(device).float()
                            )
                        step_inc = 1

                    agent_steps += step_inc
                    env_frames = agent_steps * int(model_cfg.action_repeat)
                    steps_since_update += step_inc
                    collect_dt = time.perf_counter() - t0
                    total_collect_time += collect_dt
                    collect_since_update += collect_dt

                    ready = (
                        steps_since_update >= int(cfg.train_ratio)
                        and agent_steps >= self.pretrain_steps
                        and self.buffer.can_sample(int(cfg.batch_length))
                    )
                    if ready:
                        progress = min(max(agent_steps / max(agent_budget, 1), 0.0), 1.0)
                        lr_scale = 1.0 + (float(cfg.lr_final_scale) - 1.0) * progress
                        for opt, base_lr in (
                            (self.opt_wm, float(cfg.lr_wm)),
                            (self.opt_actor, float(cfg.lr_actor)),
                            (self.opt_critic, float(cfg.lr_critic)),
                        ):
                            for group in opt.param_groups:
                                group["lr"] = base_lr * lr_scale
                        update_start = time.perf_counter()
                        update_stats = self._train_update(updates + 1)
                        train_dt = time.perf_counter() - update_start
                        total_train_time += train_dt
                        updates += 1
                        steps_since_update = 0
                        row = self._make_log_row(
                            update_stats,
                            agent_steps=agent_steps,
                            env_frames=env_frames,
                            updates=updates,
                            collect_dt=collect_since_update,
                            train_dt=train_dt,
                            total_collect_time=total_collect_time,
                            total_train_time=total_train_time,
                            recent_returns=recent_returns,
                            recent_completions=recent_completions,
                            lr_scale=lr_scale,
                        )
                        collect_since_update = 0.0
                        loss_history.append(row)
                        should_log = (
                            updates % int(cfg.log_interval) == 0 or agent_steps >= agent_budget
                        )
                        if should_log:
                            self._write_metric(metrics_file, row)
                            logged_history.append(row)
                            last_logged_update = updates
                        if int(cfg.export_interval) > 0 and updates % int(cfg.export_interval) == 0:
                            save_inference_checkpoint(
                                export_path, self.world_model, self.actor, model_cfg
                            )
                            if bool(cfg.save_snapshots):
                                snap_dir = self.run_dir / "checkpoints"
                                snap_dir.mkdir(parents=True, exist_ok=True)
                                save_inference_checkpoint(
                                    snap_dir / f"u{updates:05d}.pt",
                                    self.world_model,
                                    self.actor,
                                    model_cfg,
                                )
                            if bool(cfg.save_full_checkpoints):
                                full_dir = self.run_dir / "train_checkpoints"
                                full_dir.mkdir(parents=True, exist_ok=True)
                                full_payload = {
                                    "world_model_state_dict": self.world_model.state_dict(),
                                    "actor_state_dict": self.actor.state_dict(),
                                    "critic_state_dict": self.critic.state_dict(),
                                    "target_critic_state_dict": self.target_critic.state_dict(),
                                    "opt_wm_state_dict": self.opt_wm.state_dict(),
                                    "opt_actor_state_dict": self.opt_actor.state_dict(),
                                    "opt_critic_state_dict": self.opt_critic.state_dict(),
                                    "updates": updates,
                                    "agent_steps": agent_steps,
                                    "env_frames": env_frames,
                                    "return_norm_low": self.return_normalizer.low,
                                    "return_norm_high": self.return_normalizer.high,
                                }
                                torch.save(full_payload, full_dir / f"u{updates:05d}.pt")
                                torch.save(full_payload, self.run_dir / "train_latest.pt")
                if updates > 0 and last_logged_update != updates and len(loss_history) > 0:
                    row = loss_history[-1]
                    self._write_metric(metrics_file, row)
                    logged_history.append(row)
                    last_logged_update = updates
            save_inference_checkpoint(export_path, self.world_model, self.actor, model_cfg)
        finally:
            self.close()

        wall_time = time.perf_counter() - start_time
        allocated_mib, reserved_mib = peak_vram_mib(device)
        summary = self._build_summary(
            updates=updates,
            agent_steps=agent_steps,
            env_frames=env_frames,
            wall_time=wall_time,
            total_collect_time=total_collect_time,
            total_train_time=total_train_time,
            loss_history=loss_history,
            logged_history=logged_history,
            peak_allocated_mib=allocated_mib,
            peak_reserved_mib=reserved_mib,
            export_path=export_path,
        )
        summary_path = self.run_dir / "summary.json"
        with open(summary_path, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, allow_nan=False, sort_keys=True)
        return summary

    def _build_summary(
        self,
        *,
        updates: int,
        agent_steps: int,
        env_frames: int,
        wall_time: float,
        total_collect_time: float,
        total_train_time: float,
        loss_history: list[dict[str, Any]],
        logged_history: list[dict[str, Any]],
        peak_allocated_mib: float,
        peak_reserved_mib: float,
        export_path: Path,
    ) -> dict[str, Any]:
        def mean_block(rows: list[dict[str, Any]]) -> dict[str, float]:
            if not rows:
                return {key: 0.0 for key in LOSS_TREND_KEYS}
            return {
                key: float(np.mean([float(r[key]) for r in rows], dtype=np.float64))
                for key in LOSS_TREND_KEYS
            }

        n = len(logged_history)
        half = max(1, n // 2)
        twenty = max(1, n // 5)
        first_half_rows = logged_history[:half] if n > 0 else []
        last_half_rows = logged_history[n - half :] if n > 0 else []
        first_twenty_rows = logged_history[:twenty] if n > 0 else []
        last_twenty_rows = logged_history[n - twenty :] if n > 0 else []
        last_ten = logged_history[-10:] if n > 0 else []
        params = self.param_counts()
        status = self.buffer.status()
        export_size = export_path.stat().st_size if export_path.exists() else 0
        summary: dict[str, Any] = {
            "algorithm": "compact_r2dreamer",
            "rep_loss": self.model_cfg.rep_loss,
            "config": self.cfg.to_dict(),
            "hardware": hardware_specs(),
            "device": str(self.device),
            "amp_enabled": bool(self.amp_enabled),
            "amp_dtype": str(self.amp_dtype).replace("torch.", ""),
            "totals": {
                "env_frames": int(env_frames),
                "agent_steps": int(agent_steps),
                "updates": int(updates),
                "episodes_completed": int(status["completed_episodes"]),
                "randomized_episodes": int(status["randomized_episodes"]),
                "default_episodes": int(status["default_episodes"]),
                "replay_capacity_frames": int(self.buffer.capacity_frames),
                "replay_capacity_transitions": int(self.buffer.capacity_transitions),
            },
            "timing": {
                "wall_time_s": float(wall_time),
                "collect_time_s": float(total_collect_time),
                "train_time_s": float(total_train_time),
                "collect_fraction": (
                    float(total_collect_time / wall_time) if wall_time > 0 else 0.0
                ),
                "train_fraction": (float(total_train_time / wall_time) if wall_time > 0 else 0.0),
                "updates_per_second": (float(updates / wall_time) if wall_time > 0 else 0.0),
            },
            "loss_trend": {
                "n_logged_rows": int(n),
                "n_total_updates": int(len(loss_history)),
                "first_half": mean_block(first_half_rows),
                "last_half": mean_block(last_half_rows),
                "first_20pct": mean_block(first_twenty_rows),
                "last_20pct": mean_block(last_twenty_rows),
            },
            "final_losses": {
                "last_update": (
                    {key: float(logged_history[-1][key]) for key in LOSS_TREND_KEYS}
                    if n > 0
                    else {key: 0.0 for key in LOSS_TREND_KEYS}
                ),
                "last_10_mean": mean_block(last_ten),
            },
            "peak_vram_mib": float(peak_allocated_mib),
            "peak_vram_reserved_mib": float(peak_reserved_mib),
            "nan_count": 0,
            "params": params,
            "export": {
                "path": str(export_path),
                "size_bytes": int(export_size),
                "size_mib": round(float(export_size) / (1024.0**2), 3),
            },
        }
        _assert_json_finite(
            {
                "wall_time_s": wall_time,
                "collect_time_s": total_collect_time,
                "train_time_s": total_train_time,
                "peak_vram_mib": peak_allocated_mib,
                "peak_vram_reserved_mib": peak_reserved_mib,
            }
        )
        return summary

    def close(self) -> None:
        if not self._closed:
            self.env_mix.close()
            if self.vec_envs is not None:
                self.vec_envs.close()
            self._closed = True


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Compact R2-Dreamer on CarRacing-v3")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file")
    parser.add_argument("--env-steps", type=int, default=None, help="Total nominal env frames")
    parser.add_argument("--run-dir", type=str, default=None, help="Output run directory")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--device", type=str, default=None, help="auto, cpu or cuda")
    parser.add_argument(
        "--train-ratio",
        type=int,
        default=None,
        help="Collected agent steps per gradient update",
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--batch-length", type=int, default=None)
    parser.add_argument("--capacity-frames", type=int, default=None)
    parser.add_argument("--pretrain-steps", type=int, default=None)
    parser.add_argument("--horizon", type=int, default=None)
    parser.add_argument("--lr-wm", type=float, default=None)
    parser.add_argument("--lr-actor", type=float, default=None)
    parser.add_argument("--lr-critic", type=float, default=None)
    parser.add_argument("--log-interval", type=int, default=None)
    parser.add_argument("--export-interval", type=int, default=None)
    parser.add_argument("--rep-loss", type=str, choices=("r2dreamer", "dreamer"), default=None)
    parser.add_argument("--no-amp", action="store_true", help="Disable AMP autocast")
    return parser


def main(default_config: str | Path | None = None, argv: list[str] | None = None) -> dict[str, Any]:
    """CLI entrypoint: load YAML config, apply overrides, train, return summary."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    config_path = Path(args.config) if args.config is not None else default_config
    if config_path is None:
        config_path = Path.cwd() / "configs" / "compact_r2dreamer.yaml"
    config_path = Path(config_path)
    with open(config_path, encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config file must contain a mapping: {config_path}")
    raw = dict(raw)
    overrides: dict[str, Any] = {
        "total_env_steps": args.env_steps,
        "seed": args.seed,
        "device": args.device,
        "train_ratio": args.train_ratio,
        "batch_size": args.batch_size,
        "batch_length": args.batch_length,
        "replay_capacity_frames": args.capacity_frames,
        "pretrain_steps": args.pretrain_steps,
        "horizon": args.horizon,
        "lr_wm": args.lr_wm,
        "lr_actor": args.lr_actor,
        "lr_critic": args.lr_critic,
        "log_interval": args.log_interval,
        "export_interval": args.export_interval,
        "rep_loss": args.rep_loss,
    }
    for key, value in overrides.items():
        if value is not None:
            raw[key] = value
    if args.no_amp:
        raw["amp"] = False
    config = TrainConfig.from_dict(raw)
    if args.run_dir is not None:
        run_dir = Path(args.run_dir)
    else:
        config_dir = config_path.resolve().parent
        run_base = config_dir.parent if config_dir.name == "configs" else config_dir
        run_dir = run_base / "runs" / "compact_r2dreamer"
    trainer = R2DreamerTrainer(config, run_dir)
    return trainer.train()


__all__ = [
    "EMPTY_AC_STATS",
    "EpisodeBuffer",
    "EpisodeReplayBuffer",
    "MixedTrainingEnv",
    "R2DreamerTrainer",
    "ReturnNormalizer",
    "TrainConfig",
    "build_arg_parser",
    "compute_actor_critic_losses",
    "imagination_discount_weights",
    "main",
    "make_torch_generator",
    "peak_vram_mib",
    "resolve_device",
    "seed_everything",
]
