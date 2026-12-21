"""Inference adapter for the IMPALA CNN + GRU Recurrent PPO agent.

``RppoAgent`` matches the ``starter/agent.py`` contract:
    * ``reset(seed)`` clears GRU hidden state, previous action, action-repeat
      cache, and step counter, and re-seeds local NumPy RNG.
    * ``predict(observation)`` accepts raw ``(96, 96, 3)`` RGB observations and
      returns a finite ``float32`` action clipped to [-1, 1] x [0, 1] x [0, 1].

The agent runs the network on frames ``0, K, 2K, ...`` and returns the cached
environment action on intermediate frames, matching the training wrapper's
internal action repeat bit-for-bit.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from vision_racing.algos.impala_gru_rppo.model import InferencePolicy, load_inference_model
from vision_racing.envs.wrappers import ENV_ACTION_HIGH, ENV_ACTION_LOW, map_policy_action
from vision_racing.features.extractor import OBS_SHAPE, FeatureExtractor, normalize_hud


class RppoAgent:
    """Deterministic CPU-safe recurrent policy adapter."""

    def __init__(
        self,
        weights_path: str | Path,
        config: Mapping[str, Any] | None = None,
        device: str = "cpu",
    ) -> None:
        if config is not None and not isinstance(config, Mapping):
            raise TypeError(f"config must be a mapping or None, got {type(config).__name__}")
        self.weights_path = str(Path(weights_path))
        self.device = torch.device(device)
        self.model: InferencePolicy = load_inference_model(
            weights_path,
            device=device,
            config_overrides=config,
        )
        self.model.eval()
        self.spatial_size = int(self.model.spatial_size)
        self.action_repeat = int(self.model.action_repeat)
        self.action_mode = str(self.model.action_mode)
        self.hidden_dim = int(self.model.hidden_dim)
        self.policy_action_dim = int(self.model.action_dim)
        self.dist_type = str(self.model.dist_type)
        self.extractor = FeatureExtractor(self.spatial_size)
        self._hidden = torch.zeros(
            (1, 1, self.hidden_dim), dtype=torch.float32, device=self.device
        )
        self._prev_action = torch.zeros((1, 3), dtype=torch.float32, device=self.device)
        self._step_idx = 0
        self._cached_action: np.ndarray | None = None
        self.rng = np.random.default_rng(0)
        self.reset(0)

    def reset(self, seed: int) -> None:
        """Zero recurrent state and action-repeat cache; re-seed local RNG."""
        self.rng = np.random.default_rng(int(seed))
        self._hidden = torch.zeros(
            (1, 1, self.hidden_dim), dtype=torch.float32, device=self.device
        )
        self._prev_action = torch.zeros((1, 3), dtype=torch.float32, device=self.device)
        self._step_idx = 0
        self._cached_action = None

    @staticmethod
    def _sanitize_action(action: np.ndarray) -> np.ndarray:
        arr = np.asarray(action, dtype=np.float32).reshape(-1)
        if arr.shape != (3,):
            raise ValueError(f"Expected 3D environment action, got shape {arr.shape}")
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
        arr = np.clip(arr, ENV_ACTION_LOW, ENV_ACTION_HIGH)
        return arr.astype(np.float32)

    def predict(self, observation: np.ndarray) -> np.ndarray:
        """Return a bounded 3D float32 environment action for a raw RGB frame."""
        arr = np.asarray(observation)
        if arr.shape != OBS_SHAPE:
            raise ValueError(f"Expected observation shape {OBS_SHAPE}, got {arr.shape}")
        if not (
            np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating)
        ):
            raise ValueError(f"Expected integer or float observation dtype, got {arr.dtype}")
        if self._cached_action is not None and self._step_idx % self.action_repeat != 0:
            self._step_idx += 1
            return self._cached_action.copy()
        spatial, hud = self.extractor.extract(arr)
        hud_norm = normalize_hud(hud).astype(np.float32, copy=False)
        spatial_tensor = (
            torch.from_numpy(np.ascontiguousarray(spatial))
            .unsqueeze(0)
            .to(device=self.device, dtype=torch.float32)
        )
        hud_tensor = (
            torch.from_numpy(np.ascontiguousarray(hud_norm))
            .unsqueeze(0)
            .to(device=self.device, dtype=torch.float32)
        )
        with torch.inference_mode():
            policy_action, new_hidden = self.model.act(
                spatial_tensor, hud_tensor, self._prev_action, self._hidden
            )
        policy_action_np = (
            policy_action.squeeze(0).detach().to(device="cpu", dtype=torch.float32).numpy()
        )
        env_action = map_policy_action(policy_action_np, self.action_mode)
        env_action = self._sanitize_action(env_action)
        self._hidden = new_hidden
        self._prev_action = torch.as_tensor(
            env_action, dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        self._cached_action = env_action
        self._step_idx += 1
        return env_action.copy()


__all__ = ["RppoAgent"]
