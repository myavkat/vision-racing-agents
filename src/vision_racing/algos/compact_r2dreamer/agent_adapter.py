"""Deterministic CPU-safe inference adapter for Compact R2-Dreamer.

``R2DreamerAgent`` mirrors the training wrapper semantics exactly:

* Action mapping uses the shared ``map_policy_action`` on the mapped 3D env
  action (the same 3D action fed to the RSSM dynamics during training).
* Internal action repeat ``K``: the network runs only on raw frames
  ``0, K, 2K, ...``. Intermediate frames return the cached 3D environment
  action. This matches stepping the training wrapper ``K`` frames per policy
  action.
* ``reset(seed)`` zeroes the RSSM state, previous action, cached action and
  step counter, and re-seeds a local NumPy RNG. Inference is fully
  deterministic: the RSSM uses hard one-hot argmax posterior states (no
  sampling) and the actor uses its tanh-mean mode. No global RNG state is
  touched.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from vision_racing.algos.compact_r2dreamer.model import (
    ACTION_DIMS,
    R2DreamerInference,
    load_inference_model,
)
from vision_racing.algos.compact_r2dreamer.rssm import RSSMState
from vision_racing.envs.wrappers import map_policy_action
from vision_racing.features.extractor import OBS_SHAPE, FeatureExtractor

ENV_ACTION_LOW = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
ENV_ACTION_HIGH = np.array([1.0, 1.0, 1.0], dtype=np.float32)


class R2DreamerAgent:
    """Inference agent: ``reset(seed)`` and ``predict(observation) -> (3,) float32``.

    Args:
        weights_path: Path to the stripped inference checkpoint
            (``model_inference.pt`` produced by ``save_inference_checkpoint``).
        config: Optional runtime config mapping. Architecture always comes from
            the checkpoint's embedded config; only ``action_repeat`` and
            ``action_mode`` may be overridden here (``action_mode`` must match
            the checkpoint actor output dimension).
        device: Torch device string, defaults to ``"cpu"``. Weights are loaded
            with ``map_location="cpu"`` and cast to float32.
    """

    def __init__(
        self,
        weights_path: str | Path,
        config: Mapping[str, Any] | None = None,
        device: str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.model: R2DreamerInference = load_inference_model(weights_path, device=self.device)
        model_cfg = self.model.config
        action_repeat = int(model_cfg.action_repeat)
        action_mode = str(model_cfg.action_mode)
        if config is not None:
            if "action_repeat" in config:
                action_repeat = int(config["action_repeat"])
            if "action_mode" in config:
                action_mode = str(config["action_mode"])
        if action_mode not in ACTION_DIMS:
            raise ValueError(f"Unknown action_mode {action_mode!r}")
        expected_dim = ACTION_DIMS[action_mode]
        if int(self.model.actor.action_dim) != expected_dim:
            raise ValueError(
                f"action_mode {action_mode!r} expects action_dim {expected_dim}, "
                f"but checkpoint actor outputs {self.model.actor.action_dim}"
            )
        if action_repeat < 1:
            raise ValueError(f"action_repeat must be >= 1, got {action_repeat}")
        self.action_repeat = action_repeat
        self.action_mode = action_mode
        self.action_dim = expected_dim
        self.spatial_size = int(model_cfg.spatial_size)
        self.features = FeatureExtractor(spatial_size=self.spatial_size)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        self._rng = np.random.default_rng(0)
        self._state: RSSMState | None = None
        self._prev_action: torch.Tensor | None = None
        self._cached_action: np.ndarray | None = None
        self._step_idx = 0
        self.reset(0)

    def reset(self, seed: int) -> None:
        """Clear all recurrent/cache state and re-seed the local RNG."""
        self._rng = np.random.default_rng(int(seed))
        cfg = self.model.config
        self._state = RSSMState.initial(
            1,
            device=self.device,
            deter=cfg.deter,
            stoch=cfg.stoch,
            classes=cfg.classes,
        )
        self._prev_action = torch.zeros(
            1, cfg.env_action_dim, device=self.device, dtype=torch.float32
        )
        self._cached_action = None
        self._step_idx = 0

    def predict(self, observation: np.ndarray) -> np.ndarray:
        """Return a clipped finite ``(3,)`` float32 action ``[steer, gas, brake]``."""
        obs = np.asarray(observation)
        if obs.shape != OBS_SHAPE:
            raise ValueError(f"Expected observation shape {OBS_SHAPE}, got {obs.shape}")
        if self._cached_action is None or self._step_idx % self.action_repeat == 0:
            spatial = self.features.extract_spatial(obs)
            hud = self.features.extract_hud(obs)
            assert self._state is not None and self._prev_action is not None
            with torch.inference_mode():
                spatial_t = torch.from_numpy(spatial).unsqueeze(0).to(self.device)
                hud_t = torch.from_numpy(hud).unsqueeze(0).to(self.device)
                embed = self.model.encoder(spatial_t, hud_t)["embed"]
                next_state, _prior_probs, post_probs = self.model.rssm.obs_step(
                    self._state,
                    self._prev_action,
                    embed,
                    deterministic=True,
                )
                # Match training/imagination hard one-hot categorical stoch state.
                hard_stoch = torch.nn.functional.one_hot(
                    post_probs.argmax(dim=-1), num_classes=post_probs.shape[-1]
                ).to(dtype=post_probs.dtype)
                next_state = RSSMState(next_state.deter, hard_stoch)
                policy_action = self.model.actor.mode(next_state.features())
                policy_np = policy_action.squeeze(0).to("cpu").numpy().astype(np.float32)
            env_action = map_policy_action(policy_np, self.action_mode)
            self._state = next_state
            self._prev_action = torch.from_numpy(env_action).unsqueeze(0).to(self.device)
            self._cached_action = env_action
        action = self._cached_action
        assert action is not None
        out = np.clip(action, ENV_ACTION_LOW, ENV_ACTION_HIGH).astype(np.float32)
        if not np.isfinite(out).all():
            raise RuntimeError(f"Non-finite action produced by policy: {out}")
        self._step_idx += 1
        return out


__all__ = ["R2DreamerAgent"]
