"""IMPALA CNN + GRU actor-critic model and inference export for Recurrent PPO.

The training model consists of:
    * a 3-stage IMPALA residual CNN encoder over 4-channel spatial features,
    * a single-layer GRU recurrent core over [visual, HUD, previous action],
    * a Beta (default) or squashed-normal continuous actor and a scalar critic.

Only the encoder, GRU, and actor are exported for inference. The critic is
stripped by ``export_inference_state_dict`` and ``save_inference_model``.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from vision_racing.envs.wrappers import policy_action_bounds, policy_action_dim
from vision_racing.features.extractor import HUD_DIM

ENV_ACTION_DIM = 3
HEAD_HIDDEN_DIM = 128
DIST_TYPES = ("beta", "squashed_normal")
ACTION_PROB_EPS = 1e-6
LOG_2 = math.log(2.0)
INFERENCE_STATE_PREFIXES = ("encoder.", "gru.", "actor.")
INFERENCE_CONFIG_KEYS = (
    "spatial_size",
    "action_dim",
    "action_mode",
    "action_repeat",
    "dist",
    "channels",
    "embed_dim",
    "hidden_dim",
    "input_channels",
    "hud_dim",
    "prev_action_dim",
)
INFERENCE_CONFIG_DEFAULTS: dict[str, Any] = {
    "spatial_size": 64,
    "action_mode": "2d_split",
    "action_repeat": 2,
    "dist": "beta",
    "channels": [16, 32, 32],
    "embed_dim": 256,
    "hidden_dim": 256,
    "input_channels": 4,
    "hud_dim": HUD_DIM,
    "prev_action_dim": ENV_ACTION_DIM,
}


def normalize_inference_config(
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate and fill primitive inference configuration metadata."""
    merged: dict[str, Any] = dict(INFERENCE_CONFIG_DEFAULTS)
    if config is not None:
        if not isinstance(config, Mapping):
            raise TypeError(f"config must be a mapping, got {type(config).__name__}")
        for key, value in config.items():
            if key in INFERENCE_CONFIG_DEFAULTS or key == "action_dim":
                merged[key] = value
    channels_raw = merged["channels"]
    if isinstance(channels_raw, (str, bytes)) or not isinstance(channels_raw, Sequence):
        raise ValueError(f"channels must be a sequence of positive ints, got {channels_raw!r}")
    if len(channels_raw) < 1:
        raise ValueError("channels must contain at least one stage")
    channels = [int(c) for c in channels_raw]
    if any(c < 1 for c in channels):
        raise ValueError(f"channels must be positive, got {channels}")
    merged["channels"] = channels
    for key in (
        "spatial_size",
        "action_repeat",
        "embed_dim",
        "hidden_dim",
        "input_channels",
        "hud_dim",
        "prev_action_dim",
    ):
        merged[key] = int(merged[key])
        if merged[key] < 1:
            raise ValueError(f"{key} must be >= 1, got {merged[key]}")
    action_mode = str(merged["action_mode"])
    merged["action_mode"] = action_mode
    expected_dim = policy_action_dim(action_mode)
    raw_action_dim = merged.get("action_dim")
    if raw_action_dim is None:
        merged["action_dim"] = expected_dim
    else:
        action_dim = int(raw_action_dim)
        if action_dim != expected_dim:
            raise ValueError(
                f"action_dim={action_dim} does not match action_mode={action_mode!r} "
                f"(expected {expected_dim})"
            )
        merged["action_dim"] = action_dim
    dist_type = str(merged["dist"])
    if dist_type not in DIST_TYPES:
        raise ValueError(f"Unknown dist {dist_type!r}; expected one of {DIST_TYPES}")
    merged["dist"] = dist_type
    return {key: merged[key] for key in INFERENCE_CONFIG_KEYS}


class ResidualBlock(nn.Module):
    """Two-conv residual block with a 1x1 shortcut when channels/shape differ."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1
        )
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1
        )
        if in_channels != out_channels or stride != 1:
            self.shortcut: nn.Module = nn.Conv2d(
                in_channels, out_channels, kernel_size=1, stride=stride
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = F.relu(x)
        out = self.conv1(out)
        out = F.relu(out)
        out = self.conv2(out)
        return out + residual


class ImpalaStage(nn.Module):
    """Conv3x3 -> MaxPool3x3/2 -> two residual blocks."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.block1 = ResidualBlock(out_channels, out_channels)
        self.block2 = ResidualBlock(out_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.pool(self.conv(x))
        out = self.block1(out)
        return self.block2(out)


class ImpalaEncoder(nn.Module):
    """3-stage IMPALA ResNet encoder producing a LayerNorm+ReLU embedding."""

    def __init__(
        self,
        input_channels: int = 4,
        spatial_size: int = 64,
        channels: Sequence[int] = (16, 32, 32),
        embed_dim: int = 256,
    ) -> None:
        super().__init__()
        channels_tuple = tuple(int(c) for c in channels)
        if len(channels_tuple) < 1 or any(c < 1 for c in channels_tuple):
            raise ValueError(f"channels must be positive, got {channels_tuple}")
        if int(spatial_size) < 1 or int(input_channels) < 1 or int(embed_dim) < 1:
            raise ValueError("spatial_size, input_channels, and embed_dim must be >= 1")
        self.input_channels = int(input_channels)
        self.spatial_size = int(spatial_size)
        self.channels = channels_tuple
        self.embed_dim = int(embed_dim)
        stages: list[nn.Module] = []
        in_channels = self.input_channels
        for out_channels in self.channels:
            stages.append(ImpalaStage(in_channels, out_channels))
            in_channels = out_channels
        self.stages = nn.Sequential(*stages)
        with torch.no_grad():
            dummy = torch.zeros(1, self.input_channels, self.spatial_size, self.spatial_size)
            flat_dim = int(self.stages(dummy).flatten(1).shape[1])
        if flat_dim < 1:
            raise ValueError(
                f"Spatial input {self.spatial_size} is too small for {len(self.channels)} stages"
            )
        self.flat_dim = flat_dim
        self.fc = nn.Linear(flat_dim, self.embed_dim)
        self.ln = nn.LayerNorm(self.embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.stages(x)
        out = out.flatten(1)
        out = self.fc(out)
        out = self.ln(out)
        return F.relu(out)


def _build_actor(hidden_dim: int, action_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(hidden_dim, HEAD_HIDDEN_DIM),
        nn.Tanh(),
        nn.Linear(HEAD_HIDDEN_DIM, 2 * action_dim),
    )


def _build_critic(hidden_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(hidden_dim, HEAD_HIDDEN_DIM),
        nn.Tanh(),
        nn.Linear(HEAD_HIDDEN_DIM, 1),
    )


def deterministic_action_from_params(
    dist_type: str,
    params: torch.Tensor,
    low: torch.Tensor,
    high: torch.Tensor,
) -> torch.Tensor:
    """Deterministic policy action (Beta mean or tanh of Normal mean)."""
    if dist_type == "beta":
        raw_alpha, raw_beta = params.chunk(2, dim=-1)
        alpha = F.softplus(raw_alpha) + 1.0
        beta = F.softplus(raw_beta) + 1.0
        u_mean = alpha / (alpha + beta)
        action = 2.0 * u_mean - 1.0
    elif dist_type == "squashed_normal":
        mean = params.chunk(2, dim=-1)[0]
        action = torch.tanh(mean)
    else:
        raise ValueError(f"Unknown dist {dist_type!r}; expected one of {DIST_TYPES}")
    return torch.clamp(action, low, high)


class ActionDistribution:
    """Bounded diagonal action distribution built from raw actor parameters.

    For ``beta``, ``alpha, beta = softplus(raw) + 1.0`` and actions are
    ``a = 2u - 1`` with ``u ~ Beta(alpha, beta)``; the affine Jacobian
    contributes ``-log(2)`` per dimension to log-probability and ``+log(2)``
    per dimension to entropy. For ``squashed_normal``, a diagonal Normal is
    passed through ``tanh`` with the standard tanh Jacobian correction.
    """

    def __init__(
        self,
        dist_type: str,
        params: torch.Tensor,
        low: torch.Tensor,
        high: torch.Tensor,
    ) -> None:
        if dist_type not in DIST_TYPES:
            raise ValueError(f"Unknown dist {dist_type!r}; expected one of {DIST_TYPES}")
        if low.ndim != 1 or high.shape != low.shape:
            raise ValueError(f"Expected 1D matching bounds, got {low.shape} and {high.shape}")
        if params.ndim < 1 or params.shape[-1] != 2 * low.numel():
            raise ValueError(
                f"Expected actor params with last dim {2 * low.numel()}, got {tuple(params.shape)}"
            )
        self.dist_type = dist_type
        self.params = params
        self.low = low.to(device=params.device, dtype=params.dtype)
        self.high = high.to(device=params.device, dtype=params.dtype)
        self.action_dim = int(low.numel())
        if dist_type == "beta":
            raw_alpha, raw_beta = params.chunk(2, dim=-1)
            self.alpha = F.softplus(raw_alpha) + 1.0
            self.beta = F.softplus(raw_beta) + 1.0
            self._base: torch.distributions.Distribution = torch.distributions.Beta(
                self.alpha, self.beta
            )
        else:
            mean, self.log_std = params.chunk(2, dim=-1)
            self.mean = mean
            self.std = self.log_std.exp()
            self._base = torch.distributions.Normal(self.mean, self.std)

    def clip_action(self, action: torch.Tensor) -> torch.Tensor:
        return torch.clamp(action, self.low, self.high)

    def sample(self) -> torch.Tensor:
        if self.dist_type == "beta":
            u = self._base.sample().clamp(ACTION_PROB_EPS, 1.0 - ACTION_PROB_EPS)
            action = 2.0 * u - 1.0
        else:
            action = torch.tanh(self._base.sample())
        return self.clip_action(action)

    def mode(self) -> torch.Tensor:
        return deterministic_action_from_params(self.dist_type, self.params, self.low, self.high)

    def log_prob(self, action: torch.Tensor) -> torch.Tensor:
        expected_shape = self.params.shape[:-1] + (self.action_dim,)
        if action.shape != expected_shape:
            raise ValueError(
                f"Expected action shape {tuple(expected_shape)}, got {tuple(action.shape)}"
            )
        action = action.to(device=self.params.device, dtype=self.params.dtype)
        if self.dist_type == "beta":
            u = ((action + 1.0) * 0.5).clamp(ACTION_PROB_EPS, 1.0 - ACTION_PROB_EPS)
            return (self._base.log_prob(u) - LOG_2).sum(dim=-1)
        clipped = action.clamp(-1.0 + ACTION_PROB_EPS, 1.0 - ACTION_PROB_EPS)
        z = torch.atanh(clipped)
        log_det = 2.0 * (LOG_2 - z - F.softplus(-2.0 * z))
        return (self._base.log_prob(z) - log_det).sum(dim=-1)

    def entropy(self) -> torch.Tensor:
        if self.dist_type == "beta":
            return (self._base.entropy() + LOG_2).sum(dim=-1)
        return self._base.entropy().sum(dim=-1)


@dataclass
class ActStepOutput:
    """Outputs of one recurrent policy step."""

    action: torch.Tensor
    log_prob: torch.Tensor
    entropy: torch.Tensor
    value: torch.Tensor
    hidden: torch.Tensor
    actor_params: torch.Tensor
    deterministic_action: torch.Tensor


@dataclass
class SequenceOutput:
    """Outputs of a chunked sequence unroll."""

    actor_params: torch.Tensor
    values: torch.Tensor
    hidden_final: torch.Tensor


class ImpalaGruRppo(nn.Module):
    """Training actor-critic: IMPALA encoder, GRU core, actor, and critic."""

    def __init__(
        self,
        spatial_size: int = 64,
        channels: Sequence[int] = (16, 32, 32),
        embed_dim: int = 256,
        hidden_dim: int = 256,
        action_mode: str = "2d_split",
        dist: str = "beta",
        action_repeat: int = 2,
        input_channels: int = 4,
        hud_dim: int = HUD_DIM,
        prev_action_dim: int = ENV_ACTION_DIM,
        action_dim: int | None = None,
    ) -> None:
        super().__init__()
        raw_config: dict[str, Any] = {
            "spatial_size": spatial_size,
            "channels": list(channels),
            "embed_dim": embed_dim,
            "hidden_dim": hidden_dim,
            "action_mode": action_mode,
            "dist": dist,
            "action_repeat": action_repeat,
            "input_channels": input_channels,
            "hud_dim": hud_dim,
            "prev_action_dim": prev_action_dim,
        }
        if action_dim is not None:
            raw_config["action_dim"] = action_dim
        config = normalize_inference_config(raw_config)
        self.config = config
        self.spatial_size = config["spatial_size"]
        self.channels = tuple(config["channels"])
        self.embed_dim = config["embed_dim"]
        self.hidden_dim = config["hidden_dim"]
        self.action_mode = config["action_mode"]
        self.dist_type = config["dist"]
        self.action_repeat = config["action_repeat"]
        self.input_channels = config["input_channels"]
        self.hud_dim = config["hud_dim"]
        self.prev_action_dim = config["prev_action_dim"]
        self.action_dim = config["action_dim"]
        self.encoder = ImpalaEncoder(
            input_channels=self.input_channels,
            spatial_size=self.spatial_size,
            channels=self.channels,
            embed_dim=self.embed_dim,
        )
        self.gru_input_dim = self.embed_dim + self.hud_dim + self.prev_action_dim
        self.gru = nn.GRUCell(self.gru_input_dim, self.hidden_dim)
        self.actor = _build_actor(self.hidden_dim, self.action_dim)
        self.critic = _build_critic(self.hidden_dim)
        low, high = policy_action_bounds(self.action_mode)
        self.register_buffer(
            "policy_low", torch.as_tensor(low, dtype=torch.float32), persistent=False
        )
        self.register_buffer(
            "policy_high", torch.as_tensor(high, dtype=torch.float32), persistent=False
        )

    def inference_config(self) -> dict[str, Any]:
        """Return primitive config metadata for inference export."""
        config = dict(self.config)
        config["channels"] = list(config["channels"])
        return config

    def _parameter_dtype(self) -> torch.dtype:
        return self.encoder.fc.weight.dtype

    def _parameter_device(self) -> torch.device:
        return self.encoder.fc.weight.device

    def _validate_tensor(
        self, name: str, tensor: torch.Tensor, expected_shape: tuple[int, ...] | None = None
    ) -> None:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
        if tensor.dtype != self._parameter_dtype():
            raise TypeError(
                f"{name} must have dtype {self._parameter_dtype()}, got {tensor.dtype}"
            )
        if tensor.device != self._parameter_device():
            raise ValueError(
                f"{name} must be on device {self._parameter_device()}, got {tensor.device}"
            )
        if expected_shape is not None and tuple(tensor.shape) != expected_shape:
            raise ValueError(f"{name} must have shape {expected_shape}, got {tuple(tensor.shape)}")

    def _validate_spatial(self, spatial: torch.Tensor) -> int:
        expected_tail = (self.input_channels, self.spatial_size, self.spatial_size)
        if not isinstance(spatial, torch.Tensor):
            raise TypeError(f"spatial must be a torch.Tensor, got {type(spatial).__name__}")
        if spatial.ndim != 4 or tuple(spatial.shape[1:]) != expected_tail:
            raise ValueError(
                f"spatial must have shape (B, {expected_tail[0]}, {expected_tail[1]}, "
                f"{expected_tail[2]}), got {tuple(spatial.shape)}"
            )
        self._validate_tensor("spatial", spatial)
        return int(spatial.shape[0])

    def _validate_hud(self, hud_norm: torch.Tensor, batch_size: int) -> None:
        self._validate_tensor("hud_norm", hud_norm, (batch_size, self.hud_dim))

    def _validate_prev_action(self, prev_action: torch.Tensor, batch_size: int) -> None:
        self._validate_tensor("prev_action", prev_action, (batch_size, self.prev_action_dim))

    def _validate_hidden(self, hidden: torch.Tensor, batch_size: int) -> None:
        self._validate_tensor("hidden", hidden, (1, batch_size, self.hidden_dim))

    def encode(
        self, spatial: torch.Tensor, hud_norm: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return the visual embedding (B, embed_dim) for spatial inputs.

        ``hud_norm`` is accepted for API symmetry and shape validation; it is
        concatenated with the visual embedding inside the recurrent core.
        """
        batch_size = self._validate_spatial(spatial)
        if hud_norm is not None:
            self._validate_hud(hud_norm, batch_size)
        return self.encoder(spatial)

    def make_distribution(self, actor_params: torch.Tensor) -> ActionDistribution:
        return ActionDistribution(
            self.dist_type,
            actor_params,
            self.policy_low.to(device=actor_params.device, dtype=actor_params.dtype),
            self.policy_high.to(device=actor_params.device, dtype=actor_params.dtype),
        )

    def act_step(
        self,
        spatial: torch.Tensor,
        hud_norm: torch.Tensor,
        prev_action: torch.Tensor,
        hidden: torch.Tensor,
        deterministic: bool = False,
    ) -> ActStepOutput:
        """Run one recurrent policy step for a batch of environments."""
        batch_size = self._validate_spatial(spatial)
        self._validate_hud(hud_norm, batch_size)
        self._validate_prev_action(prev_action, batch_size)
        self._validate_hidden(hidden, batch_size)
        visual = self.encoder(spatial)
        gru_input = torch.cat([visual, hud_norm, prev_action], dim=-1)
        new_hidden = self.gru(gru_input, hidden[0]).unsqueeze(0)
        flat_hidden = new_hidden[0]
        actor_params = self.actor(flat_hidden)
        distribution = self.make_distribution(actor_params)
        action = distribution.mode() if deterministic else distribution.sample()
        log_prob = distribution.log_prob(action)
        entropy = distribution.entropy()
        value = self.critic(flat_hidden).squeeze(-1)
        return ActStepOutput(
            action=action,
            log_prob=log_prob,
            entropy=entropy,
            value=value,
            hidden=new_hidden,
            actor_params=actor_params,
            deterministic_action=distribution.mode(),
        )

    def forward_sequence(
        self,
        spatial: torch.Tensor,
        hud_norm: torch.Tensor,
        prev_actions: torch.Tensor,
        hidden0: torch.Tensor,
        reset_mask: torch.Tensor | None = None,
        detach_critic: bool = False,
    ) -> SequenceOutput:
        """Unroll contiguous chunks with exact done-masked GRU state resets.

        Args:
            spatial: ``(B, T, C, S, S)`` normalized spatial features.
            hud_norm: ``(B, T, 7)`` normalized HUD telemetry.
            prev_actions: ``(B, T, 3)`` clipped environment actions from the
                previous step (zeros immediately after episode reset).
            hidden0: ``(1, B, H)`` GRU hidden state before the first step.
            reset_mask: optional bool ``(B, T)``; True zeros the hidden state
                immediately before processing that step.

        Returns:
            ``SequenceOutput`` with actor params ``(B, T, 2 * A)``, values
            ``(B, T)``, and ``hidden_final`` of shape ``(1, B, H)``.
        """
        if not isinstance(spatial, torch.Tensor) or spatial.ndim != 5:
            raise ValueError(
                "spatial must be a 5D tensor (B, T, C, S, S), got "
                f"{tuple(spatial.shape) if isinstance(spatial, torch.Tensor) else type(spatial)}"
            )
        expected_tail = (self.input_channels, self.spatial_size, self.spatial_size)
        if tuple(spatial.shape[2:]) != expected_tail:
            raise ValueError(
                f"spatial must have trailing shape {expected_tail}, got {tuple(spatial.shape)}"
            )
        self._validate_tensor("spatial", spatial)
        batch_size, seq_len = int(spatial.shape[0]), int(spatial.shape[1])
        if seq_len < 1:
            raise ValueError("spatial sequence length must be >= 1")
        self._validate_tensor("hud_norm", hud_norm, (batch_size, seq_len, self.hud_dim))
        self._validate_tensor(
            "prev_actions",
            prev_actions,
            (batch_size, seq_len, self.prev_action_dim),
        )
        self._validate_hidden(hidden0, batch_size)
        if reset_mask is not None:
            if not isinstance(reset_mask, torch.Tensor) or tuple(reset_mask.shape) != (
                batch_size,
                seq_len,
            ):
                reset_repr = (
                    tuple(reset_mask.shape)
                    if isinstance(reset_mask, torch.Tensor)
                    else type(reset_mask)
                )
                raise ValueError(
                    f"reset_mask must have shape {(batch_size, seq_len)}, got {reset_repr}"
                )
            reset_mask = reset_mask.to(device=hidden0.device, dtype=torch.bool)
        flat_spatial = spatial.reshape(batch_size * seq_len, *spatial.shape[2:])
        visual = self.encoder(flat_spatial).reshape(batch_size, seq_len, self.embed_dim)
        hidden = hidden0
        zero_hidden = torch.zeros_like(hidden0)
        params_steps: list[torch.Tensor] = []
        value_steps: list[torch.Tensor] = []
        for step in range(seq_len):
            if reset_mask is not None:
                reset_step = reset_mask[:, step].view(1, batch_size, 1)
                hidden = torch.where(reset_step, zero_hidden, hidden)
            gru_input = torch.cat(
                [visual[:, step], hud_norm[:, step], prev_actions[:, step]], dim=-1
            )
            hidden = self.gru(gru_input, hidden[0]).unsqueeze(0)
            flat_hidden = hidden[0]
            params_steps.append(self.actor(flat_hidden))
            critic_in = flat_hidden.detach() if detach_critic else flat_hidden
            value_steps.append(self.critic(critic_in).squeeze(-1))
        return SequenceOutput(
            actor_params=torch.stack(params_steps, dim=1),
            values=torch.stack(value_steps, dim=1),
            hidden_final=hidden,
        )


class InferencePolicy(nn.Module):
    """Inference-only policy containing encoder, GRU, and actor head."""

    def __init__(
        self,
        spatial_size: int = 64,
        channels: Sequence[int] = (16, 32, 32),
        embed_dim: int = 256,
        hidden_dim: int = 256,
        action_mode: str = "2d_split",
        dist: str = "beta",
        action_repeat: int = 2,
        input_channels: int = 4,
        hud_dim: int = HUD_DIM,
        prev_action_dim: int = ENV_ACTION_DIM,
        action_dim: int | None = None,
    ) -> None:
        super().__init__()
        raw_config: dict[str, Any] = {
            "spatial_size": spatial_size,
            "channels": list(channels),
            "embed_dim": embed_dim,
            "hidden_dim": hidden_dim,
            "action_mode": action_mode,
            "dist": dist,
            "action_repeat": action_repeat,
            "input_channels": input_channels,
            "hud_dim": hud_dim,
            "prev_action_dim": prev_action_dim,
        }
        if action_dim is not None:
            raw_config["action_dim"] = action_dim
        config = normalize_inference_config(raw_config)
        self.config = config
        self.spatial_size = config["spatial_size"]
        self.channels = tuple(config["channels"])
        self.embed_dim = config["embed_dim"]
        self.hidden_dim = config["hidden_dim"]
        self.action_mode = config["action_mode"]
        self.dist_type = config["dist"]
        self.action_repeat = config["action_repeat"]
        self.input_channels = config["input_channels"]
        self.hud_dim = config["hud_dim"]
        self.prev_action_dim = config["prev_action_dim"]
        self.action_dim = config["action_dim"]
        self.encoder = ImpalaEncoder(
            input_channels=self.input_channels,
            spatial_size=self.spatial_size,
            channels=self.channels,
            embed_dim=self.embed_dim,
        )
        self.gru = nn.GRUCell(
            self.embed_dim + self.hud_dim + self.prev_action_dim, self.hidden_dim
        )
        self.actor = _build_actor(self.hidden_dim, self.action_dim)
        low, high = policy_action_bounds(self.action_mode)
        self.register_buffer(
            "policy_low", torch.as_tensor(low, dtype=torch.float32), persistent=False
        )
        self.register_buffer(
            "policy_high", torch.as_tensor(high, dtype=torch.float32), persistent=False
        )

    def inference_config(self) -> dict[str, Any]:
        config = dict(self.config)
        config["channels"] = list(config["channels"])
        return config

    @torch.inference_mode()
    def encode(
        self, spatial: torch.Tensor, hud_norm: torch.Tensor | None = None
    ) -> torch.Tensor:
        expected = (self.input_channels, self.spatial_size, self.spatial_size)
        if spatial.ndim != 4 or tuple(spatial.shape[1:]) != expected:
            raise ValueError(
                f"spatial must have shape (B, {expected[0]}, {expected[1]}, {expected[2]}), "
                f"got {tuple(spatial.shape)}"
            )
        batch_size = int(spatial.shape[0])
        if hud_norm is not None and tuple(hud_norm.shape) != (batch_size, self.hud_dim):
            raise ValueError(
                f"hud_norm must have shape {(batch_size, self.hud_dim)}, "
                f"got {tuple(hud_norm.shape)}"
            )
        return self.encoder(spatial)

    @torch.inference_mode()
    def act(
        self,
        spatial: torch.Tensor,
        hud_norm: torch.Tensor,
        prev_action: torch.Tensor,
        hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return deterministic policy action and updated GRU hidden state."""
        expected = (self.input_channels, self.spatial_size, self.spatial_size)
        if spatial.ndim != 4 or tuple(spatial.shape[1:]) != expected:
            raise ValueError(
                f"spatial must have shape (B, {expected[0]}, {expected[1]}, {expected[2]}), "
                f"got {tuple(spatial.shape)}"
            )
        batch_size = int(spatial.shape[0])
        if tuple(hud_norm.shape) != (batch_size, self.hud_dim):
            raise ValueError(
                f"hud_norm must have shape {(batch_size, self.hud_dim)}, "
                f"got {tuple(hud_norm.shape)}"
            )
        if tuple(prev_action.shape) != (batch_size, self.prev_action_dim):
            raise ValueError(
                f"prev_action must have shape {(batch_size, self.prev_action_dim)}, "
                f"got {tuple(prev_action.shape)}"
            )
        if tuple(hidden.shape) != (1, batch_size, self.hidden_dim):
            raise ValueError(
                f"hidden must have shape {(1, batch_size, self.hidden_dim)}, "
                f"got {tuple(hidden.shape)}"
            )
        visual = self.encoder(spatial)
        gru_input = torch.cat([visual, hud_norm, prev_action], dim=-1)
        new_hidden = self.gru(gru_input, hidden[0]).unsqueeze(0)
        actor_params = self.actor(new_hidden[0])
        action = deterministic_action_from_params(
            self.dist_type, actor_params, self.policy_low, self.policy_high
        )
        return action, new_hidden


def export_inference_state_dict(model: nn.Module) -> dict[str, Any]:
    """Return a stripped float32 CPU payload with only encoder/gru/actor."""
    config_source = model.inference_config() if hasattr(model, "inference_config") else model.config
    config = normalize_inference_config(config_source)
    state_dict: dict[str, torch.Tensor] = {}
    for key, value in model.state_dict().items():
        if key.startswith(INFERENCE_STATE_PREFIXES):
            state_dict[key] = value.detach().to(device="cpu", dtype=torch.float32).clone()
    for prefix in INFERENCE_STATE_PREFIXES:
        if not any(key.startswith(prefix) for key in state_dict):
            raise ValueError(f"Model state_dict is missing inference weights for prefix {prefix!r}")
    if any(key.startswith("critic.") for key in state_dict):
        raise ValueError("Critic weights must not be exported for inference")
    return {"state_dict": state_dict, "config": config}


def save_inference_model(model: nn.Module, path: str | Path) -> Path:
    """Atomically save the stripped float32 inference checkpoint."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = export_inference_state_dict(model)
    tmp_path = dest.with_name(dest.name + ".tmp")
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, dest)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return dest


def load_inference_model(
    path: str | Path,
    device: str | torch.device = "cpu",
    config_overrides: Mapping[str, Any] | None = None,
) -> InferencePolicy:
    """Load a stripped inference checkpoint on CPU-safe float32 weights.

    Checkpoint config values take precedence over ``config_overrides`` and
    defaults so exported metadata is authoritative.
    """
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping) or "state_dict" not in payload or "config" not in payload:
        raise ValueError(f"Invalid inference checkpoint at {path}: expected state_dict and config")
    raw_config = payload["config"]
    if not isinstance(raw_config, Mapping):
        raise ValueError(f"Invalid inference config in {path}: expected a mapping")
    merged: dict[str, Any] = {}
    if config_overrides is not None:
        if not isinstance(config_overrides, Mapping):
            raise TypeError("config_overrides must be a mapping or None")
        merged.update(dict(config_overrides))
    merged.update(dict(raw_config))
    config = normalize_inference_config(merged)
    model = InferencePolicy(**config)
    state_dict = payload["state_dict"]
    if not isinstance(state_dict, Mapping):
        raise ValueError(f"Invalid state_dict in {path}")
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device=torch.device(device), dtype=torch.float32)
    model.eval()
    return model


__all__ = [
    "ActionDistribution",
    "ActStepOutput",
    "DIST_TYPES",
    "ENV_ACTION_DIM",
    "ImpalaEncoder",
    "ImpalaGruRppo",
    "InferencePolicy",
    "ResidualBlock",
    "SequenceOutput",
    "export_inference_state_dict",
    "load_inference_model",
    "normalize_inference_config",
    "save_inference_model",
]
