"""Compact R2-Dreamer networks, losses and inference export (no pixel decoder).

Components:
    * ``SpatialEncoder``: 4-layer stride-2 CNN (4x4 kernels, padding 1) with
      per-pixel channel LayerNorm + SiLU. ``4x64x64 -> 32x32 -> 16x16 -> 8x8
      -> 4x4``; flattened ``128*4*4 = 2048`` -> Linear -> 1024 visual embedding.
    * ``HudEncoder``: 2-layer MLP (7 -> 128 -> 128, SiLU). It expects physical
      HUD telemetry units and normalizes internally with the shared
      ``HUD_SCALE`` buffer, so trainer and inference agent cannot disagree.
    * ``Encoder``: spatial + HUD encoders, returns ``embed = [visual, hud]``
      (1024 + 128 = 1152).
    * ``WorldModel``: encoder + compact RSSM + reward/continue heads + a single
      Barlow Twins posterior projector. There is deliberately no decoder or
      transposed conv.
    * ``Actor`` (SquashedNormal tanh policy), ``Critic`` (twohot symlog), and
      ``R2DreamerInference`` (encoder + rssm + actor only) with stripped
      float32 checkpoint export / loading.

``rep_loss: r2dreamer`` enables the Barlow Twins redundancy-reduction loss
between the projected RSSM posterior state features and the detached encoder
embedding on all ``B * T`` tokens. ``rep_loss: dreamer`` disables it (DreamerV3
XS fallback inside the same codebase; still decoder-free, still KL balanced
with free bits).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from vision_racing.algos.compact_r2dreamer.rssm import CompactRSSM, RSSMState, kl_loss
from vision_racing.features.extractor import HUD_SCALE

ACTION_DIMS = {"2d_split": 2, "3d_raw": 3}
REP_LOSS_MODES = ("r2dreamer", "dreamer")
INFERENCE_FORMAT_VERSION = 1


@dataclass
class ModelConfig:
    """Model / inference configuration with defaults (read from a YAML dict)."""

    rep_loss: str = "r2dreamer"
    spatial_size: int = 64
    spatial_channels: int = 4
    action_mode: str = "2d_split"
    action_repeat: int = 2
    env_action_dim: int = 3
    cnn_channels: list[int] = field(default_factory=lambda: [32, 64, 64, 128])
    embed_dim: int = 1024
    hud_dim: int = 7
    hud_embed_dim: int = 128
    deter: int = 512
    stoch: int = 32
    classes: int = 16
    unimix: float = 0.01
    hidden_units: int = 256
    free_bits: float = 1.0
    kl_dyn_scale: float = 0.5
    kl_rep_scale: float = 0.1
    barlow_lambda: float = 0.0005
    r2_loss_coef: float = 0.05
    reward_bins: int = 255
    critic_bins: int = 255
    symlog_min: float = -20.0
    symlog_max: float = 20.0
    twohot_unimix: float = 0.01
    reward_loss_coef: float = 1.0
    continue_loss_coef: float = 1.0
    actor_log_std_min: float = -5.0
    actor_log_std_max: float = 2.0
    use_layernorm: bool = False
    project_dyn_inputs: bool = False

    def __post_init__(self) -> None:
        if self.rep_loss not in REP_LOSS_MODES:
            raise ValueError(f"rep_loss must be one of {REP_LOSS_MODES}, got {self.rep_loss!r}")
        if self.action_mode not in ACTION_DIMS:
            raise ValueError(
                f"action_mode must be one of {tuple(ACTION_DIMS)}, got {self.action_mode!r}"
            )
        self.cnn_channels = [int(c) for c in self.cnn_channels]
        if len(self.cnn_channels) != 4 or any(c < 1 for c in self.cnn_channels):
            raise ValueError(f"cnn_channels must be 4 positive ints, got {self.cnn_channels}")
        if self.spatial_size < 16 or self.spatial_size % 16 != 0:
            raise ValueError(
                f"spatial_size must be a positive multiple of 16, got {self.spatial_size}"
            )
        if self.spatial_channels != 4:
            raise ValueError(
                f"spatial_channels must be 4 (RGB + Sobel), got {self.spatial_channels}"
            )
        if self.hud_dim != int(len(HUD_SCALE)):
            raise ValueError(
                f"hud_dim must match HUD_SCALE length {len(HUD_SCALE)}, got {self.hud_dim}"
            )
        if self.action_repeat < 1:
            raise ValueError(f"action_repeat must be >= 1, got {self.action_repeat}")
        if self.env_action_dim != 3:
            raise ValueError(f"env_action_dim must be 3, got {self.env_action_dim}")
        positive = (
            "embed_dim",
            "hud_embed_dim",
            "deter",
            "stoch",
            "classes",
            "hidden_units",
        )
        for name in positive:
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}")
        if self.classes < 2:
            raise ValueError(f"classes must be >= 2, got {self.classes}")
        if not 0.0 <= float(self.unimix) < 1.0:
            raise ValueError(f"unimix must be in [0, 1), got {self.unimix}")
        if not 0.0 <= float(self.twohot_unimix) < 1.0:
            raise ValueError(f"twohot_unimix must be in [0, 1), got {self.twohot_unimix}")
        if int(self.reward_bins) < 2 or int(self.critic_bins) < 2:
            raise ValueError("reward_bins and critic_bins must be >= 2")
        if float(self.symlog_max) <= float(self.symlog_min):
            raise ValueError("symlog_max must be greater than symlog_min")
        if float(self.free_bits) < 0.0:
            raise ValueError(f"free_bits must be >= 0, got {self.free_bits}")
        if float(self.kl_dyn_scale) < 0.0 or float(self.kl_rep_scale) < 0.0:
            raise ValueError("kl_dyn_scale and kl_rep_scale must be >= 0")
        if float(self.barlow_lambda) < 0.0 or float(self.r2_loss_coef) < 0.0:
            raise ValueError("barlow_lambda and r2_loss_coef must be >= 0")
        if float(self.reward_loss_coef) < 0.0 or float(self.continue_loss_coef) < 0.0:
            raise ValueError("reward_loss_coef and continue_loss_coef must be >= 0")
        if float(self.actor_log_std_min) >= float(self.actor_log_std_max):
            raise ValueError("actor_log_std_min must be less than actor_log_std_max")

    @property
    def action_dim(self) -> int:
        return ACTION_DIMS[self.action_mode]

    @property
    def state_dim(self) -> int:
        return int(self.deter) + int(self.stoch) * int(self.classes)

    @property
    def stoch_flat_dim(self) -> int:
        return int(self.stoch) * int(self.classes)

    @property
    def total_embed_dim(self) -> int:
        return int(self.embed_dim) + int(self.hud_embed_dim)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | ModelConfig | None) -> ModelConfig:
        """Build a config from a mapping; unknown keys (trainer keys) are ignored."""
        if data is None:
            return cls()
        if isinstance(data, ModelConfig):
            return cls.from_dict(data.to_dict())
        if not isinstance(data, Mapping):
            raise TypeError(f"ModelConfig.from_dict expects a mapping, got {type(data).__name__}")
        int_keys = {
            "spatial_size",
            "spatial_channels",
            "action_repeat",
            "env_action_dim",
            "embed_dim",
            "hud_dim",
            "hud_embed_dim",
            "deter",
            "stoch",
            "classes",
            "hidden_units",
            "reward_bins",
            "critic_bins",
        }
        float_keys = {
            "unimix",
            "free_bits",
            "kl_dyn_scale",
            "kl_rep_scale",
            "barlow_lambda",
            "r2_loss_coef",
            "symlog_min",
            "symlog_max",
            "twohot_unimix",
            "reward_loss_coef",
            "continue_loss_coef",
            "actor_log_std_min",
            "actor_log_std_max",
        }
        known = {f.name for f in fields(cls)}
        kwargs: dict[str, Any] = {}
        for key, value in data.items():
            if key not in known:
                continue
            if key in int_keys:
                kwargs[key] = int(value)
            elif key in float_keys:
                kwargs[key] = float(value)
            elif key == "cnn_channels":
                kwargs[key] = [int(c) for c in value]
            elif key in ("rep_loss", "action_mode"):
                kwargs[key] = str(value)
            elif key in ("use_layernorm", "project_dyn_inputs"):
                kwargs[key] = bool(value)
            else:
                kwargs[key] = value
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        """Return a primitive (torch.load weights_only safe) config dict."""
        raw = asdict(self)
        out: dict[str, Any] = {}
        for key, value in raw.items():
            if key == "cnn_channels":
                out[key] = [int(c) for c in value]
            elif isinstance(value, (int, float, str, bool)):
                out[key] = value
            else:
                out[key] = value
        return out


class ChannelLayerNorm(nn.Module):
    """LayerNorm over the channel axis per spatial location for (B, C, H, W)."""

    def __init__(self, channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.channels = int(channels)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.channels))
        self.bias = nn.Parameter(torch.zeros(self.channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != self.channels:
            raise ValueError(f"Expected (B, {self.channels}, H, W), got {tuple(x.shape)}")
        dtype = x.dtype
        xf = x.float()
        mean = xf.mean(dim=1, keepdim=True)
        var = xf.var(dim=1, keepdim=True, unbiased=False)
        norm = (xf - mean) * torch.rsqrt(var + self.eps)
        out = norm * self.weight.float().view(1, -1, 1, 1)
        out = out + self.bias.float().view(1, -1, 1, 1)
        return out.to(dtype)


class SpatialEncoder(nn.Module):
    """4-layer stride-2 CNN -> Linear visual embedding (decoder-free)."""

    def __init__(
        self,
        in_channels: int = 4,
        channels: tuple[int, ...] | list[int] = (32, 64, 64, 128),
        embed_dim: int = 1024,
        spatial_size: int = 64,
        kernel_size: int = 4,
    ) -> None:
        super().__init__()
        channels = [int(c) for c in channels]
        if len(channels) != 4:
            raise ValueError(f"Expected 4 conv layers, got {len(channels)}")
        if spatial_size < 16 or spatial_size % 16 != 0:
            raise ValueError(f"spatial_size must be positive multiple of 16, got {spatial_size}")
        self.in_channels = int(in_channels)
        self.spatial_size = int(spatial_size)
        self.embed_dim = int(embed_dim)
        self.out_size = self.spatial_size // 16
        layers: list[nn.Module] = []
        c_in = self.in_channels
        for c_out in channels:
            layers.extend(
                [
                    nn.Conv2d(c_in, c_out, kernel_size=kernel_size, stride=2, padding=1),
                    ChannelLayerNorm(c_out),
                    nn.SiLU(),
                ]
            )
            c_in = c_out
        self.conv = nn.Sequential(*layers)
        self.out_channels = channels[-1]
        self.flatten_dim = self.out_channels * self.out_size * self.out_size
        self.fc = nn.Linear(self.flatten_dim, self.embed_dim)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected (B, C, H, W) spatial input, got {tuple(x.shape)}")
        if x.shape[1] != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} channels, got {x.shape[1]}")
        if x.shape[2:] != (self.spatial_size, self.spatial_size):
            raise ValueError(
                f"Expected spatial size {(self.spatial_size, self.spatial_size)}, "
                f"got {tuple(x.shape[2:])}"
            )
        return self.conv(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.forward_features(x)
        return self.fc(h.flatten(1))


class HudEncoder(nn.Module):
    """2-layer MLP 7 -> 128 -> 128 (SiLU) on HUD telemetry.

    Expects physical HUD units (as returned by the shared feature extractor)
    and normalizes internally by the non-persistent ``hud_scale`` buffer built
    from the shared ``HUD_SCALE``.
    """

    def __init__(self, hud_dim: int = 7, hud_embed_dim: int = 128) -> None:
        super().__init__()
        if hud_dim != int(len(HUD_SCALE)):
            raise ValueError(f"hud_dim must be {len(HUD_SCALE)}, got {hud_dim}")
        self.hud_dim = int(hud_dim)
        self.hud_embed_dim = int(hud_embed_dim)
        scale = torch.as_tensor(HUD_SCALE, dtype=torch.float32)
        self.register_buffer("hud_scale", scale, persistent=False)
        self.fc1 = nn.Linear(self.hud_dim, self.hud_embed_dim)
        self.fc2 = nn.Linear(self.hud_embed_dim, self.hud_embed_dim)

    def forward(self, hud: torch.Tensor) -> torch.Tensor:
        if hud.ndim < 1 or hud.shape[-1] != self.hud_dim:
            raise ValueError(f"Expected HUD with last dim {self.hud_dim}, got {tuple(hud.shape)}")
        x = hud.float() / self.hud_scale
        x = F.silu(self.fc1(x))
        return F.silu(self.fc2(x))


class Encoder(nn.Module):
    """Spatial + HUD encoder returning ``embed = [visual, hud_embed]``."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.spatial_size = config.spatial_size
        self.visual_dim = config.embed_dim
        self.hud_embed_dim = config.hud_embed_dim
        self.embed_dim = config.total_embed_dim
        self.spatial = SpatialEncoder(
            in_channels=config.spatial_channels,
            channels=config.cnn_channels,
            embed_dim=config.embed_dim,
            spatial_size=config.spatial_size,
        )
        self.hud = HudEncoder(hud_dim=config.hud_dim, hud_embed_dim=config.hud_embed_dim)

    def forward(self, spatial: torch.Tensor, hud: torch.Tensor) -> dict[str, torch.Tensor]:
        if spatial.ndim < 4 or spatial.shape[-2:] != (self.spatial_size, self.spatial_size):
            raise ValueError(
                f"Expected spatial (..., 4, {self.spatial_size}, {self.spatial_size}), "
                f"got {tuple(spatial.shape)}"
            )
        if spatial.shape[0] != hud.shape[0]:
            raise ValueError(
                f"Batch mismatch between spatial {spatial.shape[0]} and hud {hud.shape[0]}"
            )
        visual = self.spatial(spatial)
        hud_embed = self.hud(hud)
        embed = torch.cat([visual, hud_embed], dim=-1)
        return {"embed": embed, "visual": visual, "hud_embed": hud_embed}


def _build_mlp(
    in_dim: int,
    hidden_units: int,
    out_dim: int,
    hidden_layers: int = 2,
    use_layernorm: bool = False,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    d_in = int(in_dim)
    for _ in range(hidden_layers):
        layers.append(nn.Linear(d_in, hidden_units))
        if use_layernorm:
            layers.append(nn.LayerNorm(hidden_units))
        layers.append(nn.SiLU())
        d_in = hidden_units
    layers.append(nn.Linear(d_in, out_dim))
    return nn.Sequential(*layers)


class RewardHead(nn.Module):
    """Twohot reward predictor: state_dim -> 256 -> 256 -> reward_bins logits."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.bins = config.reward_bins
        self.net = _build_mlp(
            config.state_dim,
            config.hidden_units,
            config.reward_bins,
            use_layernorm=config.use_layernorm,
        )

    def forward(self, state_features: torch.Tensor) -> torch.Tensor:
        return self.net(state_features.float()).float()


class ContinueHead(nn.Module):
    """Bernoulli episode-continuation predictor (returns logits of shape (...))."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.net = _build_mlp(
            config.state_dim,
            config.hidden_units,
            1,
            use_layernorm=config.use_layernorm,
        )

    def forward(self, state_features: torch.Tensor) -> torch.Tensor:
        return self.net(state_features.float()).float().squeeze(-1)


class Critic(nn.Module):
    """Twohot symlog lambda-return critic: state_dim -> 256 -> 256 -> bins logits."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.bins = config.critic_bins
        self.net = _build_mlp(
            config.state_dim,
            config.hidden_units,
            config.critic_bins,
            use_layernorm=config.use_layernorm,
        )

    def forward(self, state_features: torch.Tensor) -> torch.Tensor:
        return self.net(state_features.float()).float()


class Projector(nn.Module):
    """Single direct linear Barlow Twins posterior projector (state_dim -> total_embed_dim)."""

    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.hidden_dim = int(hidden_dim)
        self.net = nn.Linear(self.in_dim, self.out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.float())


class SquashedNormal:
    """Diagonal Gaussian transformed by ``tanh`` to bounded actions in (-1, 1).

    ``mean`` and ``log_std`` are float32 tensors of shape ``(..., action_dim)``.
    ``log_prob`` includes the tanh Jacobian using the numerically stable
    identity ``log(1 - tanh(u)^2) = 2 * (log 2 - u - softplus(-2u))``.
    ``entropy`` uses the exact diagonal Normal entropy as a tractable
    approximation (it ignores the tanh Jacobian term), which is the standard
    practical choice for squashed Gaussian policies.
    """

    def __init__(self, mean: torch.Tensor, log_std: torch.Tensor, eps: float = 1e-6) -> None:
        self.mean = mean.float()
        self.log_std = log_std.float()
        self.std = torch.exp(self.log_std)
        self.eps = float(eps)

    def rsample(self, generator: torch.Generator | None = None) -> torch.Tensor:
        noise = torch.randn(
            self.mean.shape,
            generator=generator,
            device=self.mean.device,
            dtype=self.mean.dtype,
        )
        return torch.tanh(self.mean + self.std * noise)

    def mode(self) -> torch.Tensor:
        return torch.tanh(self.mean)

    def log_prob(self, action: torch.Tensor) -> torch.Tensor:
        a = action.float()
        a_clamped = torch.clamp(a, -1.0 + self.eps, 1.0 - self.eps)
        u = 0.5 * (torch.log1p(a_clamped) - torch.log1p(-a_clamped))
        base = -0.5 * ((u - self.mean) / self.std) ** 2 - self.log_std
        base = base - 0.5 * math.log(2.0 * math.pi)
        log_det = 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
        return (base - log_det).sum(dim=-1)

    def entropy(self) -> torch.Tensor:
        return (0.5 * (math.log(2.0 * math.pi) + 1.0) + self.log_std).sum(dim=-1)


class Actor(nn.Module):
    """SquashedNormal policy: state_dim -> 256 -> 256 -> (mean, log_std)."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.action_dim = config.action_dim
        self.log_std_min = float(config.actor_log_std_min)
        self.log_std_max = float(config.actor_log_std_max)
        self.net = _build_mlp(
            config.state_dim,
            config.hidden_units,
            2 * self.action_dim,
            use_layernorm=config.use_layernorm,
        )

    def forward(self, state_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.net(state_features.float()).float()
        mean = out[..., : self.action_dim]
        log_std = out[..., self.action_dim :]
        mean = 2.5 * torch.tanh(mean / 2.5)
        log_std = self.log_std_min + 0.5 * (self.log_std_max - self.log_std_min) * (
            torch.tanh(log_std) + 1.0
        )
        return mean, log_std

    def distribution(self, state_features: torch.Tensor) -> SquashedNormal:
        mean, log_std = self.forward(state_features)
        return SquashedNormal(mean, log_std)

    def mode(self, state_features: torch.Tensor) -> torch.Tensor:
        mean, _ = self.forward(state_features)
        return torch.tanh(mean)

    def rsample(
        self, state_features: torch.Tensor, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        return self.distribution(state_features).rsample(generator=generator)


class WorldModel(nn.Module):
    """Training-time world model (encoder, RSSM, reward/continue heads, projectors)."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.encoder = Encoder(config)
        self.rssm = CompactRSSM(
            embed_dim=config.total_embed_dim,
            deter=config.deter,
            stoch=config.stoch,
            classes=config.classes,
            hidden_units=config.hidden_units,
            unimix=config.unimix,
            env_action_dim=config.env_action_dim,
            use_layernorm=config.use_layernorm,
            project_dyn_inputs=config.project_dyn_inputs,
        )
        self.reward_head = RewardHead(config)
        self.continue_head = ContinueHead(config)
        self.posterior_projector = Projector(
            config.state_dim,
            config.total_embed_dim,
            hidden_dim=config.hidden_units,
        )

    def encode(self, spatial: torch.Tensor, hud: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.encoder(spatial, hud)

    def initial_state(
        self, batch_size: int, device: torch.device | str | None = None
    ) -> RSSMState:
        return self.rssm.initial_state(batch_size, device=device)


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.expm1(torch.abs(x))


def twohot_bin_centers(
    bins: int,
    symlog_min: float,
    symlog_max: float,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Uniformly spaced bin centers in symlog space over ``[symlog_min, symlog_max]``."""
    return torch.linspace(
        float(symlog_min), float(symlog_max), int(bins), device=device, dtype=dtype
    )


def twohot_encode(
    targets: torch.Tensor,
    bins: int = 255,
    symlog_min: float = -20.0,
    symlog_max: float = 20.0,
) -> torch.Tensor:
    """Encode scalar targets into twohot soft labels over symlog-spaced bins.

    Targets are transformed with ``symlog``, clamped to ``[symlog_min,
    symlog_max]``, and linearly interpolated between the two nearest bin centers
    (uniformly spaced in symlog space). Returns float32 ``(*targets.shape, bins)``.
    """
    if bins < 2:
        raise ValueError(f"bins must be >= 2, got {bins}")
    if symlog_max <= symlog_min:
        raise ValueError("symlog_max must be greater than symlog_min")
    t = targets.float()
    y = torch.clamp(symlog(t), float(symlog_min), float(symlog_max))
    pos = (y - float(symlog_min)) / (float(symlog_max) - float(symlog_min)) * float(bins - 1)
    lower = torch.floor(pos).long().clamp(0, bins - 2)
    upper = lower + 1
    w_upper = (pos - lower.float()).clamp(0.0, 1.0)
    out = torch.zeros(*t.shape, bins, device=t.device, dtype=torch.float32)
    out.scatter_add_(-1, lower.unsqueeze(-1), (1.0 - w_upper).unsqueeze(-1))
    out.scatter_add_(-1, upper.unsqueeze(-1), w_upper.unsqueeze(-1))
    return out


def twohot_expect(
    logits: torch.Tensor,
    bins: int = 255,
    symlog_min: float = -20.0,
    symlog_max: float = 20.0,
) -> torch.Tensor:
    """Decode twohot logits via ``symexp`` of the probability-weighted bin centers."""
    probs = torch.softmax(logits.float(), dim=-1)
    centers = twohot_bin_centers(bins, symlog_min, symlog_max, device=logits.device)
    return symexp(torch.sum(probs * centers, dim=-1))


def twohot_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    bins: int = 255,
    symlog_min: float = -20.0,
    symlog_max: float = 20.0,
    unimix: float = 0.01,
) -> torch.Tensor:
    """Unreduced twohot cross-entropy between logits ``(..., bins)`` and targets.

    Targets are detached and encoded as symlog twohot labels, optionally smoothed
    with ``unimix`` (DreamerV3 uses 1%). Returns per-target-element loss with
    shape ``targets.shape``.
    """
    if unimix < 0.0 or unimix >= 1.0:
        raise ValueError(f"unimix must be in [0, 1), got {unimix}")
    labels = twohot_encode(
        targets.detach(), bins=bins, symlog_min=symlog_min, symlog_max=symlog_max
    )
    if unimix > 0.0:
        labels = (1.0 - float(unimix)) * labels + float(unimix) / float(bins)
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    return -torch.sum(labels * log_probs, dim=-1)


def barlow_twins_loss(
    z_a: torch.Tensor,
    z_b: torch.Tensor,
    lambda_: float = 0.005,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Barlow Twins redundancy-reduction loss between two projected views.

    Computes the normalized cross-correlation matrix ``C`` over the token
    dimension (e.g. ``B*(T-1)`` tokens)::

        loss = sum_i (1 - C_ii)^2 + lambda * sum_{i != j} C_ij^2

    Invariance pulls diagonal entries to 1, redundancy reduction pushes
    off-diagonal entries to 0. Computed in float32.
    """
    if z_a.ndim != 2 or z_b.ndim != 2:
        raise ValueError(f"Expected (N, D) tensors, got {tuple(z_a.shape)} and {tuple(z_b.shape)}")
    if z_a.shape != z_b.shape:
        raise ValueError(f"View shapes differ: {tuple(z_a.shape)} vs {tuple(z_b.shape)}")
    if lambda_ < 0.0:
        raise ValueError(f"lambda_ must be >= 0, got {lambda_}")
    za = z_a.float()
    zb = z_b.float()
    n = float(za.shape[0])
    za = za - za.mean(dim=0, keepdim=True)
    zb = zb - zb.mean(dim=0, keepdim=True)
    za = za / torch.sqrt(za.pow(2).mean(dim=0, keepdim=True) + eps)
    zb = zb / torch.sqrt(zb.pow(2).mean(dim=0, keepdim=True) + eps)
    cross = (za.transpose(0, 1) @ zb) / max(n, 1.0)
    diag = torch.diagonal(cross)
    on_diag = torch.sum((diag - 1.0).pow(2))
    off_diag = torch.sum(cross * cross) - torch.sum(diag.pow(2))
    return on_diag + float(lambda_) * off_diag


def map_policy_action_torch(action: torch.Tensor, action_mode: str = "2d_split") -> torch.Tensor:
    """Differentiable torch equivalent of ``vision_racing.envs.wrappers.map_policy_action``.

    ``2d_split``: ``[steer, accel]`` in [-1, 1]^2 -> ``[steer, relu(accel), relu(-accel)]``.
    ``3d_raw``: ``[steer, gas, brake]`` clipped to [-1, 1] x [0, 1] x [0, 1].
    Returns a float32 tensor of shape ``(..., 3)``.
    """
    if action_mode not in ACTION_DIMS:
        raise ValueError(
            f"Unknown action_mode {action_mode!r}; expected one of {tuple(ACTION_DIMS)}"
        )
    a = action.float()
    if action_mode == "2d_split":
        if a.shape[-1] != 2:
            raise ValueError(f"2d_split expects last dim 2, got {tuple(a.shape)}")
        steer = a[..., 0].clamp(-1.0, 1.0)
        accel = a[..., 1].clamp(-1.0, 1.0)
        gas = torch.relu(accel)
        brake = torch.relu(-accel)
        out = torch.stack([steer, gas, brake], dim=-1)
    else:
        if a.shape[-1] != 3:
            raise ValueError(f"3d_raw expects last dim 3, got {tuple(a.shape)}")
        steer = a[..., 0].clamp(-1.0, 1.0)
        gas = a[..., 1].clamp(0.0, 1.0)
        brake = a[..., 2].clamp(0.0, 1.0)
        out = torch.stack([steer, gas, brake], dim=-1)
    return out.float()


def r2_redundancy_loss(
    world_model: WorldModel,
    posterior_features: torch.Tensor,
    encoder_embed: torch.Tensor,
    lambda_: float,
) -> torch.Tensor:
    """R2-Dreamer Barlow Twins loss between projected posterior and detached embed.

    Pairs the single ``posterior_projector(feat)`` branch with ``embed.detach()``
    over all tokens in the leading dimensions, matching the official R2-Dreamer
    alignment and preventing co-adaptation collapse through the encoder target.
    """
    if posterior_features.shape[:-1] != encoder_embed.shape[:-1]:
        raise ValueError(
            "posterior_features and encoder_embed must share leading dimensions, got "
            f"{tuple(posterior_features.shape)} and {tuple(encoder_embed.shape)}"
        )
    tokens = int(posterior_features.numel() // posterior_features.shape[-1])
    posterior_tokens = posterior_features.reshape(tokens, posterior_features.shape[-1])
    embed_tokens = encoder_embed.reshape(tokens, encoder_embed.shape[-1]).detach()
    z_posterior = world_model.posterior_projector(posterior_tokens)
    return barlow_twins_loss(z_posterior, embed_tokens, lambda_=lambda_)


def world_model_loss(
    world_model: WorldModel,
    spatial: torch.Tensor,
    hud: torch.Tensor,
    actions: torch.Tensor,
    rewards: torch.Tensor,
    dones: torch.Tensor,
    config: ModelConfig | None = None,
    generator: torch.Generator | None = None,
    return_aux: bool = False,
) -> dict[str, torch.Tensor] | tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Compute the decoder-free world-model loss over a sampled sequence batch.

    Alignment (documented once, used everywhere):

    * ``spatial``: ``(B, T, 4, S, S)`` float32; ``hud``: ``(B, T, 7)`` physical.
    * ``actions``, ``rewards``, ``dones``: ``(B, T-1, ...)`` where index ``t``
      is the environment action applied at obs[t], reward received, and done
      flag; obs[t+1] is the next observation (the terminal observation for the
      final transition of an episode, stored explicitly in replay).
    * Posterior state ``s_0 = obs_step(initial_state, zero_action, embed_0)`` and
      ``s_t = obs_step(s_{t-1}, actions[t-1], embed_t)`` for ``t = 1..T-1``.
    * ``reward_head(s_{t+1})`` predicts ``rewards[t]`` and
      ``continue_head(s_{t+1})`` predicts ``1 - dones[t]`` for ``t = 0..T-2``.
    * KL balancing uses all ``T`` posterior/prior steps.
    * In ``r2dreamer`` mode the Barlow Twins loss pairs the projected posterior
      state features with the detached encoder embedding over all ``B*T`` tokens.
      In ``dreamer`` mode the Barlow term is exactly zero and the projector is
      not executed.

    Total loss: ``kl_total + reward_loss_coef * reward + continue_loss_coef *
    continue + r2_loss_coef * barlow`` (the KL scales are applied inside
    ``kl_loss``). All components are scalar float32 tensors.
    """
    cfg = config if config is not None else world_model.config
    if cfg.rep_loss not in REP_LOSS_MODES:
        raise ValueError(f"rep_loss must be one of {REP_LOSS_MODES}, got {cfg.rep_loss!r}")
    if spatial.ndim != 5:
        raise ValueError(f"Expected spatial (B, T, C, S, S), got {tuple(spatial.shape)}")
    batch, length = int(spatial.shape[0]), int(spatial.shape[1])
    if length < 2:
        raise ValueError(f"batch_length must be >= 2, got {length}")
    if hud.ndim != 3 or hud.shape[:2] != (batch, length):
        raise ValueError(f"Expected hud (B, T, 7), got {tuple(hud.shape)}")
    if actions.ndim != 3 or actions.shape[:2] != (batch, length - 1):
        raise ValueError(f"Expected actions (B, T-1, 3), got {tuple(actions.shape)}")
    if rewards.ndim != 2 or rewards.shape != (batch, length - 1):
        raise ValueError(f"Expected rewards (B, T-1), got {tuple(rewards.shape)}")
    if dones.ndim != 2 or dones.shape != (batch, length - 1):
        raise ValueError(f"Expected dones (B, T-1), got {tuple(dones.shape)}")
    device = spatial.device
    flat_spatial = spatial.reshape(batch * length, *spatial.shape[2:])
    flat_hud = hud.reshape(batch * length, hud.shape[-1])
    encoded = world_model.encoder(flat_spatial, flat_hud)
    embed = encoded["embed"].reshape(batch, length, -1)

    rssm = world_model.rssm
    state = rssm.initial_state(batch, device=device)
    zero_action = torch.zeros(batch, cfg.env_action_dim, device=device, dtype=torch.float32)
    prior_list: list[torch.Tensor] = []
    post_list: list[torch.Tensor] = []
    feature_list: list[torch.Tensor] = []
    deter_list: list[torch.Tensor] = []
    stoch_list: list[torch.Tensor] = []
    for t in range(length):
        act = zero_action if t == 0 else actions[:, t - 1].float()
        state, prior_probs_t, post_probs_t = rssm.obs_step(
            state,
            act,
            embed[:, t],
            deterministic=False,
            generator=generator,
        )
        prior_list.append(prior_probs_t)
        post_list.append(post_probs_t)
        feature_list.append(state.features())
        deter_list.append(state.deter.detach())
        stoch_list.append(state.stoch.detach())
    features = torch.stack(feature_list, dim=1)
    prior_probs = torch.stack(prior_list, dim=1)
    post_probs = torch.stack(post_list, dim=1)
    pred_features = features[:, 1:]

    reward_logits = world_model.reward_head(pred_features)
    continue_logits = world_model.continue_head(pred_features)
    reward_loss = twohot_cross_entropy(
        reward_logits,
        rewards,
        bins=cfg.reward_bins,
        symlog_min=cfg.symlog_min,
        symlog_max=cfg.symlog_max,
        unimix=cfg.twohot_unimix,
    ).mean()
    continue_target = 1.0 - dones.float()
    continue_loss = F.binary_cross_entropy_with_logits(continue_logits, continue_target)
    kl = kl_loss(
        post_probs,
        prior_probs,
        free_bits=cfg.free_bits,
        dyn_scale=cfg.kl_dyn_scale,
        rep_scale=cfg.kl_rep_scale,
    )
    if cfg.rep_loss == "r2dreamer":
        barlow_loss = r2_redundancy_loss(
            world_model, features, embed, lambda_=cfg.barlow_lambda
        )
        barlow_weighted = cfg.r2_loss_coef * barlow_loss
    else:
        barlow_loss = torch.zeros((), device=device, dtype=torch.float32)
        barlow_weighted = barlow_loss

    reward_weighted = cfg.reward_loss_coef * reward_loss
    continue_weighted = cfg.continue_loss_coef * continue_loss
    total = kl["total"] + reward_weighted + continue_weighted + barlow_weighted
    losses = {
        "total": total,
        "kl_dyn": kl["dyn_kl"],
        "kl_rep": kl["rep_kl"],
        "kl_total": kl["total"],
        "reward": reward_loss,
        "continue": continue_loss,
        "barlow": barlow_loss,
        "barlow_weighted": barlow_weighted,
        "reward_weighted": reward_weighted,
        "continue_weighted": continue_weighted,
    }
    if return_aux:
        aux = {
            "last_state": state.detach(),
            "deter_seq": torch.stack(deter_list, dim=1),
            "stoch_seq": torch.stack(stoch_list, dim=1),
            "features": features,
            "prior_probs": prior_probs,
            "post_probs": post_probs,
        }
        return losses, aux
    return losses


class R2DreamerInference(nn.Module):
    """Inference-only model containing ONLY encoder, rssm and actor."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.encoder = Encoder(config)
        self.rssm = CompactRSSM(
            embed_dim=config.total_embed_dim,
            deter=config.deter,
            stoch=config.stoch,
            classes=config.classes,
            hidden_units=config.hidden_units,
            unimix=config.unimix,
            env_action_dim=config.env_action_dim,
            use_layernorm=config.use_layernorm,
            project_dyn_inputs=config.project_dyn_inputs,
        )
        self.actor = Actor(config)

    @property
    def config_dict(self) -> dict[str, Any]:
        return self.config.to_dict()

    def initial_state(
        self, batch_size: int = 1, device: torch.device | str | None = None
    ) -> RSSMState:
        return self.rssm.initial_state(batch_size, device=device)

    def act(
        self,
        spatial: torch.Tensor,
        hud: torch.Tensor,
        state: RSSMState,
        prev_action: torch.Tensor,
        deterministic: bool = True,
    ) -> tuple[RSSMState, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run one inference step: encode -> posterior obs_step -> actor mode.

        Callers should wrap this in ``torch.inference_mode()``. Returns
        ``(next_state, policy_action, prior_probs, post_probs)``.
        """
        encoded = self.encoder(spatial, hud)
        next_state, prior_probs, post_probs = self.rssm.obs_step(
            state, prev_action, encoded["embed"], deterministic=deterministic
        )
        policy_action = self.actor.mode(next_state.features())
        return next_state, policy_action, prior_probs, post_probs


def count_parameters(module: nn.Module, trainable_only: bool = False) -> int:
    return int(
        sum(p.numel() for p in module.parameters() if (p.requires_grad or not trainable_only))
    )


INFERENCE_MODULE_PREFIXES = ("encoder", "rssm", "actor")


def _strip_module_state_dict(module: nn.Module, prefix: str) -> dict[str, torch.Tensor]:
    stripped: dict[str, torch.Tensor] = {}
    for key, value in module.state_dict().items():
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"Unexpected non-tensor state entry {key!r}")
        stripped[f"{prefix}.{key}"] = value.detach().to(device="cpu", dtype=torch.float32).clone()
    return stripped


def export_inference_state_dict(
    world_model: WorldModel,
    actor: Actor,
    config: ModelConfig | Mapping[str, Any],
) -> dict[str, Any]:
    """Return a stripped inference checkpoint dict with only encoder/rssm/actor.

    Layout::

        {
            "format_version": 1,
            "config": {...primitive ModelConfig fields...},
            "state_dict": {
                "encoder.<key>": float32 CPU tensor,
                "rssm.<key>": float32 CPU tensor,
                "actor.<key>": float32 CPU tensor,
            },
        }

    Critics, target critic, reward/continue heads, projectors, optimizers and
    compile wrappers are never included. Every state dict tensor is cloned to
    CPU float32, and the payload is compatible with ``torch.load(...,
    map_location="cpu", weights_only=True)``.
    """
    cfg = config if isinstance(config, ModelConfig) else ModelConfig.from_dict(config)
    wm = getattr(world_model, "_orig_mod", world_model)
    act = getattr(actor, "_orig_mod", actor)
    flat_state: dict[str, torch.Tensor] = {}
    flat_state.update(_strip_module_state_dict(wm.encoder, "encoder"))
    flat_state.update(_strip_module_state_dict(wm.rssm, "rssm"))
    flat_state.update(_strip_module_state_dict(act, "actor"))
    return {
        "format_version": INFERENCE_FORMAT_VERSION,
        "config": cfg.to_dict(),
        "state_dict": flat_state,
    }


def save_inference_checkpoint(
    path: str | Path,
    world_model: WorldModel,
    actor: Actor,
    config: ModelConfig | Mapping[str, Any],
) -> Path:
    payload = export_inference_state_dict(world_model, actor, config)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    return out_path


def load_inference_model(
    path: str | Path, device: str | torch.device = "cpu"
) -> R2DreamerInference:
    """Load a stripped inference checkpoint on CPU with ``weights_only=True``.

    Returns an eval-mode, float32 ``R2DreamerInference`` (encoder + rssm +
    actor) on ``device`` with all parameters frozen.
    """
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid inference checkpoint (expected dict): {path}")
    required = {"config", "state_dict"}
    missing = required - set(payload.keys())
    if missing:
        raise ValueError(f"Inference checkpoint missing keys: {sorted(missing)}")
    extra = set(payload.keys()) - required - {"format_version"}
    if extra:
        raise ValueError(f"Inference checkpoint has unexpected keys: {sorted(extra)}")
    if not isinstance(payload["config"], Mapping):
        raise ValueError("Inference checkpoint config must be a mapping")
    state = payload["state_dict"]
    if not isinstance(state, dict) or not state:
        raise ValueError("Inference checkpoint state_dict must be a non-empty dict")
    grouped: dict[str, dict[str, torch.Tensor]] = {p: {} for p in INFERENCE_MODULE_PREFIXES}
    for key, value in state.items():
        if not isinstance(key, str) or "." not in key:
            raise ValueError(f"Invalid inference state_dict key: {key!r}")
        prefix, rest = key.split(".", 1)
        if prefix not in grouped:
            raise ValueError(
                f"Unexpected module prefix {prefix!r} in inference checkpoint "
                f"(allowed: {INFERENCE_MODULE_PREFIXES})"
            )
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"Inference state_dict entry {key!r} is not a tensor")
        grouped[prefix][rest] = value
    for prefix in INFERENCE_MODULE_PREFIXES:
        if not grouped[prefix]:
            raise ValueError(f"Inference checkpoint is missing {prefix!r} weights")
    config = ModelConfig.from_dict(payload["config"])
    model = R2DreamerInference(config)
    model.encoder.load_state_dict(grouped["encoder"], strict=True)
    model.rssm.load_state_dict(grouped["rssm"], strict=True)
    model.actor.load_state_dict(grouped["actor"], strict=True)
    model.to(device=device, dtype=torch.float32)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


__all__ = [
    "ACTION_DIMS",
    "Actor",
    "ChannelLayerNorm",
    "ContinueHead",
    "Critic",
    "Encoder",
    "HudEncoder",
    "INFERENCE_MODULE_PREFIXES",
    "ModelConfig",
    "Projector",
    "R2DreamerInference",
    "REP_LOSS_MODES",
    "RewardHead",
    "SpatialEncoder",
    "SquashedNormal",
    "WorldModel",
    "barlow_twins_loss",
    "count_parameters",
    "export_inference_state_dict",
    "load_inference_model",
    "map_policy_action_torch",
    "r2_redundancy_loss",
    "save_inference_checkpoint",
    "symexp",
    "symlog",
    "twohot_bin_centers",
    "twohot_cross_entropy",
    "twohot_encode",
    "twohot_expect",
    "world_model_loss",
]
