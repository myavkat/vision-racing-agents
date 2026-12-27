"""Compact categorical RSSM for Compact R2-Dreamer (no pixel decoder).

The recurrent state is ``RSSMState(deter, stoch)``:

* ``deter``: ``(B, deter_size)`` float32 deterministic GRU state.
* ``stoch``: ``(B, stoch_size, num_classes)`` float32 categorical state. During
  training it is a straight-through one-hot sample; during deterministic
  inference it holds the posterior probabilities.

Dynamics / transition equations (``action`` is always the mapped 3D clipped
environment action):

    deter_new    = GRUCell([prev_stoch_flat, action], prev_deter)   # GRU
    prior_logits = prior_net(deter_new)                             # 512 -> K*C
    post_logits  = post_net([deter_new, embed])                     # 512+E -> K*C
    probs        = (1 - unimix) * softmax(logits) + unimix / C
    stoch        = one_hot(sample(probs)) + probs - probs.detach()

All probability / KL math is computed in float32, so the module is safe under
``torch.autocast`` (bf16/fp16). All sampling stays on the model device and uses
the optional ``generator`` argument when provided; the deterministic path uses
no RNG at all.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

KL_EPS = 1e-8


@dataclass
class RSSMState:
    """Recurrent state of the compact RSSM.

    Attributes:
        deter: Deterministic state ``(B, deter_size)``.
        stoch: Stochastic state ``(B, stoch_size, num_classes)``; straight-through
            one-hot sample during training, posterior probabilities (or prior
            probabilities) for deterministic transitions.
    """

    deter: torch.Tensor
    stoch: torch.Tensor

    @classmethod
    def initial(
        cls,
        batch_size: int,
        device: torch.device | str | None = None,
        deter: int = 512,
        stoch: int = 32,
        classes: int = 16,
        dtype: torch.dtype = torch.float32,
    ) -> RSSMState:
        """Return the all-zero episode start state.

        Both ``deter`` and ``stoch`` are zero tensors. The zero stochastic state
        is not a probability distribution; it is simply the documented start
        state fed into the dynamics GRU together with the zero previous action
        at the first step of an episode or sequence (matching DreamerV3).
        """
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        return cls(
            deter=torch.zeros(batch_size, deter, device=device, dtype=dtype),
            stoch=torch.zeros(batch_size, stoch, classes, device=device, dtype=dtype),
        )

    @property
    def batch_size(self) -> int:
        return int(self.deter.shape[0])

    def features(self) -> torch.Tensor:
        """Concatenate ``[deter, stoch_flat]`` -> ``(B, deter + stoch*classes)``.

        This is the 1024-dimensional state feature vector consumed by the
        reward, continue, critic, actor heads and the posterior projector.
        """
        flat = self.stoch.float().reshape(self.stoch.shape[0], -1)
        return torch.cat([self.deter.float(), flat], dim=-1)

    def detach(self) -> RSSMState:
        return RSSMState(deter=self.deter.detach(), stoch=self.stoch.detach())


def kl_divergence(
    q_probs: torch.Tensor,
    p_probs: torch.Tensor,
    eps: float = KL_EPS,
) -> torch.Tensor:
    """Per-variable categorical KL ``KL(q || p)`` in nats.

    Args:
        q_probs: ``(..., stoch, classes)`` probabilities.
        p_probs: ``(..., stoch, classes)`` probabilities.
        eps: Numerical floor applied to probabilities before logs.

    Returns:
        ``(..., stoch)`` float32 KL summed over classes, clamped at 0 against
        tiny negative floating point round-off.
    """
    if q_probs.shape != p_probs.shape:
        raise ValueError(
            f"q_probs shape {tuple(q_probs.shape)} != p_probs shape {tuple(p_probs.shape)}"
        )
    if q_probs.ndim < 2:
        raise ValueError(
            f"Expected (..., stoch, classes) tensors, got shape {tuple(q_probs.shape)}"
        )
    q = q_probs.float().clamp_min(eps)
    p = p_probs.float().clamp_min(eps)
    q = q / q.sum(dim=-1, keepdim=True)
    p = p / p.sum(dim=-1, keepdim=True)
    kl = torch.sum(q * (torch.log(q) - torch.log(p)), dim=-1)
    return kl.clamp_min(0.0)


def kl_loss(
    post_probs: torch.Tensor,
    prior_probs: torch.Tensor,
    free_bits: float = 1.0,
    dyn_scale: float = 0.5,
    rep_scale: float = 0.1,
    eps: float = KL_EPS,
) -> dict[str, torch.Tensor]:
    """DreamerV3-style free-bits KL balancing with asymmetric stop-gradients.

    ``kl_divergence`` returns per-variable KL with shape ``(..., stoch)``; the
    KL is summed across the ``stoch`` dimension first to obtain the total KL
    per timestep in nats. That total is then clamped from below to
    ``free_bits`` nats (zero gradient below the threshold, constant value
    ``free_bits``). Then:

    * dynamics term: ``mean(clamp(sum_stoch KL(sg(post) || prior), free_bits)) * dyn_scale``
      (gradients train the prior / dynamics only).
    * representation term: ``mean(clamp(sum_stoch KL(post || sg(prior)), free_bits)) * rep_scale``
      (gradients train the posterior / encoder only).

    The mean is taken over all leading dimensions (e.g. batch and time, possibly
    flattened). Returns a dict with scalar tensors ``dyn_kl``, ``rep_kl`` and
    ``total = dyn_kl + rep_kl``.
    """
    if free_bits < 0.0:
        raise ValueError(f"free_bits must be >= 0, got {free_bits}")
    if dyn_scale < 0.0 or rep_scale < 0.0:
        raise ValueError("dyn_scale and rep_scale must be >= 0")
    post = post_probs.float()
    prior = prior_probs.float()
    dyn = kl_divergence(post.detach(), prior, eps=eps).sum(dim=-1)
    rep = kl_divergence(post, prior.detach(), eps=eps).sum(dim=-1)
    if free_bits > 0.0:
        dyn = dyn.clamp_min(free_bits)
        rep = rep.clamp_min(free_bits)
    dyn_kl = dyn.mean() * dyn_scale
    rep_kl = rep.mean() * rep_scale
    return {"dyn_kl": dyn_kl, "rep_kl": rep_kl, "total": dyn_kl + rep_kl}


class CompactRSSM(nn.Module):
    """Compact categorical RSSM with unimix and straight-through samples.

    Args:
        embed_dim: Observation embedding size (visual + HUD embeddings).
        deter: Deterministic hidden size (default 512).
        stoch: Number of categorical variables (default 32).
        classes: Number of classes per variable (default 16).
        hidden_units: Hidden width of prior / posterior MLPs (default 256).
        unimix: Probability mass uniformly mixed into every categorical
            distribution (default 0.01, i.e. 1%).
        env_action_dim: Mapped environment action dimension (default 3).
    """

    def __init__(
        self,
        embed_dim: int = 1152,
        deter: int = 512,
        stoch: int = 32,
        classes: int = 16,
        hidden_units: int = 256,
        unimix: float = 0.01,
        env_action_dim: int = 3,
        use_layernorm: bool = False,
        project_dyn_inputs: bool = False,
    ) -> None:
        super().__init__()
        if embed_dim < 1:
            raise ValueError(f"embed_dim must be >= 1, got {embed_dim}")
        if deter < 1 or stoch < 1 or classes < 2 or hidden_units < 1 or env_action_dim < 1:
            raise ValueError("RSSM dimensions must be positive (classes >= 2)")
        if not 0.0 <= unimix < 1.0:
            raise ValueError(f"unimix must be in [0, 1), got {unimix}")
        self.embed_dim = int(embed_dim)
        self.deter_size = int(deter)
        self.stoch_size = int(stoch)
        self.num_classes = int(classes)
        self.hidden_units = int(hidden_units)
        self.unimix = float(unimix)
        self.env_action_dim = int(env_action_dim)
        self.use_layernorm = bool(use_layernorm)
        self.project_dyn_inputs = bool(project_dyn_inputs)
        self.stoch_flat_dim = self.stoch_size * self.num_classes

        if self.project_dyn_inputs:
            stoch_dim_proj = 256
            action_dim_proj = 64
            self.stoch_proj: nn.Module | None = nn.Sequential(
                nn.Linear(self.stoch_flat_dim, stoch_dim_proj),
                nn.LayerNorm(stoch_dim_proj),
                nn.SiLU(),
            )
            self.action_proj: nn.Module | None = nn.Sequential(
                nn.Linear(self.env_action_dim, action_dim_proj),
                nn.LayerNorm(action_dim_proj),
                nn.SiLU(),
            )
            self.dynamics = nn.GRUCell(stoch_dim_proj + action_dim_proj, self.deter_size)
        else:
            self.stoch_proj = None
            self.action_proj = None
            self.dynamics = nn.GRUCell(self.stoch_flat_dim + self.env_action_dim, self.deter_size)

        if self.use_layernorm:
            self.prior_net = nn.Sequential(
                nn.Linear(self.deter_size, self.hidden_units),
                nn.LayerNorm(self.hidden_units),
                nn.SiLU(),
                nn.Linear(self.hidden_units, self.stoch_flat_dim),
            )
            self.post_net = nn.Sequential(
                nn.Linear(self.deter_size + self.embed_dim, self.hidden_units),
                nn.LayerNorm(self.hidden_units),
                nn.SiLU(),
                nn.Linear(self.hidden_units, self.stoch_flat_dim),
            )
        else:
            self.prior_net = nn.Sequential(
                nn.Linear(self.deter_size, self.hidden_units),
                nn.SiLU(),
                nn.Linear(self.hidden_units, self.stoch_flat_dim),
            )
            self.post_net = nn.Sequential(
                nn.Linear(self.deter_size + self.embed_dim, self.hidden_units),
                nn.SiLU(),
                nn.Linear(self.hidden_units, self.stoch_flat_dim),
            )

    def initial_state(
        self,
        batch_size: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> RSSMState:
        return RSSMState.initial(
            batch_size,
            device=device,
            deter=self.deter_size,
            stoch=self.stoch_size,
            classes=self.num_classes,
            dtype=dtype,
        )

    def unimix_probs(self, logits: torch.Tensor) -> torch.Tensor:
        """Convert flat logits ``(..., stoch*classes)`` into unimix probabilities.

        Always computed in float32 for AMP safety. Output shape is
        ``(..., stoch, classes)`` with every entry >= ``unimix / classes``.
        """
        leading = logits.shape[:-1]
        logits_f = logits.float().reshape(*leading, self.stoch_size, self.num_classes)
        probs = torch.softmax(logits_f, dim=-1)
        if self.unimix > 0.0:
            probs = (1.0 - self.unimix) * probs + self.unimix / self.num_classes
        return probs

    def sample_stoch(
        self,
        probs: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Straight-through categorical sample ``one_hot(sample) + probs - probs.detach()``."""
        flat = probs.reshape(-1, self.num_classes)
        indices = torch.multinomial(flat, num_samples=1, generator=generator).squeeze(-1)
        one_hot = F.one_hot(indices, num_classes=self.num_classes).to(dtype=probs.dtype)
        one_hot = one_hot.reshape_as(probs)
        return one_hot + probs - probs.detach()

    def _prepare_action(
        self, action: torch.Tensor, batch_size: int, device: torch.device
    ) -> torch.Tensor:
        action_f = action.float()
        if action_f.ndim != 2 or action_f.shape != (batch_size, self.env_action_dim):
            raise ValueError(
                f"Expected action shape {(batch_size, self.env_action_dim)}, "
                f"got {tuple(action_f.shape)}"
            )
        return action_f.to(device=device)

    def _transition(
        self, prev_state: RSSMState, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not isinstance(prev_state, RSSMState):
            raise TypeError(f"Expected RSSMState, got {type(prev_state).__name__}")
        batch_size = prev_state.deter.shape[0]
        if prev_state.stoch.ndim != 3 or prev_state.stoch.shape[1:] != (
            self.stoch_size,
            self.num_classes,
        ):
            raise ValueError(
                f"Expected stoch shape (B, {self.stoch_size}, {self.num_classes}), "
                f"got {tuple(prev_state.stoch.shape)}"
            )
        device = prev_state.deter.device
        action_f = self._prepare_action(action, batch_size, device)
        stoch_flat = prev_state.stoch.float().reshape(batch_size, -1)
        if self.project_dyn_inputs:
            assert self.stoch_proj is not None and self.action_proj is not None
            dyn_input = torch.cat(
                [self.stoch_proj(stoch_flat), self.action_proj(action_f)], dim=-1
            )
        else:
            dyn_input = torch.cat([stoch_flat, action_f], dim=-1)
        deter_new = self.dynamics(dyn_input, prev_state.deter.float()).float()
        prior_logits = self.prior_net(deter_new)
        return deter_new, prior_logits

    def obs_step(
        self,
        prev_state: RSSMState,
        prev_action: torch.Tensor,
        embed: torch.Tensor,
        deterministic: bool = False,
        generator: torch.Generator | None = None,
    ) -> tuple[RSSMState, torch.Tensor, torch.Tensor]:
        """Posterior step: dynamics transition, prior, posterior and sample.

        Args:
            prev_state: Previous ``RSSMState``.
            prev_action: ``(B, env_action_dim)`` mapped 3D environment action.
            embed: ``(B, embed_dim)`` observation embedding.
            deterministic: If True, ``stoch`` is set to the posterior
                probabilities (no sampling, no RNG) for deterministic inference.
            generator: Optional torch generator for categorical sampling.

        Returns:
            ``(new_state, prior_probs, post_probs)`` where probabilities have
            shape ``(B, stoch, classes)``.
        """
        batch_size = prev_state.deter.shape[0]
        embed_f = embed.float()
        if embed_f.ndim != 2 or embed_f.shape[1] != self.embed_dim:
            raise ValueError(
                f"Expected embed shape {(batch_size, self.embed_dim)}, got {tuple(embed_f.shape)}"
            )
        deter_new, prior_logits = self._transition(prev_state, prev_action)
        post_logits = self.post_net(torch.cat([deter_new, embed_f], dim=-1))
        prior_probs = self.unimix_probs(prior_logits)
        post_probs = self.unimix_probs(post_logits)
        if deterministic:
            stoch = post_probs
        else:
            stoch = self.sample_stoch(post_probs, generator=generator)
        return RSSMState(deter=deter_new, stoch=stoch), prior_probs, post_probs

    def img_step(
        self,
        state: RSSMState,
        action: torch.Tensor,
        deterministic: bool = False,
        generator: torch.Generator | None = None,
    ) -> tuple[RSSMState, torch.Tensor]:
        """Imagination transition using the prior only.

        Gradients flow through the straight-through sample to the prior logits,
        the GRU dynamics and the differentiable action input.

        Returns:
            ``(next_state, prior_probs)`` with ``prior_probs`` shape
            ``(B, stoch, classes)``.
        """
        deter_new, prior_logits = self._transition(state, action)
        prior_probs = self.unimix_probs(prior_logits)
        if deterministic:
            stoch = prior_probs
        else:
            stoch = self.sample_stoch(prior_probs, generator=generator)
        return RSSMState(deter=deter_new, stoch=stoch), prior_probs


__all__ = [
    "CompactRSSM",
    "KL_EPS",
    "RSSMState",
    "kl_divergence",
    "kl_loss",
]
