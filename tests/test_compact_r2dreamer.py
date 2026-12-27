"""Unit and smoke tests for Compact R2-Dreamer (CPU-safe, fast)."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from vision_racing.algos.compact_r2dreamer.agent_adapter import R2DreamerAgent
from vision_racing.algos.compact_r2dreamer.model import (
    Actor,
    Critic,
    Encoder,
    HudEncoder,
    ModelConfig,
    R2DreamerInference,
    SpatialEncoder,
    WorldModel,
    barlow_twins_loss,
    count_parameters,
    export_inference_state_dict,
    load_inference_model,
    map_policy_action_torch,
    r2_redundancy_loss,
    save_inference_checkpoint,
    symexp,
    symlog,
    twohot_bin_centers,
    twohot_cross_entropy,
    twohot_encode,
    twohot_expect,
    world_model_loss,
)
from vision_racing.algos.compact_r2dreamer.rssm import (
    CompactRSSM,
    RSSMState,
    kl_divergence,
    kl_loss,
)
from vision_racing.algos.compact_r2dreamer.trainer import (
    EpisodeReplayBuffer,
    ReturnNormalizer,
    TrainConfig,
    _assert_json_finite,
    _check_finite_float,
    _check_finite_tensor,
    compute_actor_critic_losses,
    imagination_discount_weights,
    main,
)
from vision_racing.envs.wrappers import map_policy_action
from vision_racing.features.extractor import HUD_SCALE

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "compact_r2dreamer.yaml"


def tiny_model_config(**overrides: object) -> ModelConfig:
    base: dict[str, object] = {
        "spatial_size": 32,
        "cnn_channels": [8, 8, 8, 8],
        "embed_dim": 32,
        "hud_embed_dim": 16,
        "deter": 32,
        "stoch": 4,
        "classes": 8,
        "hidden_units": 16,
        "reward_bins": 11,
        "critic_bins": 11,
        "symlog_min": -5.0,
        "symlog_max": 5.0,
        "barlow_lambda": 0.01,
        "r2_loss_coef": 0.5,
        "action_repeat": 2,
    }
    base.update(overrides)
    return ModelConfig(**base)


def make_tiny_world_model(cfg: ModelConfig) -> tuple[WorldModel, Actor, Critic]:
    torch.manual_seed(0)
    wm = WorldModel(cfg)
    actor = Actor(cfg)
    critic = Critic(cfg)
    return wm, actor, critic


def random_tiny_batch(
    cfg: ModelConfig, batch: int = 3, length: int = 5, seed: int = 0
) -> tuple[torch.Tensor, ...]:
    gen = torch.Generator().manual_seed(seed)
    spatial = torch.rand(batch, length, cfg.spatial_channels, cfg.spatial_size, cfg.spatial_size)
    hud = torch.randn(batch, length, cfg.hud_dim, generator=gen) * torch.as_tensor(HUD_SCALE)
    actions = torch.rand(batch, length - 1, cfg.env_action_dim, generator=gen) * 2.0 - 1.0
    actions[..., 1:] = actions[..., 1:].clamp(0.0, 1.0)
    rewards = torch.randn(batch, length - 1, generator=gen)
    dones = torch.zeros(batch, length - 1, dtype=torch.bool)
    return spatial, hud, actions, rewards, dones


def assert_no_decoder(model: nn.Module) -> None:
    forbidden_types = (nn.ConvTranspose2d, nn.Upsample, nn.PixelShuffle)
    for name, module in model.named_modules():
        assert not isinstance(module, forbidden_types), f"Forbidden decoder module {name}"
        lowered = name.lower()
        assert "decoder" not in lowered, f"Forbidden decoder-named module {name}"
    for name, _ in model.named_parameters():
        assert "decoder" not in name.lower(), f"Forbidden decoder parameter {name}"


def orthogonal_view(n: int, d: int, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=gen)
    x = x - x.mean(dim=0, keepdim=True)
    q, _ = torch.linalg.qr(x)
    return q * math.sqrt(n)


# ---------------------------------------------------------------------------
# Config and architecture
# ---------------------------------------------------------------------------


def test_config_defaults_validation_and_yaml_roundtrip() -> None:
    cfg = ModelConfig()
    data = cfg.to_dict()
    assert data["rep_loss"] == "r2dreamer"
    assert data["cnn_channels"] == [32, 64, 64, 128]
    assert "state_dim" not in data
    assert "r2_projector_dim" not in data
    assert cfg.state_dim == 1024
    assert cfg.total_embed_dim == 1152
    assert cfg.action_dim == 2
    assert cfg.barlow_lambda == pytest.approx(0.0005)
    assert cfg.r2_loss_coef == pytest.approx(0.05)
    mixed = ModelConfig.from_dict({"rep_loss": "dreamer", "unknown_trainer_key": 1})
    assert mixed.rep_loss == "dreamer"
    with pytest.raises(ValueError):
        ModelConfig(rep_loss="bogus")
    with pytest.raises(ValueError):
        ModelConfig(action_mode="bogus")
    with pytest.raises(ValueError):
        ModelConfig(spatial_size=70)

    train_cfg = TrainConfig.from_dict(json.loads(json.dumps(data)))
    assert train_cfg.model.rep_loss == "r2dreamer"
    assert train_cfg.lam == pytest.approx(0.95)
    assert train_cfg.to_dict()["lambda"] == pytest.approx(0.95)
    with pytest.raises(ValueError):
        TrainConfig.from_dict({"not_a_key": 1})

    import yaml

    with open(DEFAULT_CONFIG, encoding="utf-8") as handle:
        yaml_cfg = yaml.safe_load(handle)
    loaded = TrainConfig.from_dict(yaml_cfg)
    assert loaded.model.rep_loss == "r2dreamer"
    assert loaded.model.spatial_size == 64
    assert loaded.model.action_mode == "2d_split"
    assert loaded.model.action_repeat == 2
    assert loaded.model.cnn_channels == [32, 64, 64, 128]
    assert loaded.model.embed_dim == 1024
    assert loaded.model.hud_embed_dim == 128
    assert loaded.model.deter == 512
    assert loaded.model.stoch == 32
    assert loaded.model.classes == 16
    assert loaded.model.unimix == pytest.approx(0.01)
    assert loaded.model.hidden_units == 256
    assert loaded.model.free_bits == pytest.approx(1.0)
    assert loaded.model.kl_dyn_scale == pytest.approx(0.5)
    assert loaded.model.kl_rep_scale == pytest.approx(0.1)
    assert loaded.model.barlow_lambda == pytest.approx(0.0005)
    assert loaded.model.r2_loss_coef == pytest.approx(0.005)
    assert "r2_projector_dim" not in yaml_cfg
    assert loaded.batch_size == 16
    assert loaded.batch_length == 32
    assert loaded.train_ratio == 64
    assert loaded.replay_capacity_frames == 500000
    assert loaded.horizon == 15
    assert loaded.gamma == pytest.approx(0.99)
    assert loaded.lam == pytest.approx(0.95)
    assert loaded.ent_coef == pytest.approx(3e-4)
    assert loaded.target_ema == pytest.approx(0.98)
    assert loaded.return_norm_low_percentile == pytest.approx(5.0)
    assert loaded.return_norm_high_percentile == pytest.approx(95.0)
    assert loaded.randomize_fraction == pytest.approx(0.8)
    assert loaded.stall_enabled is True
    assert loaded.amp is True
    assert loaded.total_env_steps == 400000
    assert loaded.log_interval >= 1
    assert loaded.export_interval >= 0
    assert loaded.pretrain_steps >= loaded.batch_length or loaded.pretrain_steps >= 0

    fallback = TrainConfig.from_dict({**yaml_cfg, "rep_loss": "dreamer"})
    assert fallback.model.rep_loss == "dreamer"
    with pytest.raises(ValueError):
        TrainConfig.from_dict({"total_env_steps": 1, "action_repeat": 2})


def test_encoder_shapes_parameter_counts_and_no_decoder() -> None:
    cfg = ModelConfig()
    encoder = Encoder(cfg)
    spatial_encoder = encoder.spatial
    assert isinstance(spatial_encoder, SpatialEncoder)
    assert spatial_encoder.out_size == 4
    assert spatial_encoder.out_channels == 128
    assert spatial_encoder.flatten_dim == 2048

    features = spatial_encoder.forward_features(torch.randn(2, 4, 64, 64))
    assert features.shape == (2, 128, 4, 4)
    spatial = torch.randn(2, 4, 64, 64)
    hud = torch.randn(2, 7) * torch.as_tensor(HUD_SCALE)
    out = encoder(spatial, hud)
    assert out["visual"].shape == (2, 1024)
    assert out["hud_embed"].shape == (2, 128)
    assert out["embed"].shape == (2, 1152)
    assert out["embed"].shape[-1] == out["visual"].shape[-1] + out["hud_embed"].shape[-1]
    assert torch.isfinite(out["embed"]).all()

    hud_encoder = HudEncoder()
    assert torch.allclose(hud_encoder.hud_scale, torch.as_tensor(HUD_SCALE))
    assert "hud_scale" not in hud_encoder.state_dict()
    scaled = hud_encoder(torch.as_tensor(HUD_SCALE).unsqueeze(0))
    zeros = hud_encoder(torch.zeros(1, 7))
    assert not torch.allclose(scaled, zeros)
    with pytest.raises(ValueError):
        encoder(torch.randn(2, 4, 32, 32), hud)

    encoder_params = count_parameters(encoder)
    assert 2_000_000 < encoder_params < 2_700_000

    wm = WorldModel(cfg)
    actor = Actor(cfg)
    critic = Critic(cfg)
    inference = R2DreamerInference(cfg)
    assert_no_decoder(encoder)
    assert_no_decoder(wm)
    assert_no_decoder(inference)
    assert not hasattr(actor, "decoder")
    assert not hasattr(wm, "visual_projector")
    assert wm.posterior_projector.out_dim == cfg.total_embed_dim
    assert 4_000_000 < count_parameters(wm) < 8_000_000
    expected_inference = (
        count_parameters(wm.encoder) + count_parameters(wm.rssm) + count_parameters(actor)
    )
    assert count_parameters(inference) == expected_inference
    assert count_parameters(inference) < count_parameters(wm)
    critic_copy = copy.deepcopy(critic)
    training_total = (
        count_parameters(wm)
        + count_parameters(actor)
        + count_parameters(critic)
        + count_parameters(critic_copy)
    )
    assert training_total > count_parameters(inference)
    assert count_parameters(wm.rssm) == 2_401_280


# ---------------------------------------------------------------------------
# RSSM
# ---------------------------------------------------------------------------


def test_rssm_unimix_straight_through_and_determinism() -> None:
    rssm = CompactRSSM(
        embed_dim=16, deter=32, stoch=4, classes=8, hidden_units=16, unimix=0.01
    )
    logits = torch.randn(2, 5, rssm.stoch_flat_dim, requires_grad=True)
    probs = rssm.unimix_probs(logits)
    assert probs.shape == (2, 5, 4, 8)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(2, 5, 4), atol=1e-6)
    assert float(probs.detach().min()) >= 0.01 / 8 - 1e-7
    assert (probs >= 0).all()

    gen = torch.Generator().manual_seed(3)
    sample = rssm.sample_stoch(probs, generator=gen)
    assert sample.shape == probs.shape
    sample_value = torch.argmax(sample.detach(), dim=-1)
    assert torch.allclose(
        sample.detach(), torch.nn.functional.one_hot(sample_value, 8).float(), atol=1e-6
    )
    weights = torch.randn_like(sample)
    torch.sum(sample * weights).backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert float(logits.grad.abs().sum()) > 0.0

    state0 = rssm.initial_state(2)
    assert torch.equal(state0.deter, torch.zeros(2, 32))
    assert torch.equal(state0.stoch, torch.zeros(2, 4, 8))
    assert state0.features().shape == (2, 32 + 4 * 8)
    action = torch.zeros(2, 3)
    embed = torch.randn(2, 16, requires_grad=True)
    rng_before = torch.get_rng_state()
    next_a, prior_a, post_a = rssm.obs_step(
        state0, action, embed, deterministic=True, generator=gen
    )
    next_b, prior_b, post_b = rssm.obs_step(
        state0, action, embed, deterministic=True, generator=gen
    )
    rng_after = torch.get_rng_state()
    assert torch.equal(rng_before, rng_after)
    assert torch.equal(next_a.deter, next_b.deter)
    assert torch.equal(next_a.stoch, next_b.stoch)
    assert torch.equal(post_a, next_a.stoch)
    assert prior_a.shape == (2, 4, 8)
    assert post_a.shape == (2, 4, 8)
    assert torch.allclose(prior_a.sum(dim=-1), torch.ones(2, 4), atol=1e-6)
    assert torch.allclose(post_a.sum(dim=-1), torch.ones(2, 4), atol=1e-6)
    assert next_a.deter.shape == (2, 32)

    gen_a = torch.Generator().manual_seed(11)
    gen_b = torch.Generator().manual_seed(11)
    s1, _, _ = rssm.obs_step(state0, action, embed, deterministic=False, generator=gen_a)
    s2, _, _ = rssm.obs_step(state0, action, embed, deterministic=False, generator=gen_b)
    assert torch.equal(s1.stoch, s2.stoch)
    loss = rssm.obs_step(state0, action, embed, deterministic=False, generator=gen_a)[0]
    loss.features().sum().backward()
    assert embed.grad is not None and float(embed.grad.abs().sum()) > 0.0
    assert rssm.post_net[0].weight.grad is not None

    action_req = torch.randn(2, 3, requires_grad=True)
    weights_img = torch.randn(2, 32 + 4 * 8)
    next_img, prior_img = rssm.img_step(state0, action_req, deterministic=False, generator=gen_a)
    assert next_img.deter.shape == (2, 32)
    assert next_img.stoch.shape == (2, 4, 8)
    assert prior_img.shape == (2, 4, 8)
    assert torch.allclose(prior_img.sum(dim=-1), torch.ones(2, 4), atol=1e-6)
    (next_img.features() * weights_img).sum().backward()
    assert action_req.grad is not None
    assert torch.isfinite(action_req.grad).all()
    assert float(action_req.grad.abs().sum()) > 0.0
    img_det_a, prior_det_a = rssm.img_step(state0, action_req.detach(), deterministic=True)
    img_det_b, prior_det_b = rssm.img_step(state0, action_req.detach(), deterministic=True)
    assert torch.equal(img_det_a.stoch, img_det_b.stoch)
    assert torch.equal(prior_det_a, prior_det_b)
    assert torch.equal(img_det_a.stoch, prior_det_a)


def test_kl_free_bits_and_stop_gradient_balance() -> None:
    rssm = CompactRSSM(embed_dim=8, deter=16, stoch=4, classes=8, hidden_units=8, unimix=0.01)
    logits_a = torch.randn(2, 3, 4, 8, requires_grad=True)
    q = torch.softmax(logits_a, dim=-1)
    p = torch.softmax(torch.randn(2, 3, 4, 8), dim=-1)
    kl = kl_divergence(q, p)
    assert kl.shape == (2, 3, 4)
    assert torch.isfinite(kl).all()
    assert (kl >= 0).all()
    manual = (q * (q.log() - p.log())).sum(dim=-1)
    assert torch.allclose(kl, manual.clamp_min(0.0), atol=1e-5)
    assert torch.allclose(kl_divergence(q, q), torch.zeros(2, 3, 4), atol=1e-6)

    base_probs = rssm.unimix_probs(torch.randn(2, 4 * 8)).detach()
    post_small = base_probs.clone().requires_grad_(True)
    prior_small = (base_probs * 1.0001).clone().requires_grad_(True)
    assert float(kl_divergence(post_small.detach(), prior_small.detach()).mean()) < 1.0
    small = kl_loss(post_small, prior_small, free_bits=1.0, dyn_scale=0.5, rep_scale=0.1)
    assert float(small["dyn_kl"].detach()) == pytest.approx(0.5, rel=1e-5)
    assert float(small["rep_kl"].detach()) == pytest.approx(0.1, rel=1e-5)
    assert float(small["total"].detach()) == pytest.approx(0.6, rel=1e-5)
    small["total"].backward()
    assert post_small.grad is None or torch.allclose(post_small.grad, torch.zeros_like(post_small))
    assert prior_small.grad is None or torch.allclose(
        prior_small.grad, torch.zeros_like(prior_small)
    )

    def sharp_probs(peak: int) -> torch.Tensor:
        logits = torch.full((2, 4 * 8), -30.0)
        for i in range(2):
            for s in range(4):
                logits[i, s * 8 + (peak + s) % 8] = 30.0
        return rssm.unimix_probs(logits)

    pa = sharp_probs(0)
    pb = sharp_probs(4)
    raw_kl = kl_divergence(pa, pb)
    assert float(raw_kl.mean()) > 1.0

    a_dyn = sharp_probs(0).requires_grad_(True)
    b_dyn = sharp_probs(4).requires_grad_(True)
    dyn = kl_loss(a_dyn, b_dyn, free_bits=1.0, dyn_scale=0.5, rep_scale=0.1)["dyn_kl"]
    dyn.backward()
    assert a_dyn.grad is None, "dynamics term must stop gradients into posterior"
    assert b_dyn.grad is not None and float(b_dyn.grad.abs().sum()) > 0.0

    a_rep = sharp_probs(0).requires_grad_(True)
    b_rep = sharp_probs(4).requires_grad_(True)
    rep = kl_loss(a_rep, b_rep, free_bits=1.0, dyn_scale=0.5, rep_scale=0.1)["rep_kl"]
    rep.backward()
    assert b_rep.grad is None, "representation term must stop gradients into prior"
    assert a_rep.grad is not None and float(a_rep.grad.abs().sum()) > 0.0


def test_kl_loss_sums_stoch_before_free_bits_clamp() -> None:
    # Four identical categorical variables, two classes. Per-variable KL is
    # 0.36806 nats, so the per-timestep sum is 1.47224 nats (> free_bits=1.0).
    q = torch.tensor([0.9, 0.1])
    p = torch.tensor([0.5, 0.5])
    per_var_kl = float((q * (q.log() - p.log())).sum())
    expected_total = 4.0 * per_var_kl
    assert expected_total > 1.0
    q_probs = q.view(1, 1, 1, 2).expand(2, 3, 4, 2).clone()
    p_probs = p.view(1, 1, 1, 2).expand(2, 3, 4, 2).clone()
    loss = kl_loss(q_probs, p_probs, free_bits=1.0, dyn_scale=0.5, rep_scale=0.1)
    # Summing across stoch before clamping yields 1.47224 * scale, not 0.5/0.1.
    assert float(loss["dyn_kl"].detach()) == pytest.approx(0.5 * expected_total, rel=1e-5)
    assert float(loss["rep_kl"].detach()) == pytest.approx(0.1 * expected_total, rel=1e-5)
    assert float(loss["dyn_kl"].detach()) > 0.5
    assert float(loss["rep_kl"].detach()) > 0.1

    # Below the total 1.0-nat floor: four variables with 0.09152 nats each,
    # total 0.36606 nats, are clamped once to 1.0 nat total per timestep.
    q_small = torch.tensor([0.8, 0.2])
    p_small = torch.tensor([0.6, 0.4])
    small_total = 4.0 * float((q_small * (q_small.log() - p_small.log())).sum())
    assert small_total < 1.0
    q_small_probs = q_small.view(1, 1, 1, 2).expand(1, 1, 4, 2).clone()
    p_small_probs = p_small.view(1, 1, 1, 2).expand(1, 1, 4, 2).clone()
    small = kl_loss(
        q_small_probs, p_small_probs, free_bits=1.0, dyn_scale=0.5, rep_scale=0.1
    )
    assert float(small["dyn_kl"].detach()) == pytest.approx(0.5, rel=1e-5)
    assert float(small["rep_kl"].detach()) == pytest.approx(0.1, rel=1e-5)


# ---------------------------------------------------------------------------
# Twohot / symlog / Barlow
# ---------------------------------------------------------------------------


def test_symlog_twohot_and_barlow_loss() -> None:
    values = torch.tensor([-100.0, -5.0, -0.5, 0.0, 0.5, 5.0, 100.0])
    assert torch.allclose(symexp(symlog(values)), values, atol=1e-4)

    bins = 11
    targets = torch.tensor([0.0, float(symexp(torch.tensor(1.0))), 1e6])
    labels = twohot_encode(targets, bins=bins, symlog_min=-5.0, symlog_max=5.0)
    assert labels.shape == (3, bins)
    assert torch.allclose(labels.sum(dim=-1), torch.ones(3), atol=1e-6)
    assert (labels >= 0).all()
    centers = twohot_bin_centers(bins, -5.0, 5.0)
    center_zero = int(torch.argmin((centers - 0.0).abs()))
    assert labels[0, center_zero] == pytest.approx(1.0)
    assert labels[2, -1] == pytest.approx(1.0)
    assert labels[1, 6] == pytest.approx(1.0)

    target = torch.tensor([0.0, symexp(torch.tensor(1.0)), symexp(torch.tensor(-2.0))])
    target_labels = twohot_encode(target, bins=bins, symlog_min=-5.0, symlog_max=5.0)
    logits = torch.log(target_labels.clamp_min(1e-12)).requires_grad_(True)
    ce_match = twohot_cross_entropy(
        logits, target, bins=bins, symlog_min=-5.0, symlog_max=5.0, unimix=0.0
    )
    entropy = -(target_labels * target_labels.clamp_min(1e-12).log()).sum(dim=-1)
    assert torch.allclose(ce_match, entropy, atol=1e-4)
    ce_unimix = twohot_cross_entropy(
        logits, target, bins=bins, symlog_min=-5.0, symlog_max=5.0, unimix=0.01
    )
    assert (ce_unimix > ce_match).all()
    ce_match.mean().backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    random_logits = torch.randn(3, bins)
    ce_random = twohot_cross_entropy(
        random_logits, target, bins=bins, symlog_min=-5.0, symlog_max=5.0, unimix=0.0
    )
    assert (ce_random > ce_match).all()

    for sym_val in (-2.0, 0.0, 1.0, 3.5):
        idx = int(torch.argmin((centers - sym_val).abs()))
        peaked = torch.full((bins,), -50.0)
        peaked[idx] = 50.0
        decoded = twohot_expect(peaked, bins=bins, symlog_min=-5.0, symlog_max=5.0)
        expected = float(symexp(centers[idx]))
        assert float(decoded) == pytest.approx(expected, rel=1e-4)

    z_a = orthogonal_view(128, 8, seed=1)
    z_same = orthogonal_view(128, 8, seed=1)
    loss_same = barlow_twins_loss(z_a, z_same, lambda_=0.01)
    assert float(loss_same) < 1e-5
    noise = torch.randn(128, 8, generator=torch.Generator().manual_seed(2)) * 0.2
    z_noisy = (z_a + noise).clone().detach().requires_grad_(True)
    z_base = z_a.clone().detach().requires_grad_(True)
    loss_noisy = barlow_twins_loss(z_base, z_noisy, lambda_=0.01)
    assert math.isfinite(float(loss_noisy.detach()))
    assert float(loss_noisy.detach()) > float(loss_same.detach())
    loss_noisy.backward()
    assert z_base.grad is not None and float(z_base.grad.abs().sum()) > 0.0
    assert z_noisy.grad is not None and float(z_noisy.grad.abs().sum()) > 0.0

    z_indep = torch.randn(128, 8, generator=torch.Generator().manual_seed(5))
    loss_indep_inv_only = barlow_twins_loss(z_a, z_indep, lambda_=0.0)
    loss_indep = barlow_twins_loss(z_a, z_indep, lambda_=0.01)
    assert math.isfinite(float(loss_indep.detach())) and float(loss_indep.detach()) > 0.0
    assert float(loss_indep_inv_only.detach()) > 0.0
    assert float(loss_indep.detach()) > float(loss_indep_inv_only.detach())


# ---------------------------------------------------------------------------
# World-model loss
# ---------------------------------------------------------------------------


def test_world_model_loss_r2dreamer_and_dreamer_fallback() -> None:
    cfg = tiny_model_config(rep_loss="r2dreamer")
    wm, _, _ = make_tiny_world_model(cfg)
    spatial, hud, actions, rewards, dones = random_tiny_batch(cfg, batch=3, length=5)
    dones[0, 2] = True
    gen = torch.Generator().manual_seed(4)
    losses, aux = world_model_loss(
        wm, spatial, hud, actions, rewards, dones, cfg, generator=gen, return_aux=True
    )
    for key, value in losses.items():
        assert value.ndim == 0, key
        assert torch.isfinite(value).all(), key
    assert float(losses["barlow"].detach()) > 0.0
    assert int(aux["features"].shape[-1]) == cfg.state_dim
    assert aux["last_state"].deter.shape == (3, cfg.deter)
    expected_total = (
        float(losses["kl_dyn"].detach())
        + float(losses["kl_rep"].detach())
        + cfg.reward_loss_coef * float(losses["reward"].detach())
        + cfg.continue_loss_coef * float(losses["continue"].detach())
        + cfg.r2_loss_coef * float(losses["barlow"].detach())
    )
    assert float(losses["total"].detach()) == pytest.approx(expected_total, rel=1e-5)
    losses["total"].backward()
    for module, label in (
        (wm.encoder, "encoder"),
        (wm.rssm, "rssm"),
        (wm.reward_head, "reward"),
        (wm.continue_head, "continue"),
        (wm.posterior_projector, "posterior_projector"),
    ):
        grads = [p.grad for p in module.parameters() if p.grad is not None]
        assert grads, f"{label} has no gradients"
        assert any(float(g.abs().sum()) > 0.0 for g in grads), f"{label} gradients are zero"
        assert all(torch.isfinite(g).all() for g in grads), f"{label} gradients non-finite"

    dreamer_cfg = tiny_model_config(rep_loss="dreamer")
    wm_d, _, _ = make_tiny_world_model(dreamer_cfg)
    losses_d = world_model_loss(
        wm_d, spatial, hud, actions, rewards, dones, dreamer_cfg, generator=gen
    )
    for value in losses_d.values():
        assert torch.isfinite(value).all()
    assert float(losses_d["barlow"]) == 0.0
    assert float(losses_d["barlow_weighted"]) == 0.0
    expected_total_d = (
        float(losses_d["kl_dyn"].detach())
        + float(losses_d["kl_rep"].detach())
        + float(losses_d["reward"].detach())
        + float(losses_d["continue"].detach())
    )
    assert float(losses_d["total"].detach()) == pytest.approx(expected_total_d, rel=1e-6)
    losses_d["total"].backward()
    assert not hasattr(wm_d, "visual_projector")
    assert all(p.grad is None for p in wm_d.posterior_projector.parameters())
    assert any(p.grad is not None for p in wm_d.encoder.parameters())
    assert any(p.grad is not None for p in wm_d.rssm.parameters())
    assert_no_decoder(wm_d)

    with pytest.raises(RuntimeError):
        _check_finite_tensor("bad", torch.tensor(float("nan")))
    with pytest.raises(RuntimeError):
        _check_finite_float("bad", float("inf"))
    with pytest.raises(RuntimeError):
        _assert_json_finite({"ok": 1.0, "bad": float("nan")})
    with pytest.raises(ValueError):
        world_model_loss(wm, spatial[:, :1], hud[:, :1], actions, rewards, dones, cfg)


def test_barlow_detaches_embed_target_and_keeps_projector_rssm_grads() -> None:
    cfg = tiny_model_config(rep_loss="r2dreamer")
    wm, _, _ = make_tiny_world_model(cfg)
    spatial, hud, _, _, _ = random_tiny_batch(cfg, batch=2, length=3)

    encoded = wm.encoder(spatial[:, 0], hud[:, 0])
    embed = encoded["embed"]
    # 1) Detached posterior features: encoder gets no gradient via Barlow since
    #    the target embed is detached; posterior projector still gets gradients.
    feat_detached = torch.randn(2, cfg.state_dim)
    loss = r2_redundancy_loss(wm, feat_detached, embed, lambda_=0.01)
    loss.backward()
    assert all(p.grad is None for p in wm.encoder.parameters())
    proj_grads = [
        p.grad for p in wm.posterior_projector.parameters() if p.grad is not None
    ]
    assert proj_grads and any(float(g.abs().sum()) > 0.0 for g in proj_grads)
    wm.zero_grad(set_to_none=True)

    # 2) Posterior features attached through the RSSM: both posterior projector
    #    and RSSM parameters receive gradients from the Barlow loss.
    embed2 = wm.encoder(spatial[:, 0], hud[:, 0])["embed"]
    state = wm.initial_state(2)
    action = torch.zeros(2, cfg.env_action_dim)
    state, _, _ = wm.rssm.obs_step(state, action, embed2, deterministic=False)
    loss2 = r2_redundancy_loss(wm, state.features(), embed2, lambda_=0.01)
    loss2.backward()
    proj_grads2 = [
        p.grad for p in wm.posterior_projector.parameters() if p.grad is not None
    ]
    rssm_grads = [p.grad for p in wm.rssm.parameters() if p.grad is not None]
    assert proj_grads2 and any(float(g.abs().sum()) > 0.0 for g in proj_grads2)
    assert rssm_grads and any(float(g.abs().sum()) > 0.0 for g in rssm_grads)


# ---------------------------------------------------------------------------
# Actor-critic imagination
# ---------------------------------------------------------------------------


def test_actor_critic_imagination_gradients_and_returns() -> None:
    cfg = tiny_model_config()
    wm, actor, critic = make_tiny_world_model(cfg)
    target_critic = copy.deepcopy(critic)
    for param in target_critic.parameters():
        param.requires_grad_(False)
    train_cfg = TrainConfig(
        model=cfg,
        horizon=4,
        gamma=0.95,
        lam=0.9,
        ent_coef=0.01,
        return_norm_low_percentile=5.0,
        return_norm_high_percentile=95.0,
        return_norm_momentum=0.5,
    )
    gen_state = torch.Generator().manual_seed(5)
    batch = 3
    start_state = RSSMState(
        deter=torch.zeros(batch, cfg.deter),
        stoch=wm.rssm.unimix_probs(torch.randn(batch, cfg.stoch_flat_dim, generator=gen_state)),
    )
    normalizer = ReturnNormalizer(5.0, 95.0, 0.5)
    gen_a = torch.Generator().manual_seed(9)
    ac = compute_actor_critic_losses(
        wm, actor, critic, target_critic, start_state, cfg, train_cfg, normalizer, generator=gen_a
    )
    assert ac["returns"].shape == (batch, train_cfg.horizon)
    assert ac["target_values"].shape == (batch, train_cfg.horizon + 1)
    assert ac["rewards"].shape == (batch, train_cfg.horizon)
    assert ac["conts"].shape == (batch, train_cfg.horizon)
    assert ac["online_logits"].shape == (batch, train_cfg.horizon, cfg.critic_bins)
    assert ac["actor_loss"].ndim == 0 and ac["critic_loss"].ndim == 0
    assert torch.isfinite(ac["actor_loss"]) and torch.isfinite(ac["critic_loss"])
    for key, value in ac["stats"].items():
        assert math.isfinite(float(value)), key

    rewards = ac["rewards"]
    conts = ac["conts"]
    tv = ac["target_values"]
    horizon = train_cfg.horizon
    expected: list[torch.Tensor] = []
    running = tv[:, horizon]
    for k in range(horizon - 1, -1, -1):
        running = rewards[:, k] + train_cfg.gamma * conts[:, k] * (
            (1.0 - train_cfg.lam) * tv[:, k + 1] + train_cfg.lam * running
        )
        expected.append(running)
    expected_returns = torch.stack(expected[::-1], dim=1)
    assert torch.allclose(ac["returns"], expected_returns, atol=1e-5)

    ac["actor_loss"].backward()
    actor_grads = [p.grad for p in actor.parameters() if p.grad is not None]
    assert actor_grads and all(torch.isfinite(g).all() for g in actor_grads)
    assert any(float(g.abs().sum()) > 0.0 for g in actor_grads)
    assert all(p.grad is None for p in wm.parameters()), "actor loss leaked into world model"
    assert all(p.grad is None for p in critic.parameters()), "actor loss leaked into critic"
    assert all(p.grad is None for p in target_critic.parameters())
    assert all(p.requires_grad for p in wm.parameters())

    actor.zero_grad(set_to_none=True)
    critic.zero_grad(set_to_none=True)
    wm.zero_grad(set_to_none=True)
    gen_b = torch.Generator().manual_seed(9)
    ac2 = compute_actor_critic_losses(
        wm, actor, critic, target_critic, start_state, cfg, train_cfg, normalizer, generator=gen_b
    )
    ac2["critic_loss"].backward()
    critic_grads = [p.grad for p in critic.parameters() if p.grad is not None]
    assert critic_grads and all(torch.isfinite(g).all() for g in critic_grads)
    assert any(float(g.abs().sum()) > 0.0 for g in critic_grads)
    assert all(p.grad is None for p in wm.parameters()), "critic loss leaked into world model"
    assert all(p.grad is None for p in actor.parameters()), "critic loss leaked into actor"
    assert all(p.grad is None for p in target_critic.parameters())

    zero_ent_cfg = TrainConfig(
        model=cfg,
        horizon=4,
        gamma=0.95,
        lam=0.9,
        ent_coef=0.0,
        return_norm_momentum=0.5,
    )
    actor.zero_grad(set_to_none=True)
    critic.zero_grad(set_to_none=True)
    wm.zero_grad(set_to_none=True)
    ac3 = compute_actor_critic_losses(
        wm,
        actor,
        critic,
        target_critic,
        start_state,
        cfg,
        zero_ent_cfg,
        ReturnNormalizer(5.0, 95.0, 0.5),
        generator=torch.Generator().manual_seed(13),
    )
    ac3["actor_loss"].backward()
    path_grads = [p.grad for p in actor.parameters() if p.grad is not None]
    assert path_grads and any(float(g.abs().sum()) > 0.0 for g in path_grads)
    assert all(p.grad is None for p in wm.parameters())


def test_actor_gradient_flows_through_target_critic_bootstrap() -> None:
    cfg = tiny_model_config()
    wm, actor, critic = make_tiny_world_model(cfg)
    target_critic = copy.deepcopy(critic)
    for param in target_critic.parameters():
        param.requires_grad_(True)
    # Zero reward head (constant zero reward) and make continue head constant
    # (zero weights, fixed bias) so returns depend on the actor ONLY through
    # target-critic value predictions.
    with torch.no_grad():
        for param in wm.reward_head.parameters():
            param.zero_()
        for param in wm.continue_head.parameters():
            param.zero_()
        wm.continue_head.net[-1].bias.fill_(2.0)
    train_cfg = TrainConfig(
        model=cfg,
        horizon=3,
        gamma=0.95,
        lam=0.9,
        ent_coef=0.0,
        return_norm_low_percentile=5.0,
        return_norm_high_percentile=95.0,
        return_norm_momentum=0.5,
        actor_mode="dynamics",
    )
    gen_state = torch.Generator().manual_seed(21)
    batch = 3
    start_state = RSSMState(
        deter=torch.zeros(batch, cfg.deter),
        stoch=wm.rssm.unimix_probs(
            torch.randn(batch, cfg.stoch_flat_dim, generator=gen_state)
        ),
    )
    ac = compute_actor_critic_losses(
        wm,
        actor,
        critic,
        target_critic,
        start_state,
        cfg,
        train_cfg,
        ReturnNormalizer(5.0, 95.0, 0.5),
        generator=torch.Generator().manual_seed(22),
    )
    assert float(ac["rewards"].abs().max()) < 1e-6
    assert float(ac["returns"].abs().max()) > 0.0
    ac["actor_loss"].backward()
    actor_grads = [p.grad for p in actor.parameters() if p.grad is not None]
    assert actor_grads and all(torch.isfinite(g).all() for g in actor_grads)
    assert any(float(g.abs().sum()) > 0.0 for g in actor_grads)
    assert all(p.grad is None for p in wm.parameters())
    assert all(p.grad is None for p in target_critic.parameters())
    assert all(p.grad is None for p in critic.parameters())
    assert all(p.requires_grad for p in wm.parameters())
    assert all(p.requires_grad for p in target_critic.parameters())


def test_imagination_discount_weights_suppress_post_termination() -> None:
    conts = torch.tensor(
        [[1.0, 0.5, 0.8, 1.0], [1.0, 0.0, 1.0, 1.0]], requires_grad=True
    )
    weights = imagination_discount_weights(conts, gamma=0.9)
    assert weights.shape == (2, 4)
    assert not weights.requires_grad
    expected = torch.tensor(
        [
            [1.0, 0.9, 0.9 * 0.9 * 0.5, 0.9 * 0.9 * 0.5 * 0.9 * 0.8],
            [1.0, 0.9, 0.0, 0.0],
        ]
    )
    assert torch.allclose(weights, expected, atol=1e-7)
    assert torch.equal(weights[1, 2:], torch.zeros(2))

    # Integrated: when continuation saturates to zero, post-termination
    # horizon weights vanish in compute_actor_critic_losses.
    cfg = tiny_model_config()
    wm, actor, critic = make_tiny_world_model(cfg)
    target_critic = copy.deepcopy(critic)
    for param in target_critic.parameters():
        param.requires_grad_(False)
    with torch.no_grad():
        for param in wm.continue_head.parameters():
            param.zero_()
        wm.continue_head.net[-1].bias.fill_(-100.0)
    train_cfg = TrainConfig(model=cfg, horizon=4, gamma=0.95, lam=0.9, ent_coef=0.0)
    start_state = RSSMState(
        deter=torch.zeros(2, cfg.deter),
        stoch=wm.rssm.unimix_probs(torch.randn(2, cfg.stoch_flat_dim)),
    )
    ac = compute_actor_critic_losses(
        wm,
        actor,
        critic,
        target_critic,
        start_state,
        cfg,
        train_cfg,
        ReturnNormalizer(5.0, 95.0, 0.5),
        generator=torch.Generator().manual_seed(23),
    )
    assert ac["weights"].shape == (2, 4)
    assert not ac["weights"].requires_grad
    assert float(ac["weights"][:, 1:].abs().max()) < 1e-10
    assert float(ac["conts"][:, 1:].max()) < 1e-10
    assert torch.isfinite(ac["actor_loss"]) and torch.isfinite(ac["critic_loss"])


def test_map_policy_action_torch_matches_numpy_and_is_differentiable() -> None:
    rng = np.random.default_rng(0)
    actions_np = rng.uniform(-1.5, 1.5, size=(5, 2)).astype(np.float32)
    actions_t = torch.tensor(actions_np, requires_grad=True)
    mapped_t = map_policy_action_torch(actions_t, "2d_split")
    mapped_np = np.stack([map_policy_action(a, "2d_split") for a in actions_np], axis=0)
    assert mapped_t.shape == (5, 3)
    assert np.allclose(mapped_t.detach().numpy(), mapped_np, atol=1e-6)
    weights = torch.tensor([[0.3, -0.7, 0.2]] * 5)
    (mapped_t * weights).sum().backward()
    assert actions_t.grad is not None
    assert torch.isfinite(actions_t.grad).all()
    assert float(actions_t.grad.abs().sum()) > 0.0

    raw_np = rng.uniform(-1.5, 1.5, size=(4, 3)).astype(np.float32)
    raw_t = torch.tensor(raw_np, requires_grad=True)
    mapped_raw_t = map_policy_action_torch(raw_t, "3d_raw")
    mapped_raw_np = np.stack([map_policy_action(a, "3d_raw") for a in raw_np], axis=0)
    assert np.allclose(mapped_raw_t.detach().numpy(), mapped_raw_np, atol=1e-6)
    with pytest.raises(ValueError):
        map_policy_action_torch(torch.zeros(4, 3), "2d_split")


def test_return_normalizer_finite_and_bounded() -> None:
    normalizer = ReturnNormalizer(5.0, 95.0, 0.01)
    with pytest.raises(RuntimeError):
        normalizer.normalize(torch.zeros(2, 3))
    returns = torch.linspace(-2.0, 4.0, 100).reshape(20, 5)
    normalizer.update(returns)
    assert normalizer.low is not None and normalizer.high is not None
    assert normalizer.low <= normalizer.high
    norm = normalizer.normalize(returns)
    assert torch.isfinite(norm).all()
    assert float(norm.mean()) == pytest.approx(0.5, abs=0.2)
    assert float(norm.min()) > -0.3 and float(norm.max()) < 1.3
    old_low = normalizer.low
    normalizer.update(returns + 10.0)
    assert normalizer.low is not None and old_low is not None
    assert normalizer.low > old_low
    constant = ReturnNormalizer(5.0, 95.0, 0.5)
    constant.update(torch.full((4, 3), 2.5))
    out = constant.normalize(torch.full((4, 3), 2.5))
    assert torch.isfinite(out).all()
    assert torch.allclose(out, torch.zeros_like(out))


def test_return_normalizer_clamps_scale_to_at_least_one() -> None:
    normalizer = ReturnNormalizer(5.0, 95.0, 1.0)
    returns = torch.linspace(1.0, 1.1, 50).reshape(10, 5)
    normalizer.update(returns)
    assert normalizer.low is not None and normalizer.high is not None
    spread = float(normalizer.high - normalizer.low)
    assert 0.0 < spread < 1.0
    probe = torch.tensor([1.0, 1.05, 1.1])
    normalized = normalizer.normalize(probe)
    expected = probe - float(normalizer.low)
    assert torch.allclose(normalized, expected, atol=1e-6)
    assert float(normalized.abs().max()) < 1.0

    normalizer.low = 2.0
    normalizer.high = 2.25
    centered = normalizer.normalize(torch.tensor([2.125]))
    assert torch.allclose(centered, torch.tensor([0.125]), atol=1e-6)


# ---------------------------------------------------------------------------
# Export / load / inference model
# ---------------------------------------------------------------------------


def test_export_load_stripped_and_inference_deterministic(tmp_path: Path) -> None:
    cfg = tiny_model_config(rep_loss="r2dreamer")
    wm, actor, critic = make_tiny_world_model(cfg)
    payload = export_inference_state_dict(wm, actor, cfg)
    assert set(payload.keys()) == {"format_version", "config", "state_dict"}
    assert json.loads(json.dumps(payload["config"])) == payload["config"]

    state = payload["state_dict"]
    assert isinstance(state, dict) and state
    forbidden = ("critic", "target", "reward", "continue", "projector", "optimizer", "decoder")
    prefixes = set()
    for key, value in state.items():
        assert isinstance(value, torch.Tensor), key
        assert value.dtype == torch.float32, (key, value.dtype)
        assert value.device.type == "cpu", key
        prefix, sep, rest = key.partition(".")
        assert sep == "." and rest, key
        prefixes.add(prefix)
        lowered = key.lower()
        assert not any(word in lowered for word in forbidden), key
    assert prefixes == {"encoder", "rssm", "actor"}
    assert any(key.startswith("encoder.") for key in state)
    assert any(key.startswith("rssm.") for key in state)
    assert any(key.startswith("actor.") for key in state)

    path = tmp_path / "model_inference.pt"
    saved = save_inference_checkpoint(path, wm, actor, cfg)
    assert saved == path and path.exists()
    raw = torch.load(path, map_location="cpu", weights_only=True)
    assert set(raw.keys()) == {"format_version", "config", "state_dict"}
    assert set(raw["state_dict"].keys()) == set(state.keys())
    for key, value in raw["state_dict"].items():
        assert value.dtype == torch.float32 and value.device.type == "cpu", key

    model = load_inference_model(path, device="cpu")
    assert isinstance(model, R2DreamerInference)
    children = {name for name, _ in model.named_children()}
    assert children == {"encoder", "rssm", "actor"}
    for name in (
        "critic",
        "target_critic",
        "reward_head",
        "continue_head",
        "visual_projector",
        "posterior_projector",
    ):
        assert not hasattr(model, name)
    assert model.training is False
    for param in model.parameters():
        assert param.dtype == torch.float32 and param.device.type == "cpu"
        assert param.requires_grad is False

    wm.eval()
    actor.eval()
    spatial = torch.randn(2, 4, cfg.spatial_size, cfg.spatial_size)
    hud = torch.randn(2, 7) * torch.as_tensor(HUD_SCALE)
    with torch.no_grad():
        ref = wm.encoder(spatial, hud)
        got = model.encoder(spatial, hud)
    for key in ("embed", "visual", "hud_embed"):
        assert torch.allclose(ref[key], got[key], atol=1e-6), key

    state = wm.initial_state(2)
    prev_action = torch.zeros(2, 3)
    with torch.inference_mode():
        next_ref, prior_ref, post_ref = wm.rssm.obs_step(
            state, prev_action, ref["embed"], deterministic=True
        )
        next_got, prior_got, post_got = model.rssm.obs_step(
            state, prev_action, got["embed"], deterministic=True
        )
        action_ref = actor.mode(next_ref.features())
        action_got = model.actor.mode(next_got.features())
    assert torch.allclose(next_ref.deter, next_got.deter, atol=1e-6)
    assert torch.allclose(next_ref.stoch, next_got.stoch, atol=1e-6)
    assert torch.allclose(prior_ref, prior_got, atol=1e-6)
    assert torch.allclose(post_ref, post_got, atol=1e-6)
    assert torch.allclose(action_ref, action_got, atol=1e-6)

    rng_before = torch.get_rng_state()
    with torch.inference_mode():
        out_a = model.act(spatial, hud, state, prev_action, deterministic=True)
        out_b = model.act(spatial, hud, state, prev_action, deterministic=True)
    assert torch.equal(rng_before, torch.get_rng_state())
    assert torch.equal(out_a[0].deter, out_b[0].deter)
    assert torch.equal(out_a[0].stoch, out_b[0].stoch)
    assert torch.equal(out_a[1], out_b[1])
    assert out_a[1].shape == (2, cfg.action_dim)
    assert (out_a[1].abs() < 1.0 + 1e-6).all()

    tampered_state = dict(raw["state_dict"])
    tampered_state["critic.weight"] = torch.zeros(1)
    bad_path = tmp_path / "bad_inference_state.pt"
    torch.save({**raw, "state_dict": tampered_state}, bad_path)
    with pytest.raises(ValueError):
        load_inference_model(bad_path)
    tampered_top = dict(raw)
    tampered_top["critic"] = {"weight": torch.zeros(1)}
    bad_top_path = tmp_path / "bad_inference_top.pt"
    torch.save(tampered_top, bad_top_path)
    with pytest.raises(ValueError):
        load_inference_model(bad_top_path)


# ---------------------------------------------------------------------------
# Agent adapter
# ---------------------------------------------------------------------------


def _make_agent(tmp_path: Path, cfg: ModelConfig, **agent_kwargs: object) -> R2DreamerAgent:
    wm, actor, _ = make_tiny_world_model(cfg)
    path = tmp_path / "agent_model.pt"
    save_inference_checkpoint(path, wm, actor, cfg)
    return R2DreamerAgent(path, device="cpu", **agent_kwargs)


def test_agent_contract_cache_and_reset_determinism(tmp_path: Path) -> None:
    cfg = tiny_model_config(action_repeat=2, action_mode="2d_split")
    agent = _make_agent(tmp_path, cfg)
    assert agent.action_repeat == 2
    assert agent.action_mode == "2d_split"
    assert all(p.dtype == torch.float32 for p in agent.model.parameters())

    rng = np.random.default_rng(0)
    obs = [rng.integers(0, 256, size=(96, 96, 3), dtype=np.uint8) for _ in range(12)]
    agent.reset(123)
    first = [agent.predict(o) for o in obs]
    for action in first:
        assert isinstance(action, np.ndarray)
        assert action.shape == (3,)
        assert action.dtype == np.float32
        assert np.isfinite(action).all()
        assert -1.0 <= action[0] <= 1.0
        assert 0.0 <= action[1] <= 1.0
        assert 0.0 <= action[2] <= 1.0
        assert not (action[1] > 0.0 and action[2] > 0.0)

    assert np.array_equal(first[1], first[0])
    assert np.array_equal(first[3], first[2])
    assert not np.array_equal(first[0], first[2])

    obs_cached_changed = [o.copy() for o in obs]
    obs_cached_changed[1] = np.zeros_like(obs[1])
    obs_cached_changed[3] = np.full_like(obs[3], 255)
    agent.reset(123)
    second = [agent.predict(o) for o in obs_cached_changed]
    assert all(np.array_equal(a, b) for a, b in zip(first, second, strict=True))

    agent.reset(999)
    obs_other = [rng.integers(0, 256, size=(96, 96, 3), dtype=np.uint8) for _ in range(25)]
    for o in obs_other:
        agent.predict(o)
    agent.reset(123)
    third = [agent.predict(o) for o in obs]
    assert all(np.array_equal(a, b) for a, b in zip(first, third, strict=True))

    agent_repeat3 = _make_agent(tmp_path, cfg, config={"action_repeat": 3})
    assert agent_repeat3.action_repeat == 3
    agent_repeat3.reset(7)
    acts = [agent_repeat3.predict(o) for o in obs[:7]]
    assert np.array_equal(acts[1], acts[0]) and np.array_equal(acts[2], acts[0])
    assert np.array_equal(acts[4], acts[3]) and np.array_equal(acts[5], acts[3])
    assert not np.array_equal(acts[0], acts[3])

    with pytest.raises(ValueError):
        agent.predict(np.zeros((96, 96), dtype=np.uint8))
    with pytest.raises(ValueError):
        R2DreamerAgent(
            tmp_path / "agent_model.pt", config={"action_mode": "3d_raw"}, device="cpu"
        )

    cfg3 = tiny_model_config(action_repeat=1, action_mode="3d_raw")
    agent3 = _make_agent(tmp_path, cfg3)
    assert agent3.action_mode == "3d_raw" and agent3.action_dim == 3
    agent3.reset(1)
    for o in obs[:4]:
        action = agent3.predict(o)
        assert action.shape == (3,) and action.dtype == np.float32
        assert np.isfinite(action).all()
        assert -1.0 <= action[0] <= 1.0
        assert 0.0 <= action[1] <= 1.0 and 0.0 <= action[2] <= 1.0


# ---------------------------------------------------------------------------
# Replay buffer
# ---------------------------------------------------------------------------


def _fill_episode(
    buffer: EpisodeReplayBuffer,
    transitions: int,
    step_value_base: int,
    terminal_value: int,
    meta: dict[str, object] | None,
) -> None:
    for i in range(transitions):
        rgb = np.full((4, 4, 3), step_value_base + i, dtype=np.uint8)
        hud = np.full((7,), float(i), dtype=np.float32)
        action = np.array([0.1 * i, 0.2, 0.0], dtype=np.float32)
        buffer.add_transition(
            rgb,
            hud,
            action,
            reward=float(i) * 0.5,
            done=(i == transitions - 1),
            meta=meta if i == 0 else None,
        )
    buffer.finish_episode(
        np.full((4, 4, 3), terminal_value, dtype=np.uint8),
        np.full((7,), 99.0, dtype=np.float32),
    )


def test_replay_buffer_sequences_eviction_and_meta() -> None:
    buffer = EpisodeReplayBuffer(
        capacity_frames=80, action_repeat=2, spatial_size=4, hud_dim=7, action_dim=3
    )
    assert buffer.capacity_transitions == 40
    assert not buffer.can_sample(4)
    _fill_episode(buffer, 30, 0, 250, {"randomized": True, "palette": "randomized"})
    assert buffer.completed_episodes == 1
    assert buffer.randomized_episodes == 1 and buffer.default_episodes == 0
    summary1 = buffer.episode_summaries[0]
    assert summary1["length"] == 31 and summary1["transitions"] == 30
    assert summary1["episode_id"] == 0
    assert summary1["return"] == pytest.approx(sum(0.5 * i for i in range(30)))
    assert buffer.total_stored == 31 <= buffer.capacity_transitions

    _fill_episode(buffer, 12, 100, 251, {"randomized": False, "palette": "default"})
    assert buffer.completed_episodes == 2
    assert buffer.total_stored == 13, "episode 1 (31 entries) must be evicted FIFO"
    assert len(buffer.completed) == 1
    episode2 = buffer.completed[0]
    assert episode2.meta["episode_id"] == 1
    assert episode2.meta["randomized"] is False
    assert buffer.default_episodes == 1
    dones_range = episode2.get_range("done", 9, 4)
    assert dones_range.tolist() == [False, False, True, False]
    assert int(episode2.get_range("rgb", 12, 1)[0, 0, 0, 0]) == 251
    assert np.allclose(episode2.get_range("action", 12, 1), 0.0)
    assert np.allclose(episode2.get_range("hud", 12, 1).astype(np.float32), 99.0)
    assert episode2.get_range("reward", 12, 1)[0] == pytest.approx(0.0)

    for i in range(5):
        rgb = np.full((4, 4, 3), 200 + i, dtype=np.uint8)
        buffer.add_transition(
            rgb,
            np.zeros(7, dtype=np.float32),
            np.array([0.0, 0.5, 0.0], dtype=np.float32),
            reward=1.0,
            done=False,
            meta={"randomized": True, "palette": "randomized"} if i == 0 else None,
        )
    assert buffer.can_sample(4)
    assert buffer.can_sample(5)
    assert buffer.can_sample(13)
    assert not buffer.can_sample(14)
    assert buffer.current.length == 5
    assert buffer.total_stored == 13 + 5

    rng = np.random.default_rng(0)
    for _ in range(5):
        batch = buffer.sample(batch_size=8, batch_length=4, rng=rng)
        assert batch["rgb"].shape == (8, 4, 4, 4, 3)
        assert batch["rgb"].dtype == np.uint8
        assert batch["hud"].shape == (8, 4, 7) and batch["hud"].dtype == np.float32
        assert batch["actions"].shape == (8, 4, 3)
        assert batch["rewards"].shape == (8, 4)
        assert batch["dones"].shape == (8, 4) and batch["dones"].dtype == bool
        for b in range(8):
            start = int(batch["starts"][b])
            if batch["episode_ids"][b] == 1:
                assert 0 <= start <= 13 - 4
                source = episode2
            else:
                assert batch["episode_ids"][b] == -1
                assert 0 <= start <= 5 - 4
                source = buffer.current
            assert np.array_equal(batch["rgb"][b], source.get_range("rgb", start, 4))
            assert np.allclose(batch["actions"][b], source.get_range("action", start, 4))
            assert np.allclose(batch["rewards"][b], source.get_range("reward", start, 4))
            assert np.array_equal(batch["dones"][b], source.get_range("done", start, 4))
            assert int(batch["rgb"][b, 0, 0, 0, 0]) == int(
                source.get_range("rgb", start, 1)[0, 0, 0, 0]
            )
    assert buffer.status()["completed_episodes"] == 2
    with pytest.raises(ValueError):
        buffer.sample(batch_size=2, batch_length=14, rng=rng)

    _fill_episode(buffer, 20, 150, 252, None)
    assert buffer.total_stored <= buffer.capacity_transitions
    assert buffer.completed_episodes == 3
    assert len(buffer.completed) == 2


# ---------------------------------------------------------------------------
# Tiny real-environment trainer smoke
# ---------------------------------------------------------------------------


def test_tiny_trainer_smoke_real_env_cpu(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    summary = main(
        default_config=DEFAULT_CONFIG,
        argv=[
            "--run-dir",
            str(run_dir),
            "--env-steps",
            "16",
            "--batch-size",
            "2",
            "--batch-length",
            "4",
            "--train-ratio",
            "2",
            "--horizon",
            "3",
            "--pretrain-steps",
            "4",
            "--capacity-frames",
            "64",
            "--log-interval",
            "1",
            "--no-amp",
            "--device",
            "cpu",
            "--seed",
            "0",
        ],
    )
    assert summary["totals"]["env_frames"] == 16
    assert summary["totals"]["agent_steps"] == 8
    assert summary["totals"]["updates"] >= 1
    assert summary["nan_count"] == 0
    assert summary["config"]["total_env_steps"] == 16
    assert summary["config"]["rep_loss"] == "r2dreamer"
    assert summary["timing"]["wall_time_s"] > 0.0
    assert summary["peak_vram_mib"] == 0.0
    assert summary["params"]["inference"] == 5_078_500
    assert summary["params"]["training_total"] == 7_768_930

    metrics_path = run_dir / "metrics.jsonl"
    summary_path = run_dir / "summary.json"
    export_path = run_dir / "model_inference.pt"
    assert metrics_path.exists() and summary_path.exists() and export_path.exists()
    rows = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) >= 1
    for row in rows:
        assert row["nan_count"] == 0
        for key, value in row.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                assert math.isfinite(float(value)), key
        for key in (
            "wm_total",
            "wm_kl_dyn",
            "wm_kl_rep",
            "wm_reward",
            "wm_continue",
            "wm_barlow",
        ):
            assert key in row
        assert row["collect_time_s"] >= 0.0 and row["train_time_s"] > 0.0
    on_disk_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert on_disk_summary["nan_count"] == 0
    assert "loss_trend" in on_disk_summary and "first_half" in on_disk_summary["loss_trend"]

    payload = torch.load(export_path, map_location="cpu", weights_only=True)
    assert set(payload.keys()) == {"format_version", "config", "state_dict"}
    total_export_params = 0
    for key, value in payload["state_dict"].items():
        assert key.split(".", 1)[0] in ("encoder", "rssm", "actor"), key
        assert value.dtype == torch.float32 and value.device.type == "cpu", key
        total_export_params += value.numel()
    assert total_export_params == summary["params"]["inference"]
    assert summary["export"]["size_bytes"] == export_path.stat().st_size

    agent = R2DreamerAgent(export_path, device="cpu")
    obs = np.zeros((96, 96, 3), dtype=np.uint8)
    agent.reset(0)
    action = agent.predict(obs)
    assert action.shape == (3,) and action.dtype == np.float32
    assert np.isfinite(action).all()
