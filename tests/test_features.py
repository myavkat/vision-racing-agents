"""Unit tests for the shared feature extractor and HUD telemetry parser."""

from __future__ import annotations

import time

import numpy as np
import pytest
import torch

from vision_racing.envs.wrappers import make_eval_env
from vision_racing.features.extractor import (
    HUD_DIM,
    HUD_SCALE,
    FeatureExtractor,
    extract_features,
    extract_hud,
    extract_spatial,
    normalize_hud,
    spatial_features_from_rgb_torch,
)


def test_spatial_shape_dtype_and_ranges() -> None:
    rng = np.random.default_rng(0)
    obs = rng.integers(0, 256, size=(96, 96, 3), dtype=np.uint8)
    spatial, hud = extract_features(obs, size=64)
    assert spatial.shape == (4, 64, 64)
    assert spatial.dtype == np.float32
    assert np.isfinite(spatial).all()
    assert float(spatial.min()) >= 0.0 and float(spatial.max()) <= 1.0
    assert hud.shape == (HUD_DIM,)
    assert hud.dtype == np.float32
    assert np.isfinite(hud).all()
    spatial84 = extract_spatial(obs, size=84)
    assert spatial84.shape == (4, 84, 84)


def test_sobel_detects_isoluminant_color_edge() -> None:
    # Two colors with nearly equal Rec.601 luminance but different RGB vectors.
    left = np.array([180, 0, 0], dtype=np.float32)
    right = np.array([0, 92, 0], dtype=np.float32)
    luma = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    lum_left = float(luma @ left)
    lum_right = float(luma @ right)
    assert abs(lum_left - lum_right) < 1.0
    obs = np.zeros((96, 96, 3), dtype=np.uint8)
    obs[:84, :48] = left.astype(np.uint8)
    obs[:84, 48:] = right.astype(np.uint8)
    spatial = extract_spatial(obs, size=64)
    color_edge = spatial[3]
    # Boundary around column 32 should have a strong edge even when grayscale
    # luminance is nearly constant across the split.
    boundary_profile = color_edge.max(axis=0)
    assert float(boundary_profile[28:36].max()) > 0.25
    assert float(color_edge[:, :20].mean()) < 0.05
    assert float(color_edge[:, 44:].mean()) < 0.05


def test_sobel_uniform_image_and_permutation_invariance() -> None:
    obs = np.zeros((96, 96, 3), dtype=np.uint8)
    obs[:84] = np.array([80, 140, 200], dtype=np.uint8)
    spatial = extract_spatial(obs, size=64)
    # Interior gradients are zero; zero padding only affects the outer border.
    assert float(spatial[3, 2:-2, 2:-2].max()) <= 1e-6
    rng = np.random.default_rng(1)
    noise = rng.integers(0, 256, size=(84, 96, 3), dtype=np.uint8)
    obs[:84] = noise
    base = extract_spatial(obs, size=64)
    perm = obs[:, :, [2, 0, 1]]
    permuted = extract_spatial(perm, size=64)
    np.testing.assert_allclose(base[3], permuted[3], atol=1e-6)
    # RGB channels follow the permutation (new order [2, 0, 1]), edge unchanged.
    np.testing.assert_allclose(base[0], permuted[1], atol=1e-6)
    np.testing.assert_allclose(base[1], permuted[2], atol=1e-6)
    np.testing.assert_allclose(base[2], permuted[0], atol=1e-6)


def test_batch_and_torch_spatial_parity() -> None:
    rng = np.random.default_rng(2)
    obs_batch = rng.integers(0, 256, size=(3, 96, 96, 3), dtype=np.uint8)
    fe = FeatureExtractor(spatial_size=64)
    spatial_batch, hud_batch = fe.extract_batch(obs_batch)
    assert spatial_batch.shape == (3, 4, 64, 64)
    assert hud_batch.shape == (3, 7)
    for i in range(3):
        spatial, hud = fe.extract(obs_batch[i])
        np.testing.assert_allclose(spatial_batch[i], spatial, atol=1e-6)
        np.testing.assert_allclose(hud_batch[i], hud, atol=1e-6)
        rgb = torch.from_numpy(np.ascontiguousarray(spatial[:3].transpose(1, 2, 0)))[None]
        torch_spatial = spatial_features_from_rgb_torch(rgb)[0].numpy()
        np.testing.assert_allclose(torch_spatial, spatial, atol=1e-5)
    # Batched torch call matches the numpy batch spatial features.
    rgb_batch = np.ascontiguousarray(spatial_batch[:, :3].transpose(0, 2, 3, 1))
    torch_out = spatial_features_from_rgb_torch(torch.from_numpy(rgb_batch))
    np.testing.assert_allclose(torch_out.numpy(), spatial_batch, atol=1e-5)


def test_hud_empty_black_and_channel_permutation_invariance() -> None:
    obs = np.zeros((96, 96, 3), dtype=np.uint8)
    hud = extract_hud(obs)
    np.testing.assert_allclose(hud, np.zeros(7, dtype=np.float32), atol=1e-6)
    env = make_eval_env(domain_randomize=True)
    try:
        obs, _ = env.reset(seed=1000)
        for _ in range(30):
            obs, _, terminated, truncated, _ = env.step(
                np.array([0.2, 1.0, 0.0], dtype=np.float32)
            )
            if terminated or truncated:
                break
        base = extract_hud(obs)
        # HUD parsing relies on max(R, G, B), so RGB channel permutations of
        # the HUD leave the extracted telemetry identical.
        permuted = obs.copy()
        permuted[84:96] = obs[84:96][:, :, [2, 0, 1]]
        np.testing.assert_allclose(extract_hud(permuted), base, atol=1e-6)
    finally:
        env.close()


@pytest.mark.parametrize("domain_randomize", [False, True])
def test_hud_extractor_matches_env_state(domain_randomize: bool) -> None:
    env = make_eval_env(domain_randomize=domain_randomize)
    rng = np.random.default_rng(777)
    truth: list[np.ndarray] = []
    estimate: list[np.ndarray] = []
    try:
        for seed in (1000, 1001):
            obs, _ = env.reset(seed=seed)
            for t in range(70):
                if t < 20:
                    action = np.array([0.0, 1.0, 0.0], dtype=np.float32)
                elif t < 38:
                    action = np.array([1.0, 0.6, 0.0], dtype=np.float32)
                elif t < 52:
                    action = np.array([-1.0, 0.6, 0.0], dtype=np.float32)
                else:
                    action = np.array(
                        [
                            float(rng.uniform(-0.7, 0.7)),
                            float(rng.uniform(0.0, 1.0)),
                            0.0,
                        ],
                        dtype=np.float32,
                    )
                obs, _, terminated, truncated, _ = env.step(action)
                if terminated or truncated:
                    break
                car = env.unwrapped.car
                truth.append(
                    [
                        float(np.hypot(*car.hull.linearVelocity)),
                        *[float(wheel.omega) for wheel in car.wheels],
                        float(car.wheels[0].joint.angle),
                        float(car.hull.angularVelocity),
                    ]
                )
                estimate.append(extract_hud(obs))
    finally:
        env.close()
    truth_arr = np.asarray(truth, dtype=np.float64)
    est_arr = np.asarray(estimate, dtype=np.float64)
    assert truth_arr.shape == est_arr.shape and len(truth_arr) > 60
    for j in range(5):
        if j == 0:
            assert np.corrcoef(truth_arr[:, j], est_arr[:, j])[0, 1] > 0.99
            assert np.mean(np.abs(truth_arr[:, j] - est_arr[:, j])) < 1.2
        else:
            assert np.corrcoef(truth_arr[:, j], est_arr[:, j])[0, 1] > 0.99
            assert np.mean(np.abs(truth_arr[:, j] - est_arr[:, j])) < 2.5
    assert np.corrcoef(truth_arr[:, 5], est_arr[:, 5])[0, 1] > 0.995
    assert np.mean(np.abs(truth_arr[:, 5] - est_arr[:, 5])) < 0.02
    assert np.corrcoef(truth_arr[:, 6], est_arr[:, 6])[0, 1] > 0.99
    assert np.mean(np.abs(truth_arr[:, 6] - est_arr[:, 6])) < 0.25


def test_normalize_hud_numpy_and_torch() -> None:
    hud = np.arange(7, dtype=np.float32) + 1.0
    norm = normalize_hud(hud)
    np.testing.assert_allclose(norm, hud / HUD_SCALE)
    t_norm = normalize_hud(torch.from_numpy(hud))
    assert isinstance(t_norm, torch.Tensor)
    np.testing.assert_allclose(t_norm.numpy(), norm, rtol=1e-6)


def test_feature_extractor_cpu_speed() -> None:
    rng = np.random.default_rng(3)
    obs = rng.integers(0, 256, size=(96, 96, 3), dtype=np.uint8)
    fe = FeatureExtractor(64)
    for _ in range(5):
        fe.extract(obs)
    n = 100
    started = time.perf_counter()
    for _ in range(n):
        fe.extract(obs)
    mean_ms = (time.perf_counter() - started) / n * 1000.0
    assert mean_ms < 3.0, f"Feature extraction too slow: {mean_ms:.3f} ms"
