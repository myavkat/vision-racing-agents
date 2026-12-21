"""Shared observation preprocessing for both CarRacing-v3 algorithms.

The raw observation is a ``(96, 96, 3)`` ``uint8`` RGB frame from
Gymnasium ``CarRacing-v3`` (version 1.2.2). Rows ``0:84`` show the driving
view and rows ``84:96`` contain the 12-pixel telemetry HUD.

Spatial features (``4 x size x size`` float32):
    * channels 0-2: cropped driving view resized to ``size x size``, RGB in [0, 1]
    * channel 3: hue-agnostic Color-Sobel edge magnitude in [0, 1]

HUD telemetry (7 float32 physical units):
    ``[speed, abs_1, abs_2, abs_3, abs_4, steering_angle, angular_velocity]``

The HUD parser measures bar extent using luminance ``max(R, G, B)`` above the
black HUD background. It never tests for specific bar RGB hues. The geometry
and luminance calibration were verified empirically over 20 seeds under both
``domain_randomize=False`` and ``domain_randomize=True``:

* HUD background: rows 84..95 are pure black; reward digits occupy columns 1..10.
* Vertical bars (base at y=93.6, 2.4 observation pixels per unit value):
    - speed (white): columns 12..13 (column 14 is a 39% blend)
    - ABS wheel 0 (blue): columns 17..18
    - ABS wheel 1 (blue): column 20 (columns 19 and 21 are blends)
    - ABS wheel 2 (purple): columns 22..23
    - ABS wheel 3 (purple): columns 24..25
* Horizontal bars (rows 86..91, base at x=48 for steering and x=72 for gyro,
  2.4 observation pixels per unit value):
    - steering (green): extends right for positive bar value, left for negative
    - gyroscope (red): extends right for positive bar value, left for negative
* Bar hues are fixed by ``_render_indicators`` and are unaffected by domain
  randomization. Negative vertical bars extend below the baseline into rows
  94..95; the parser detects that mass and returns a negative value.

The module is pure NumPy plus an optional PyTorch helper for batched training.
"""

from __future__ import annotations

import functools
from typing import Any

import numpy as np

try:  # pragma: no cover - torch is a required project dependency
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

OBS_SHAPE = (96, 96, 3)
SPATIAL_ROW_END = 84
HUD_ROW_START = 84
HUD_ROW_END = 96
HUD_DIM = 7
SPATIAL_CHANNELS = 4

# HUD bar geometry (Gymnasium 1.2.2 CarRacing._render_indicators).
HUD_COLS_SPEED = (12, 13)
HUD_COLS_ABS = ((17, 18), (20,), (22, 23), (24, 25))
HUD_STEER_BASE = 48
HUD_GYRO_BASE = 72
HUD_STEER_LEFT = 30
HUD_STEER_RIGHT = 60
HUD_GYRO_RIGHT = 95

# Empirical luminance-to-bar-value calibrations (see module docstring).
# mass is mean luminance over the pure bar columns and all 12 HUD rows for
# vertical bars, and summed luminance over the bar-side pixels for horizontal
# bars. Slopes and intercepts absorb pygame smoothscale anti-aliasing.
_VERT_SLOPE = 0.1998
_VERT_INTERCEPT = 0.0146
_HORIZ_SLOPE = 11.74
_HORIZ_INTERCEPT = 0.42

# CarRacing-v3 indicator render scales:
#   speed bar value = 0.02 * speed
#   abs_i bar value = 0.01 * wheel_i.omega
#   steering bar value = -10.0 * wheel_0.joint.angle
#   gyro bar value = -0.8 * hull.angularVelocity
_SPEED_RENDER_SCALE = 0.02
_ABS_RENDER_SCALE = 0.01
_STEER_RENDER_SCALE = -10.0
_GYRO_RENDER_SCALE = -0.8

# Fixed scales for feeding physical telemetry into neural networks.
HUD_SCALE = np.array(
    [100.0, 200.0, 200.0, 200.0, 200.0, 0.5, 5.0],
    dtype=np.float32,
)

# Maximum possible Color-Sobel magnitude over three RGB channels:
# per-channel |Gx| <= 4, |Gy| <= 4 => sqrt(3 * (4^2 + 4^2)) = 4 * sqrt(6).
_SOBEL_NORM = float(4.0 * np.sqrt(6.0))
_SOBEL_KX = np.array([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=np.float32)
_SOBEL_KY = _SOBEL_KX.T.copy()


def _validate_obs(obs: np.ndarray) -> np.ndarray:
    arr = np.asarray(obs)
    if arr.shape != OBS_SHAPE:
        raise ValueError(f"Expected observation shape {OBS_SHAPE}, got {arr.shape}")
    return arr


def _extract_hud_from_hud(hud: np.ndarray) -> np.ndarray:
    """Parse 7 physical telemetry values from a (12, 96, 3) HUD in [0, 1]."""
    lum = np.clip(hud.max(axis=2), 0.0, 1.0)

    def vertical_bar(cols: tuple[int, ...]) -> float:
        mass = float(lum[:, list(cols)].mean())
        # Rows 94..95 lie below the vertical bar baseline at y=93.6.
        bottom_mass = float(lum[10:12, list(cols)].mean())
        magnitude = max((mass - _VERT_INTERCEPT) / _VERT_SLOPE, 0.0)
        if bottom_mass > 0.02:
            return -magnitude
        return magnitude

    def horizontal_bar(right: float, left: float) -> float:
        diff = right - left
        side = right if diff >= 0.0 else left
        magnitude = max((side - _HORIZ_INTERCEPT) / _HORIZ_SLOPE, 0.0)
        return magnitude if diff >= 0.0 else -magnitude

    speed_bar = vertical_bar(HUD_COLS_SPEED)
    abs_bars = [vertical_bar(cols) for cols in HUD_COLS_ABS]

    # Separate the steering and gyro bars as contiguous lit column segments
    # anchored at their baseline boundaries x=48 and x=72. This keeps a long
    # gyro bar from contaminating the steering measurement (and vice versa)
    # using luminance only. Columns 0..27 are excluded (reward digits and the
    # vertical speed/ABS bars).
    col_mass = lum.sum(axis=0)
    scan_start = HUD_STEER_LEFT
    scan_end = HUD_GYRO_RIGHT
    segments: list[tuple[int, int]] = []
    seg_start: int | None = None
    for col in range(scan_start, scan_end):
        if col_mass[col] > 0.05:
            if seg_start is None:
                seg_start = col
        elif seg_start is not None:
            segments.append((seg_start, col))
            seg_start = None
    if seg_start is not None:
        segments.append((seg_start, scan_end))

    steer_seg = next(
        (seg for seg in segments if seg[0] <= HUD_STEER_BASE < seg[1]), None
    )
    gyro_seg = next((seg for seg in segments if seg[0] <= HUD_GYRO_BASE < seg[1]), None)
    # Negative horizontal bars leak a small anti-aliased amount into the
    # column to the right of their baseline, so accept a segment ending at 48/72.
    if steer_seg is None:
        steer_seg = next(
            (seg for seg in segments if seg[0] <= HUD_STEER_BASE <= seg[1]), None
        )
    if gyro_seg is None:
        gyro_seg = next(
            (seg for seg in segments if seg[0] <= HUD_GYRO_BASE <= seg[1]), None
        )

    merged = steer_seg is not None and gyro_seg is not None and steer_seg == gyro_seg
    if merged and steer_seg is not None and gyro_seg is not None:
        steer_right, steer_left, gyro_right, gyro_left = _split_merged_bars(
            hud, lum, steer_seg[0], steer_seg[1]
        )
        steer_bar = horizontal_bar(steer_right, steer_left)
        gyro_bar = horizontal_bar(gyro_right, gyro_left)
    else:
        if steer_seg is None:
            steer_bar = 0.0
        else:
            s0, s1 = steer_seg
            steer_right = float(col_mass[HUD_STEER_BASE:s1].sum())
            steer_left = float(col_mass[s0:HUD_STEER_BASE].sum())
            steer_bar = horizontal_bar(steer_right, steer_left)
        if gyro_seg is None:
            gyro_bar = 0.0
        else:
            g0, g1 = gyro_seg
            gyro_right = float(col_mass[HUD_GYRO_BASE:g1].sum())
            gyro_left = float(col_mass[g0:HUD_GYRO_BASE].sum())
            gyro_bar = horizontal_bar(gyro_right, gyro_left)

    speed = speed_bar / _SPEED_RENDER_SCALE
    abs_values = [bar / _ABS_RENDER_SCALE for bar in abs_bars]
    steering = steer_bar / _STEER_RENDER_SCALE
    angular_velocity = gyro_bar / _GYRO_RENDER_SCALE
    return np.array(
        [speed, *abs_values, steering, angular_velocity],
        dtype=np.float32,
    )


def _split_merged_bars(
    hud: np.ndarray, lum: np.ndarray, s0: int, s1: int
) -> tuple[float, float, float, float]:
    """Separate touching steering and gyro bars inside one merged segment.

    Primary measurements use luminance extents. When the steering bar extends
    right and the gyro bar extends left far enough for anti-aliasing to connect
    them, this helper separates pixels by their normalized color direction
    relative to anchors sampled next to each baseline. No specific RGB hue is
    hardcoded; if the two bar hues are indistinguishable it falls back to a
    spatial split at column 60.
    """

    def anchor(lo: int, hi: int) -> np.ndarray | None:
        region = hud[:, lo:hi]
        region_lum = lum[:, lo:hi]
        mask = region_lum > 0.1
        if not mask.any():
            return None
        vector = region[mask].mean(axis=0)
        norm = float(np.linalg.norm(vector))
        if norm < 1e-6:
            return None
        return vector / norm

    c_steer = anchor(HUD_STEER_BASE, HUD_STEER_BASE + 2)
    c_gyro = anchor(HUD_GYRO_BASE - 2, HUD_GYRO_BASE)
    if c_steer is None or c_gyro is None or float(np.dot(c_steer, c_gyro)) > 0.95:
        steer_mask = np.zeros_like(lum, dtype=bool)
        gyro_mask = np.zeros_like(lum, dtype=bool)
        steer_mask[:, s0:HUD_STEER_RIGHT] = lum[:, s0:HUD_STEER_RIGHT] > 0.02
        gyro_mask[:, HUD_STEER_RIGHT:s1] = lum[:, HUD_STEER_RIGHT:s1] > 0.02
    else:
        seg_rgb = hud[:, s0:s1]
        norms = np.linalg.norm(seg_rgb, axis=2, keepdims=True)
        directions = seg_rgb / np.maximum(norms, 1e-6)
        sim_steer = np.sum(directions * c_steer, axis=2)
        sim_gyro = np.sum(directions * c_gyro, axis=2)
        lit = lum[:, s0:s1] > 0.02
        steer_mask = np.zeros_like(lum, dtype=bool)
        gyro_mask = np.zeros_like(lum, dtype=bool)
        steer_mask[:, s0:s1] = lit & (sim_steer >= sim_gyro)
        gyro_mask[:, s0:s1] = lit & (sim_steer < sim_gyro)

    steer_cols = np.where(steer_mask, lum, 0.0).sum(axis=0)
    gyro_cols = np.where(gyro_mask, lum, 0.0).sum(axis=0)
    steer_right = float(steer_cols[HUD_STEER_BASE:s1].sum())
    steer_left = float(steer_cols[s0:HUD_STEER_BASE].sum())
    gyro_right = float(gyro_cols[HUD_GYRO_BASE:s1].sum())
    gyro_left = float(gyro_cols[s0:HUD_GYRO_BASE].sum())
    return steer_right, steer_left, gyro_right, gyro_left


def extract_hud(obs: np.ndarray) -> np.ndarray:
    """Extract 7D physical telemetry from the bottom 12 HUD rows.

    Returns ``[speed, abs_1, abs_2, abs_3, abs_4, steering_angle, gyro]``
    as ``float32`` in CarRacing physical units.
    """
    unit = _obs_to_unit_float(obs)
    return _extract_hud_from_hud(unit[HUD_ROW_START:HUD_ROW_END])


def normalize_hud(hud: np.ndarray | Any) -> np.ndarray | Any:
    """Scale physical HUD telemetry to roughly unit range for networks."""
    if torch is not None and isinstance(hud, torch.Tensor):
        scale = torch.as_tensor(HUD_SCALE, dtype=hud.dtype, device=hud.device)
        return hud / scale
    arr = np.asarray(hud, dtype=np.float32)
    return (arr / HUD_SCALE).astype(np.float32)


@functools.lru_cache(maxsize=16)
def _linear_weights(
    src_size: int, dst_size: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bilinear sampling indices and weights, matching align_corners=False."""
    scale = src_size / float(dst_size)
    coords = (np.arange(dst_size, dtype=np.float32) + 0.5) * scale - 0.5
    coords = np.clip(coords, 0.0, src_size - 1.0)
    i0 = np.floor(coords).astype(np.int32)
    i1 = np.minimum(i0 + 1, src_size - 1)
    weight = (coords - i0).astype(np.float32)
    return i0, i1, weight


def _obs_to_unit_float(obs: np.ndarray) -> np.ndarray:
    arr = _validate_obs(obs)
    if np.issubdtype(arr.dtype, np.floating):
        out = arr.astype(np.float32)
        if out.size and float(out.max()) > 1.0 + 1e-6:
            out = out / 255.0
    else:
        out = arr.astype(np.float32) / 255.0
    return np.clip(out, 0.0, 1.0)


def _resize_crop(obs: np.ndarray, size: int) -> np.ndarray:
    """Resize obs[:84] to (size, size, 3) float32 RGB in [0, 1]."""
    if size < 1:
        raise ValueError(f"size must be positive, got {size}")
    img = _obs_to_unit_float(obs)[:SPATIAL_ROW_END]
    x0, x1, wx = _linear_weights(img.shape[1], size)
    y0, y1, wy = _linear_weights(img.shape[0], size)
    horizontal = (
        (1.0 - wx)[None, :, None] * img[:, x0] + wx[None, :, None] * img[:, x1]
    )
    resized = (
        (1.0 - wy)[:, None, None] * horizontal[y0]
        + wy[:, None, None] * horizontal[y1]
    )
    return np.clip(resized, 0.0, 1.0).astype(np.float32)


def _sobel_edge(rgb: np.ndarray) -> np.ndarray:
    """Vector RGB Color-Sobel edge magnitude for (H, W, 3) RGB in [0, 1]."""
    padded = np.pad(rgb, ((1, 1), (1, 1), (0, 0)), mode="constant")
    gx = (
        padded[:-2, 2:]
        + 2.0 * padded[1:-1, 2:]
        + padded[2:, 2:]
        - padded[:-2, :-2]
        - 2.0 * padded[1:-1, :-2]
        - padded[2:, :-2]
    )
    gy = (
        padded[2:, :-2]
        + 2.0 * padded[2:, 1:-1]
        + padded[2:, 2:]
        - padded[:-2, :-2]
        - 2.0 * padded[:-2, 1:-1]
        - padded[:-2, 2:]
    )
    magnitude = np.sqrt(np.sum(gx * gx + gy * gy, axis=2)) / _SOBEL_NORM
    return np.clip(magnitude, 0.0, 1.0).astype(np.float32)


def extract_spatial(obs: np.ndarray, size: int = 64) -> np.ndarray:
    """Return (4, size, size) float32 spatial features for one observation."""
    rgb = _resize_crop(obs, size)
    edge = _sobel_edge(rgb)
    out = np.empty((SPATIAL_CHANNELS, size, size), dtype=np.float32)
    out[:3] = rgb.transpose(2, 0, 1)
    out[3] = edge
    return out


def extract_features(
    obs: np.ndarray, size: int = 64
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(spatial (4, size, size), hud (7,))`` for one observation."""
    return extract_spatial(obs, size), extract_hud(obs)


def spatial_features_from_rgb_torch(rgb: Any) -> Any:
    """Torch equivalent of RGB -> 4-channel spatial features.

    Args:
        rgb: Tensor of shape ``(B, H, W, 3)`` or ``(H, W, 3)`` with RGB in [0, 1].

    Returns:
        Tensor of shape ``(B, 4, H, W)`` (or ``(4, H, W)``) with normalized RGB
        and Color-Sobel edge magnitude. Uses zero padding and the same
        normalization as the NumPy extractor.
    """
    if torch is None or F is None:  # pragma: no cover
        raise ImportError("PyTorch is required for spatial_features_from_rgb_torch")
    squeeze = rgb.ndim == 3
    if squeeze:
        rgb = rgb.unsqueeze(0)
    if rgb.ndim != 4 or rgb.shape[-1] != 3:
        raise ValueError(f"Expected rgb shape (B, H, W, 3), got {tuple(rgb.shape)}")
    x = rgb.permute(0, 3, 1, 2).contiguous()
    dtype, device = x.dtype, x.device
    kx = torch.as_tensor(_SOBEL_KX, dtype=dtype, device=device)
    ky = torch.as_tensor(_SOBEL_KY, dtype=dtype, device=device)
    weight_x = kx.view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    weight_y = ky.view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    gx = F.conv2d(x, weight_x, padding=1, groups=3)
    gy = F.conv2d(x, weight_y, padding=1, groups=3)
    magnitude = torch.sqrt(torch.sum(gx * gx + gy * gy, dim=1, keepdim=True))
    edge = (magnitude / _SOBEL_NORM).clamp(0.0, 1.0)
    out = torch.cat([x, edge], dim=1)
    return out[0] if squeeze else out


class FeatureExtractor:
    """Stateful convenience wrapper around the shared feature functions."""

    spatial_size: int
    spatial_channels: int
    hud_dim: int

    def __init__(self, spatial_size: int = 64) -> None:
        if spatial_size < 1:
            raise ValueError(f"spatial_size must be positive, got {spatial_size}")
        self.spatial_size = int(spatial_size)
        self.spatial_channels = SPATIAL_CHANNELS
        self.hud_dim = HUD_DIM

    def extract_hud(self, obs: np.ndarray) -> np.ndarray:
        return extract_hud(obs)

    def extract_spatial(self, obs: np.ndarray) -> np.ndarray:
        return extract_spatial(obs, self.spatial_size)

    def extract(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.extract_spatial(obs), self.extract_hud(obs)

    def __call__(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.extract(obs)

    def resize_rgb_uint8(self, obs: np.ndarray) -> np.ndarray:
        """Resized cropped RGB as uint8 (S, S, 3), for compact replay storage."""
        rgb = _resize_crop(obs, self.spatial_size)
        return np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)

    def extract_batch(self, obs_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized extraction for a batch of observations ``(N, 96, 96, 3)``."""
        arr = np.asarray(obs_batch)
        if arr.ndim != 4 or arr.shape[1:] != OBS_SHAPE:
            raise ValueError(f"Expected batch shape (N, 96, 96, 3), got {arr.shape}")
        n = arr.shape[0]
        size = self.spatial_size
        if np.issubdtype(arr.dtype, np.floating):
            unit = arr.astype(np.float32)
            if unit.size and float(unit.max()) > 1.0 + 1e-6:
                unit = unit / 255.0
        else:
            unit = arr.astype(np.float32) / 255.0
        unit = np.clip(unit, 0.0, 1.0)
        crop = unit[:, :SPATIAL_ROW_END]
        x0, x1, wx = _linear_weights(crop.shape[2], size)
        y0, y1, wy = _linear_weights(crop.shape[1], size)
        horizontal = (
            (1.0 - wx)[None, None, :, None] * crop[:, :, x0]
            + wx[None, None, :, None] * crop[:, :, x1]
        )
        resized = (
            (1.0 - wy)[None, :, None, None] * horizontal[:, y0]
            + wy[None, :, None, None] * horizontal[:, y1]
        ).astype(np.float32)
        resized = np.clip(resized, 0.0, 1.0)
        padded = np.pad(resized, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="constant")
        gx = (
            padded[:, :-2, 2:]
            + 2.0 * padded[:, 1:-1, 2:]
            + padded[:, 2:, 2:]
            - padded[:, :-2, :-2]
            - 2.0 * padded[:, 1:-1, :-2]
            - padded[:, 2:, :-2]
        )
        gy = (
            padded[:, 2:, :-2]
            + 2.0 * padded[:, 2:, 1:-1]
            + padded[:, 2:, 2:]
            - padded[:, :-2, :-2]
            - 2.0 * padded[:, :-2, 1:-1]
            - padded[:, :-2, 2:]
        )
        edge = np.sqrt(np.sum(gx * gx + gy * gy, axis=3)) / _SOBEL_NORM
        spatial = np.empty((n, SPATIAL_CHANNELS, size, size), dtype=np.float32)
        spatial[:, :3] = resized.transpose(0, 3, 1, 2)
        spatial[:, 3] = np.clip(edge, 0.0, 1.0)
        hud = np.empty((n, HUD_DIM), dtype=np.float32)
        for i in range(n):
            hud[i] = extract_hud(arr[i])
        return spatial, hud


__all__ = [
    "FeatureExtractor",
    "HUD_DIM",
    "HUD_SCALE",
    "OBS_SHAPE",
    "SPATIAL_CHANNELS",
    "extract_features",
    "extract_hud",
    "extract_spatial",
    "normalize_hud",
    "spatial_features_from_rgb_torch",
]
