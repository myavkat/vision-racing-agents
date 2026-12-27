#!/usr/bin/env python3
"""Render singular (telemetry-overlay) and aggregate (ghost-pack) MP4 videos.

Both modes pipe raw RGB frames directly into ``ffmpeg`` to produce a single
H.264 ``.mp4`` file with no intermediate image dumps.

Examples:
    # Singular run with Yosh-style observation/state overlay
    python scripts/render_videos.py singular \
        --algo impala_gru_rppo \
        --weights runs/impala_gru_rppo_smoke/model_inference.pt \
        --seed 1000 --max-steps 400 \
        --out runs/videos/rppo_seed1000.mp4

    # Aggregate multi-checkpoint ghost pack on one track
    python scripts/render_videos.py aggregate \
        --run "rppo_smoke=impala_gru_rppo:runs/impala_gru_rppo_smoke/model_inference.pt" \
        --run "r2_smoke=compact_r2dreamer:runs/compact_r2dreamer_smoke/model_inference.pt" \
        --seed 1000 --camera top3 --max-steps 400 \
        --out runs/videos/aggregate_seed1000.mp4
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import gymnasium as gym
import numpy as np
import pygame
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from vision_racing.features.extractor import extract_features  # noqa: E402

VIDEO_W = 1280
VIDEO_H = 720
FPS = 30

# CarRacing-v3 car hull polygon approximate shape (in Box2D meters, local frame,
# nose along +y). Matches gym's CarDynamics scale visually.
_CAR_BODY_PTS = [
    (-1.0, -2.0),
    (1.0, -2.0),
    (1.2, -0.5),
    (0.7, 1.8),
    (-0.7, 1.8),
    (-1.2, -0.5),
]
_WHEEL_OFFSETS = [
    (-1.35, 1.35),
    (1.35, 1.35),
    (-1.35, -1.35),
    (1.35, -1.35),
]


def _load_yaml(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping: {path}")
    return data


def _build_agent(
    algo: str,
    weights: Path,
    algo_config_path: Path | None = None,
    device: str = "cpu",
) -> Any:
    cfg_path = algo_config_path or (REPO_ROOT / "configs" / f"{algo}.yaml")
    config = _load_yaml(cfg_path)
    if algo == "impala_gru_rppo":
        from vision_racing.algos.impala_gru_rppo.agent_adapter import RppoAgent

        return RppoAgent(weights, config=config, device=device)
    if algo == "compact_r2dreamer":
        from vision_racing.algos.compact_r2dreamer.agent_adapter import R2DreamerAgent

        return R2DreamerAgent(weights, config=config, device=device)
    raise ValueError(f"Unknown algorithm {algo!r}")


class _FFmpegWriter:
    """Stream raw RGB24 frames directly to ffmpeg as H.264 MP4."""

    def __init__(self, out_path: Path, width: int, height: int, fps: int = FPS) -> None:
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("ffmpeg is required on PATH to encode MP4 videos.")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self.out_path = out_path
        self.width = width
        self.height = height
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "21",
            "-preset",
            "fast",
            "-movflags",
            "+faststart",
            str(out_path),
        ]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, surface: pygame.Surface) -> None:
        assert self._proc.stdin is not None
        raw = pygame.image.tobytes(surface, "RGB")
        self._proc.stdin.write(raw)

    def close(self) -> None:
        if self._proc.stdin is not None:
            self._proc.stdin.close()
        rc = self._proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg exited with status {rc}")

    def __enter__(self) -> _FFmpegWriter:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _font(size: int, bold: bool = False) -> pygame.font.Font:
    return pygame.font.SysFont("dejavusansmono", size, bold=bold)


def _draw_centered_bar(
    surface: pygame.Surface,
    x: int,
    y: int,
    w: int,
    h: int,
    value: float,
    vmax: float,
    color: tuple[int, int, int],
    label: str,
    font: pygame.font.Font,
    value_text: str,
) -> None:
    """Draw a bipolar bar centered at 0, styled after Yosh's telemetry panel."""
    lbl = font.render(label, True, (220, 226, 232))
    val_surf = font.render(value_text, True, (190, 200, 210))
    surface.blit(lbl, (x, y))
    surface.blit(val_surf, (x + w - val_surf.get_width(), y))

    bar_y = y + lbl.get_height() + 2
    pygame.draw.rect(surface, (28, 33, 40), (x, bar_y, w, h))
    pygame.draw.rect(surface, (110, 120, 132), (x, bar_y, w, h), 1)
    mid = x + w // 2
    pygame.draw.line(surface, (90, 100, 112), (mid, bar_y), (mid, bar_y + h - 1), 1)

    frac = float(np.clip(value / max(vmax, 1e-6), -1.0, 1.0))
    fill_w = int(abs(frac) * (w // 2 - 2))
    if fill_w > 0:
        if frac >= 0:
            pygame.draw.rect(surface, color, (mid + 1, bar_y + 2, fill_w, h - 4))
        else:
            pygame.draw.rect(surface, color, (mid - 1 - fill_w, bar_y + 2, fill_w, h - 4))
    # Tick cursor
    cx = mid + int(frac * (w // 2 - 2))
    pygame.draw.rect(surface, (245, 248, 250), (cx - 1, bar_y + 1, 3, h - 2))


def _draw_positive_bar(
    surface: pygame.Surface,
    x: int,
    y: int,
    w: int,
    h: int,
    value: float,
    vmax: float,
    color: tuple[int, int, int],
    label: str,
    font: pygame.font.Font,
    value_text: str,
) -> None:
    """Draw a [0, vmax] horizontal bar."""
    lbl = font.render(label, True, (220, 226, 232))
    val_surf = font.render(value_text, True, (190, 200, 210))
    surface.blit(lbl, (x, y))
    surface.blit(val_surf, (x + w - val_surf.get_width(), y))

    bar_y = y + lbl.get_height() + 2
    pygame.draw.rect(surface, (28, 33, 40), (x, bar_y, w, h))
    pygame.draw.rect(surface, (110, 120, 132), (x, bar_y, w, h), 1)
    frac = float(np.clip(value / max(vmax, 1e-6), 0.0, 1.0))
    fill_w = int(frac * (w - 4))
    if fill_w > 0:
        pygame.draw.rect(surface, color, (x + 2, bar_y + 2, fill_w, h - 4))


def _spatial_to_surface(arr: np.ndarray, size: int) -> pygame.Surface:
    """Convert (H, W, 3) uint8 RGB image to a scaled nearest-neighbor surface."""
    surf = pygame.surfarray.make_surface(arr.swapaxes(0, 1))
    return pygame.transform.scale(surf, (size, size))


def render_singular(args: argparse.Namespace) -> None:
    pygame.init()
    f_title = _font(19, bold=True)
    f_sec = _font(13, bold=True)
    f_lbl = _font(11)
    f_big = _font(26, bold=True)

    agent = _build_agent(args.algo, args.weights, args.algo_config, device=args.device)
    agent.reset(args.seed)

    env = gym.make(
        "CarRacing-v3",
        render_mode="rgb_array",
        continuous=True,
        domain_randomize=args.domain_randomize,
    )
    obs, _ = env.reset(seed=args.seed)
    unwrapped = env.unwrapped
    total_tiles = max(len(unwrapped.track), 1)

    canvas = pygame.Surface((VIDEO_W, VIDEO_H))
    panel_w = 310
    panel = pygame.Surface((panel_w, VIDEO_H), pygame.SRCALPHA)

    total_reward = 0.0
    steps = 0
    with _FFmpegWriter(args.out, VIDEO_W, VIDEO_H, fps=args.fps) as writer:
        for step in range(args.max_steps):
            action = agent.predict(obs)
            spatial, hud = extract_features(obs, size=64)
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += float(reward)
            steps = step + 1

            frame = env.render()
            if frame is None:
                continue
            # CarRacing-v3 rgb_array is (400, 600, 3) -> scale cleanly to 1280x720
            env_surf = pygame.surfarray.make_surface(frame.swapaxes(0, 1))
            env_surf = pygame.transform.smoothscale(env_surf, (VIDEO_W, VIDEO_H))
            canvas.blit(env_surf, (0, 0))

            # Left translucent observation & telemetry panel (Yosh style)
            panel.fill((12, 16, 22, 208))
            pygame.draw.line(
                panel, (56, 189, 248, 220), (panel_w - 1, 0), (panel_w - 1, VIDEO_H), 2
            )

            px = 16
            pw = panel_w - 32
            y = 14
            panel.blit(f_title.render("OBSERVATION", True, (248, 250, 252)), (px, y))
            y += 24
            meta = f"{args.algo}  |  seed {args.seed}"
            panel.blit(f_lbl.render(meta, True, (148, 163, 184)), (px, y))
            y += 22

            # HUD telemetry (extracted from obs[84:96])
            panel.blit(f_sec.render("STATE / HUD TELEMETRY", True, (56, 189, 248)), (px, y))
            y += 19
            speed, a1, a2, a3, a4, steer_ang, gyro = [float(v) for v in hud]
            _draw_positive_bar(
                panel, px, y, pw, 12, speed, 100.0, (241, 245, 249), "SPEED", f_lbl, f"{speed:5.1f}"
            )
            y += 30
            _draw_centered_bar(
                panel,
                px,
                y,
                pw,
                12,
                steer_ang,
                0.5,
                (74, 222, 128),
                "STEERING ANGLE",
                f_lbl,
                f"{steer_ang:+.2f}",
            )
            y += 30
            _draw_centered_bar(
                panel,
                px,
                y,
                pw,
                12,
                gyro,
                5.0,
                (248, 113, 113),
                "ANGULAR VEL (GYRO)",
                f_lbl,
                f"{gyro:+.2f}",
            )
            y += 30

            panel.blit(f_lbl.render("ABS WHEEL SENSORS", True, (220, 226, 232)), (px, y))
            y += 15
            abs_vals = [a1, a2, a3, a4]
            bw = (pw - 18) // 4
            for i, aval in enumerate(abs_vals):
                bx = px + i * (bw + 6)
                pygame.draw.rect(panel, (28, 33, 40), (bx, y, bw, 32))
                pygame.draw.rect(panel, (110, 120, 132), (bx, y, bw, 32), 1)
                frac = float(np.clip(abs(aval) / 180.0, 0.0, 1.0))
                fh = int(frac * 26)
                col = (96, 165, 250) if i < 2 else (192, 132, 252)
                if fh > 0:
                    pygame.draw.rect(panel, col, (bx + 2, y + 30 - fh, bw - 4, fh))
                t = f_lbl.render(f"W{i + 1}", True, (200, 210, 220))
                panel.blit(t, (bx + (bw - t.get_width()) // 2, y + 34))
            y += 56

            # Actions
            panel.blit(f_sec.render("POLICY ACTION", True, (251, 191, 36)), (px, y))
            y += 19
            steer_act, gas_act, brake_act = [float(v) for v in action]
            _draw_centered_bar(
                panel,
                px,
                y,
                pw,
                12,
                steer_act,
                1.0,
                (251, 191, 36),
                "STEER",
                f_lbl,
                f"{steer_act:+.2f}",
            )
            y += 30
            _draw_positive_bar(
                panel, px, y, pw, 12, gas_act, 1.0, (74, 222, 128), "GAS", f_lbl, f"{gas_act:.2f}"
            )
            y += 30
            _draw_positive_bar(
                panel,
                px,
                y,
                pw,
                12,
                brake_act,
                1.0,
                (248, 113, 113),
                "BRAKE",
                f_lbl,
                f"{brake_act:.2f}",
            )
            y += 34

            # Track progress box (highlighted like Yosh's blue Track frame)
            comp_pct = 100.0 * float(unwrapped.tile_visited_count) / total_tiles
            pygame.draw.rect(panel, (18, 28, 42, 220), (px - 6, y - 4, pw + 12, 66))
            pygame.draw.rect(panel, (59, 130, 246), (px - 6, y - 4, pw + 12, 66), 2)
            panel.blit(f_sec.render("TRACK PROGRESS", True, (96, 165, 250)), (px, y))
            y += 18
            _draw_positive_bar(
                panel,
                px,
                y,
                pw,
                14,
                comp_pct,
                100.0,
                (34, 197, 94),
                "COMPLETION",
                f_lbl,
                f"{comp_pct:5.1f}%",
            )
            y += 48

            # Agent visual input preview: 64x64 RGB crop + Color-Sobel edge channel
            panel.blit(f_sec.render("MODEL INPUT (64x64)", True, (192, 132, 252)), (px, y))
            y += 20
            thumb = 122
            rgb_img = np.clip(np.transpose(spatial[:3], (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
            edge_u8 = np.clip(spatial[3] * 255.0 * 1.8, 0, 255).astype(np.uint8)
            edge_rgb = np.stack([edge_u8, edge_u8, edge_u8], axis=-1)
            panel.blit(_spatial_to_surface(rgb_img, thumb), (px, y))
            panel.blit(_spatial_to_surface(edge_rgb, thumb), (px + thumb + 14, y))
            pygame.draw.rect(panel, (148, 163, 184), (px, y, thumb, thumb), 1)
            pygame.draw.rect(panel, (148, 163, 184), (px + thumb + 14, y, thumb, thumb), 1)
            y += thumb + 4
            panel.blit(f_lbl.render("RGB CROP", True, (180, 190, 200)), (px, y))
            panel.blit(
                f_lbl.render("COLOR-SOBEL EDGE", True, (180, 190, 200)),
                (px + thumb + 14, y),
            )

            canvas.blit(panel, (0, 0))

            # Top-right clean reward & timer badge
            badge = pygame.Surface((220, 74), pygame.SRCALPHA)
            badge.fill((12, 16, 22, 190))
            badge.blit(f_big.render(f"{total_reward:6.1f}", True, (248, 250, 252)), (14, 8))
            badge.blit(f_lbl.render("REWARD", True, (148, 163, 184)), (16, 44))
            badge.blit(f_lbl.render(f"STEP {steps:04d}", True, (56, 189, 248)), (120, 44))
            canvas.blit(badge, (VIDEO_W - 236, 16))

            writer.write(canvas)
            if terminated or truncated:
                break

    env.close()
    pygame.quit()
    print(f"Saved singular MP4: {args.out} ({steps} steps, reward={total_reward:.2f})")


@dataclass
class RunTrace:
    label: str
    algo: str
    positions: np.ndarray  # (T, 2)
    angles: np.ndarray  # (T,)
    rewards: np.ndarray  # (T,)
    completions: np.ndarray  # (T,) in [0, 100]
    color: tuple[int, int, int]


def _parse_run_spec(spec: str) -> tuple[str, str, Path]:
    """Parse ``label=algo:weights_path``."""
    if "=" not in spec or ":" not in spec.split("=", 1)[1]:
        raise ValueError(f"Invalid --run spec {spec!r}; expected label=algo:path/to/model.pt")
    label, rest = spec.split("=", 1)
    algo, weights_str = rest.split(":", 1)
    return label.strip(), algo.strip(), Path(weights_str.strip())


def _color_for_index(idx: int, total: int) -> tuple[int, int, int]:
    """Pick clean distinct colors, brighter for later generations."""
    palette = [
        (96, 165, 250),   # blue
        (251, 191, 36),   # amber
        (192, 132, 252),  # purple
        (244, 114, 182),  # pink
        (45, 212, 191),   # teal
        (248, 113, 113),  # red
    ]
    if total == 1:
        return (34, 197, 94)
    return palette[idx % len(palette)]


def _collect_trace(
    label: str,
    algo: str,
    weights: Path,
    seed: int,
    max_steps: int,
    domain_randomize: bool,
    device: str,
    color: tuple[int, int, int],
) -> tuple[RunTrace, list[tuple[list[tuple[float, float]], tuple[int, int, int]]], np.ndarray]:
    agent = _build_agent(algo, weights, device=device)
    agent.reset(seed)

    env = gym.make(
        "CarRacing-v3",
        render_mode="rgb_array",
        continuous=True,
        domain_randomize=domain_randomize,
    )
    obs, _ = env.reset(seed=seed)
    u = env.unwrapped
    total_tiles = max(len(u.track), 1)
    road_polys = [
        ([(float(x), float(y)) for x, y in poly], tuple(int(c) for c in col[:3]))
        for poly, col in u.road_poly
    ]
    bg_color = np.array(getattr(u, "bg_color", [102, 204, 102]), dtype=np.uint8)

    positions: list[tuple[float, float]] = []
    angles: list[float] = []
    rewards: list[float] = []
    completions: list[float] = []
    total_reward = 0.0

    for _ in range(max_steps):
        pos = u.car.hull.position
        positions.append((float(pos[0]), float(pos[1])))
        angles.append(float(u.car.hull.angle))
        rewards.append(total_reward)
        completions.append(100.0 * float(u.tile_visited_count) / total_tiles)

        action = agent.predict(obs)
        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += float(reward)
        if terminated or truncated:
            break

    env.close()
    trace = RunTrace(
        label=label,
        algo=algo,
        positions=np.array(positions, dtype=np.float32),
        angles=np.array(angles, dtype=np.float32),
        rewards=np.array(rewards, dtype=np.float32),
        completions=np.array(completions, dtype=np.float32),
        color=color,
    )
    return trace, road_polys, bg_color


def _world_to_screen(
    wx: float, wy: float, cx: float, cy: float, scale: float
) -> tuple[float, float]:
    return (
        VIDEO_W * 0.5 + (wx - cx) * scale,
        VIDEO_H * 0.5 - (wy - cy) * scale,
    )


def _draw_car(
    surf: pygame.Surface,
    wx: float,
    wy: float,
    angle: float,
    cx: float,
    cy: float,
    scale: float,
    body_color: tuple[int, int, int, int],
    outline_color: tuple[int, int, int, int],
) -> None:
    ca, sa = float(np.cos(angle)), float(np.sin(angle))

    def xform(lx: float, ly: float) -> tuple[float, float]:
        rx = lx * ca - ly * sa
        ry = lx * sa + ly * ca
        return _world_to_screen(wx + rx, wy + ry, cx, cy, scale)

    # Wheels
    wheel_r = max(1.5, 0.55 * scale)
    w_col = (20, 20, 24, min(255, body_color[3]))
    for ox, oy in _WHEEL_OFFSETS:
        sx, sy = xform(ox, oy)
        pygame.draw.circle(surf, w_col, (int(sx), int(sy)), int(wheel_r))

    # Hull polygon
    pts = [xform(lx, ly) for lx, ly in _CAR_BODY_PTS]
    pygame.draw.polygon(surf, body_color, pts)
    if outline_color[3] > 0:
        pygame.draw.polygon(surf, outline_color, pts, max(1, int(0.18 * scale)))


def render_aggregate(args: argparse.Namespace) -> None:
    pygame.init()
    f_big = _font(44, bold=True)
    f_med = _font(18, bold=True)
    f_lbl = _font(13)

    run_specs = [_parse_run_spec(s) for s in args.run]
    traces: list[RunTrace] = []
    road_polys: list[tuple[list[tuple[float, float]], tuple[int, int, int]]] = []
    bg_color = np.array([102, 204, 102], dtype=np.uint8)

    for i, (label, algo, weights) in enumerate(run_specs):
        color = _color_for_index(i, len(run_specs))
        trace, rpolys, bg = _collect_trace(
            label=label,
            algo=algo,
            weights=weights,
            seed=args.seed,
            max_steps=args.max_steps,
            domain_randomize=args.domain_randomize,
            device=args.device,
            color=color,
        )
        traces.append(trace)
        if not road_polys:
            road_polys = rpolys
            bg_color = bg
        print(
            f"  collected {label} ({algo}): steps={len(trace.positions)} "
            f"best_reward={float(trace.rewards.max()):.2f} "
            f"completion={float(trace.completions.max()):.1f}%"
        )

    # Track bounding box for static map camera
    all_pts = np.array([pt for poly, _ in road_polys for pt in poly], dtype=np.float32)
    xmin, ymin = all_pts.min(axis=0)
    xmax, ymax = all_pts.max(axis=0)
    map_cx = float((xmin + xmax) * 0.5)
    map_cy = float((ymin + ymax) * 0.5)
    span_x = max(float(xmax - xmin), 1.0)
    span_y = max(float(ymax - ymin), 1.0)
    map_scale = 0.88 * min(VIDEO_W / span_x, VIDEO_H / span_y)

    max_len = max(len(t.positions) for t in traces)
    cam_cx, cam_cy = map_cx, map_cy
    cam_scale = map_scale
    if args.camera == "best":
        cam_cx, cam_cy = float(traces[0].positions[0, 0]), float(traces[0].positions[0, 1])
        cam_scale = 5.5
    elif args.camera == "top3":
        cam_cx, cam_cy = float(traces[0].positions[0, 0]), float(traces[0].positions[0, 1])
        cam_scale = 4.5

    canvas = pygame.Surface((VIDEO_W, VIDEO_H))
    ghost_layer = pygame.Surface((VIDEO_W, VIDEO_H), pygame.SRCALPHA)

    bg_rgb = (int(bg_color[0]), int(bg_color[1]), int(bg_color[2]))

    with _FFmpegWriter(args.out, VIDEO_W, VIDEO_H, fps=args.fps) as writer:
        for t in range(max_len):
            # Rank runs by completion %, then reward
            scores = []
            for idx, tr in enumerate(traces):
                ti = min(t, len(tr.positions) - 1)
                scores.append((float(tr.completions[ti]), float(tr.rewards[ti]), idx, ti))
            scores.sort(reverse=True)
            best_comp, best_rew, best_idx, best_ti = scores[0]
            top_k = min(3, len(scores))

            # Update camera
            if args.camera == "map":
                cam_cx, cam_cy, cam_scale = map_cx, map_cy, map_scale
            elif args.camera == "best":
                tx, ty = traces[best_idx].positions[best_ti]
                cam_cx += 0.12 * (float(tx) - cam_cx)
                cam_cy += 0.12 * (float(ty) - cam_cy)
                cam_scale += 0.08 * (5.5 - cam_scale)
            elif args.camera == "top3":
                top_pts = np.array(
                    [traces[idx].positions[ti] for _, _, idx, ti in scores[:top_k]],
                    dtype=np.float32,
                )
                lo = top_pts.min(axis=0)
                hi = top_pts.max(axis=0)
                tcx = float((lo[0] + hi[0]) * 0.5)
                tcy = float((lo[1] + hi[1]) * 0.5)
                dx = max(float(hi[0] - lo[0]) + 45.0, 75.0)
                dy = max(float(hi[1] - lo[1]) + 45.0, 50.0)
                tscale = float(np.clip(0.80 * min(VIDEO_W / dx, VIDEO_H / dy), map_scale, 5.5))
                cam_cx += 0.10 * (tcx - cam_cx)
                cam_cy += 0.10 * (tcy - cam_cy)
                cam_scale += 0.08 * (tscale - cam_scale)

            # Background & exact road polygons
            canvas.fill(bg_rgb)
            for poly, col in road_polys:
                spts = [_world_to_screen(x, y, cam_cx, cam_cy, cam_scale) for x, y in poly]
                pygame.draw.polygon(canvas, col, spts)

            # Draw trails & translucent ghost cars (worst -> best so leader draws on top)
            ghost_layer.fill((0, 0, 0, 0))
            for rank in range(len(scores) - 1, -1, -1):
                _, _, idx, ti = scores[rank]
                tr = traces[idx]
                is_leader = rank == 0
                is_top3 = rank < 3

                # Subtle trail
                start = max(0, ti - 80)
                if ti - start >= 2:
                    tpts = [
                        _world_to_screen(float(x), float(y), cam_cx, cam_cy, cam_scale)
                        for x, y in tr.positions[start : ti + 1 : 2]
                    ]
                    trail_alpha = 220 if is_leader else (95 if is_top3 else 45)
                    tcol = (*tr.color, trail_alpha)
                    pygame.draw.lines(
                        ghost_layer, tcol, False, tpts, 3 if is_leader else 1
                    )

                # Car body: keep static per-run color; highlight leader with full opacity + outline
                wx, wy = float(tr.positions[ti, 0]), float(tr.positions[ti, 1])
                ang = float(tr.angles[ti])
                if is_leader:
                    body = (*tr.color, 255)
                    outline = (248, 250, 252, 255)
                elif is_top3:
                    body = (*tr.color, 185)
                    outline = (20, 24, 30, 180)
                else:
                    body = (*tr.color, 72)
                    outline = (0, 0, 0, 0)
                _draw_car(ghost_layer, wx, wy, ang, cam_cx, cam_cy, cam_scale, body, outline)

            canvas.blit(ghost_layer, (0, 0))

            # Clean Yosh-style overlays: timer/step, huge completion %, legend
            sec = t / float(args.fps)
            hud_bg = pygame.Surface((260, 128), pygame.SRCALPHA)
            hud_bg.fill((12, 16, 22, 185))
            hud_bg.blit(
                f_big.render(f"{best_comp:4.1f}%", True, traces[best_idx].color),
                (16, 8),
            )
            hud_bg.blit(
                f_med.render(f"t={sec:5.2f}s  step {t:04d}", True, (248, 250, 252)), (18, 64)
            )
            hud_bg.blit(
                f_lbl.render(
                    f"leader R={best_rew:6.1f}  cam={args.camera}  n={len(traces)}",
                    True,
                    (190, 200, 210),
                ),
                (18, 92),
            )
            canvas.blit(hud_bg, (VIDEO_W - 280, 18))

            # Compact leaderboard (top 5)
            board_rows = min(5, len(scores))
            board_h = 30 + board_rows * 22
            board = pygame.Surface((290, board_h), pygame.SRCALPHA)
            board.fill((12, 16, 22, 185))
            board_title = f"TOP RUNS (SEED {args.seed})"
            board.blit(f_lbl.render(board_title, True, (148, 163, 184)), (12, 8))
            for r in range(board_rows):
                comp, rew, idx, _ = scores[r]
                tr = traces[idx]
                swatch = tr.color
                ry = 30 + r * 22
                pygame.draw.rect(board, swatch, (12, ry + 3, 10, 10))
                if r == 0:
                    pygame.draw.rect(board, (248, 250, 252), (11, ry + 2, 12, 12), 1)
                line = f"#{r + 1} {tr.label[:14]:14s} {comp:4.1f}%  {rew:5.1f}"
                board.blit(f_lbl.render(line, True, (240, 244, 248)), (28, ry))
            canvas.blit(board, (18, 18))

            writer.write(canvas)

    pygame.quit()
    print(f"Saved aggregate MP4: {args.out} ({max_len} frames, {len(traces)} runs)")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)

    p_sin = sub.add_parser("singular", help="Render single run with telemetry overlay.")
    p_sin.add_argument(
        "--algo", required=True, choices=["impala_gru_rppo", "compact_r2dreamer"]
    )
    p_sin.add_argument("--weights", required=True, type=Path)
    p_sin.add_argument("--algo-config", type=Path, default=None)
    p_sin.add_argument("--seed", type=int, default=1000)
    p_sin.add_argument("--max-steps", type=int, default=400)
    p_sin.add_argument("--domain-randomize", action="store_true")
    p_sin.add_argument("--fps", type=int, default=FPS)
    p_sin.add_argument("--device", default="cpu")
    p_sin.add_argument("--out", required=True, type=Path)

    p_agg = sub.add_parser("aggregate", help="Render ghost-pack overlay of multiple runs.")
    p_agg.add_argument(
        "--run",
        action="append",
        required=True,
        help="Run spec label=algo:weights_path (repeat for each generation/checkpoint).",
    )
    p_agg.add_argument("--seed", type=int, default=1000)
    p_agg.add_argument("--camera", choices=["best", "map", "top3"], default="top3")
    p_agg.add_argument("--max-steps", type=int, default=400)
    p_agg.add_argument("--domain-randomize", action="store_true")
    p_agg.add_argument("--fps", type=int, default=FPS)
    p_agg.add_argument("--device", default="cpu")
    p_agg.add_argument("--out", required=True, type=Path)

    args = parser.parse_args(argv)
    if args.mode == "singular":
        render_singular(args)
    else:
        render_aggregate(args)


if __name__ == "__main__":
    main()
