"""Generate clean publication-grade figures for the 2-page project report.

Reads real logs and evaluation JSON files directly from disk (no hardcoded series).
Outputs:
    report/figures/learning_curves.pdf
    report/figures/final_comparison.pdf
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = REPO_ROOT / "report" / "figures"

# Monochrome grayscale palette matching the report aesthetic
COLOR_RPPO = "#111111"  # near-black
COLOR_R2 = "#666666"  # medium gray
COLOR_INK = "#111111"
COLOR_MUTED = "#555555"
COLOR_GRID = "#DCDCDC"
COLOR_COLLECT = "#D4D4D4"
COLOR_UPDATE = "#262626"


def _smooth(values: np.ndarray, window: int) -> np.ndarray:
    if len(values) < window or window <= 1:
        return values
    kernel = np.ones(window, dtype=np.float64) / float(window)
    padded = np.pad(values, (window - 1, 0), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _load_rppo_curve() -> tuple[np.ndarray, np.ndarray]:
    csv_path = REPO_ROOT / "docs/exploration/2026_12_22_08_28/rppo_u0001_u3033_metrics.csv"
    frames: list[float] = []
    returns: list[float] = []
    with open(csv_path, encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            u = int(row["cum_update"])
            if u > 3000:
                break
            ret_s = row.get("episode_return_mean", "")
            if not ret_s:
                continue
            frames.append(float(row["cum_env_frames"]) / 1e6)
            returns.append(float(ret_s))
    base_frames = frames[-1] if frames else 8.64

    for run_name, max_u in [
        ("rppo_u3000_tight_polish", 50),
        ("rppo_u0050_detach_polish", 150),
    ]:
        path = REPO_ROOT / "runs" / run_name / "metrics.jsonl"
        if not path.exists():
            continue
        last_f = 0.0
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                if row["update"] > max_u:
                    break
                ret = row.get("episode_return_mean")
                if ret is not None:
                    frames.append(base_frames + float(row["env_frames"]) / 1e6)
                    returns.append(float(ret))
                last_f = float(row["env_frames"]) / 1e6
        base_frames += last_f

    return np.asarray(frames, dtype=np.float64), np.asarray(returns, dtype=np.float64)


def _load_r2_curve() -> tuple[np.ndarray, np.ndarray]:
    frames: list[float] = []
    returns: list[float] = []
    base_frames = 0.0
    for run_name, max_u in [
        ("r2_reinforce_v4_vec_800k", 6000),
        ("r2_v4_vec_cont_gas_580k", 14000),
    ]:
        path = REPO_ROOT / "runs" / run_name / "metrics.jsonl"
        last_f = 0.0
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                if row["updates"] > max_u:
                    break
                ret = row.get("episode_return_mean")
                if ret is not None:
                    frames.append(base_frames + float(row["env_frames"]) / 1e6)
                    returns.append(float(ret))
                last_f = float(row["env_frames"]) / 1e6
        base_frames += last_f
    return np.asarray(frames, dtype=np.float64), np.asarray(returns, dtype=np.float64)


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(COLOR_MUTED)
    ax.spines["bottom"].set_color(COLOR_MUTED)
    ax.tick_params(colors=COLOR_INK, labelsize=8)
    ax.grid(axis="y", color=COLOR_GRID, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)


def make_learning_curves() -> None:
    rppo_x, rppo_y = _load_rppo_curve()
    r2_x, r2_y = _load_r2_curve()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.35), sharey=True)
    fig.subplots_adjust(wspace=0.08, left=0.09, right=0.98, top=0.80, bottom=0.22)

    # Left: full linear scale (shows RPPO's 9.4M frame climb and R2's steep takeoff)
    ax1.plot(rppo_x, _smooth(rppo_y, 35), color=COLOR_RPPO, lw=1.6, ls="-", label="IMPALA-GRU-RPPO")
    ax1.plot(
        r2_x, _smooth(r2_y, 4), color=COLOR_R2, lw=1.6, ls="--", label="Compact R2-Dreamer"
    )
    ax1.set_title(
        "Full training budget (0–9.4M frames)",
        fontsize=9,
        fontweight="bold",
        color=COLOR_INK,
        pad=6,
    )
    ax1.set_xlabel("Cumulative environment frames (millions)", fontsize=8.5, color=COLOR_INK)
    ax1.set_ylabel("Training episode return", fontsize=8.5, color=COLOR_INK)
    ax1.set_xlim(0, 9.7)
    ax1.set_ylim(-40, 960)
    ax1.axhline(800, color=COLOR_MUTED, lw=0.7, ls=":", alpha=0.8)
    _style_ax(ax1)
    ax1.legend(
        loc="lower right", frameon=True, facecolor="white", edgecolor=COLOR_GRID, fontsize=7.5
    )

    # Right: zoomed early window (0–0.8M frames) highlighting 12.9x sample efficiency
    rppo_mask = rppo_x <= 0.85
    ax2.plot(
        rppo_x[rppo_mask],
        _smooth(rppo_y[rppo_mask], 12),
        color=COLOR_RPPO,
        lw=1.6,
        ls="-",
        label="RPPO",
    )
    ax2.plot(r2_x, _smooth(r2_y, 4), color=COLOR_R2, lw=1.6, ls="--", label="R2-Dreamer")
    ax2.set_title(
        "Zoomed sample efficiency (0–0.8M frames)",
        fontsize=9,
        fontweight="bold",
        color=COLOR_INK,
        pad=6,
    )
    ax2.set_xlabel("Cumulative environment frames (millions)", fontsize=8.5, color=COLOR_INK)
    ax2.set_xlim(0, 0.78)
    ax2.axhline(800, color=COLOR_MUTED, lw=0.7, ls=":", alpha=0.8)
    ax2.annotate(
        "12.9× fewer frames",
        xy=(0.72, 700),
        xytext=(0.24, 835),
        fontsize=7.3,
        color=COLOR_INK,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": COLOR_INK, "lw": 0.9},
    )
    _style_ax(ax2)

    out = FIG_DIR / "learning_curves.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def make_final_comparison() -> None:
    with open(REPO_ROOT / "runs/eval/rppo_final_test/results.json", encoding="utf-8") as f:
        rppo_res = json.load(f)
    with open(REPO_ROOT / "runs/eval/r2_final_test/results.json", encoding="utf-8") as f:
        r2_res = json.load(f)
    with open(REPO_ROOT / "runs/eval/final_timing_and_gpu_latency.json", encoding="utf-8") as f:
        timing = json.load(f)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.0, 2.45), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )
    fig.subplots_adjust(wspace=0.28, left=0.09, right=0.98, top=0.72, bottom=0.21)

    # Panel A: 20-seed test completion %
    regimes = ["standard", "randomized", "strict_full_lap"]
    labels = [
        "Standard\n(default colors)",
        "Randomized\n(unseen palettes)",
        "Strict full lap\n(100% req.)",
    ]
    rppo_means = [rppo_res["regimes"][r]["summary"]["completion_percent_mean"] for r in regimes]
    r2_means = [r2_res["regimes"][r]["summary"]["completion_percent_mean"] for r in regimes]
    rppo_stds = [rppo_res["regimes"][r]["summary"]["completion_percent_std"] for r in regimes]
    r2_stds = [r2_res["regimes"][r]["summary"]["completion_percent_std"] for r in regimes]

    x = np.arange(len(regimes))
    w = 0.34
    b1 = ax1.bar(
        x - w / 2,
        rppo_means,
        w,
        color="#262626",
        edgecolor="#111111",
        linewidth=0.6,
        label="IMPALA-GRU-RPPO",
        zorder=3,
    )
    b2 = ax1.bar(
        x + w / 2,
        r2_means,
        w,
        color="#CFCFCF",
        edgecolor="#111111",
        linewidth=0.6,
        hatch="///",
        label="Compact R2-Dreamer",
        zorder=3,
    )
    ax1.errorbar(
        x - w / 2,
        rppo_means,
        yerr=rppo_stds,
        fmt="none",
        ecolor=COLOR_INK,
        elinewidth=0.9,
        capsize=2.5,
        zorder=4,
    )
    ax1.errorbar(
        x + w / 2,
        r2_means,
        yerr=r2_stds,
        fmt="none",
        ecolor=COLOR_INK,
        elinewidth=0.9,
        capsize=2.5,
        zorder=4,
    )
    for bar, val, std in zip(b1, rppo_means, rppo_stds, strict=True):
        top = max(val + std, val) + 2.5
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            top,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=6.5,
            fontweight="bold",
            color=COLOR_INK,
        )
    for bar, val, std in zip(b2, r2_means, r2_stds, strict=True):
        top = max(val + std, val) + 2.5
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            top,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=6.5,
            fontweight="bold",
            color=COLOR_INK,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.6)
    ax1.set_ylim(0, 122)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.set_ylabel("Mean completion (%)", fontsize=8.5, color=COLOR_INK)
    ax1.set_title(
        "Unseen test tracks (20 seeds)", fontsize=9, fontweight="bold", color=COLOR_INK, pad=18
    )
    ax1.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        frameon=False,
        fontsize=7.0,
        handletextpad=0.4,
        columnspacing=1.0,
    )
    _style_ax(ax1)

    # Panel B: Training wall-clock split (collection vs gradient updates)
    rppo_c = sum(s["collect_s"] for s in timing["rppo_stages"]) / 3600.0
    rppo_u = sum(s["update_s"] for s in timing["rppo_stages"]) / 3600.0
    r2_c = sum(s["collect_s"] for s in timing["r2_stages"]) / 3600.0
    r2_u = sum(s["update_s"] for s in timing["r2_stages"]) / 3600.0

    y = np.arange(2)
    collect = [rppo_c, r2_c]
    update = [rppo_u, r2_u]
    ax2.barh(
        y,
        collect,
        height=0.48,
        color=COLOR_COLLECT,
        edgecolor="#111111",
        linewidth=0.6,
        label="Data collection",
        zorder=3,
    )
    ax2.barh(
        y,
        update,
        left=collect,
        height=0.48,
        color=COLOR_UPDATE,
        edgecolor="#111111",
        linewidth=0.6,
        label="Gradient updates",
        zorder=3,
    )
    ax2.text(
        rppo_c + rppo_u + 0.18,
        0,
        f"{rppo_c + rppo_u:.1f} h",
        va="center",
        fontsize=7.5,
        fontweight="bold",
        color=COLOR_INK,
    )
    ax2.text(
        r2_c + r2_u + 0.18,
        1,
        f"{r2_c + r2_u:.1f} h",
        va="center",
        fontsize=7.5,
        fontweight="bold",
        color=COLOR_INK,
    )
    ax2.set_yticks(y)
    ax2.set_yticklabels(["IMPALA-GRU\nRPPO", "Compact\nR2-Dreamer"], fontsize=7.8)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 11.4)
    ax2.set_ylim(1.55, -0.55)
    ax2.set_xlabel("Training time (hours)", fontsize=8.5, color=COLOR_INK)
    ax2.set_title("Compute budget split", fontsize=9, fontweight="bold", color=COLOR_INK, pad=18)
    ax2.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        frameon=False,
        fontsize=6.8,
        handletextpad=0.4,
        columnspacing=0.9,
    )
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color(COLOR_MUTED)
    ax2.spines["bottom"].set_color(COLOR_MUTED)
    ax2.tick_params(colors=COLOR_INK, labelsize=8)
    ax2.grid(axis="x", color=COLOR_GRID, linewidth=0.7, zorder=0)
    ax2.set_axisbelow(True)

    out = FIG_DIR / "final_comparison.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    make_learning_curves()
    make_final_comparison()


if __name__ == "__main__":
    main()
