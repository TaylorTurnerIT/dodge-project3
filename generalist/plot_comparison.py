"""Plot side-by-side Specialist vs. Generalist comparison figures from saved JSON evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


from matplotlib.ticker import FuncFormatter


def _load_optional(path: Path | None) -> dict | None:
    if path is None or not path.exists():
        return None
    return json.loads(path.read_text())


def _fmt_frames(val: float) -> str:
    if val >= 100_000:
        return f"{val / 1000.0:.0f}k"
    if val >= 10_000:
        return f"{val / 1000.0:.1f}k"
    if val >= 1_000:
        return f"{val:,.0f}"
    return f"{val:.0f}"


def _fmt_tick(y: float, _pos: int) -> str:
    if y >= 1_000_000:
        return f"{y / 1_000_000:.0f}M"
    if y >= 1_000:
        return f"{y / 1_000:.0f}k"
    return f"{y:.0f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hnn-gameplay", type=Path, required=True)
    parser.add_argument("--arm-a-gameplay", type=Path, default=None)
    parser.add_argument("--arm-b-gameplay", type=Path, default=None)
    parser.add_argument("--exact-gameplay", type=Path, default=None)
    parser.add_argument("--lookahead-gameplay", type=Path, default=None)
    parser.add_argument("--random-gameplay", type=Path, default=None)
    parser.add_argument("--qwen-zs-gameplay", type=Path, default=None)
    parser.add_argument("--qwen-lora-gameplay", type=Path, default=None)
    parser.add_argument("--log-scale", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if args.exact_gameplay is None and args.lookahead_gameplay is None:
        parser.error("provide at least one of --exact-gameplay or --lookahead-gameplay")

    entries = [
        ("Qwen3.5\nZero-shot", _load_optional(args.qwen_zs_gameplay), "#8e44ad"),
        ("Random", _load_optional(args.random_gameplay), "#7f8c8d"),
        ("Qwen3.5\nLoRA", _load_optional(args.qwen_lora_gameplay), "#27ae60"),
        ("Specialist\nArm B v2", _load_optional(args.arm_b_gameplay), "#d35400"),
        ("Specialist\nArm A v2", _load_optional(args.arm_a_gameplay), "#f39c12"),
        ("Specialist\nTier 1.1", _load_optional(args.hnn_gameplay), "#e67e22"),
        ("Exact\nLookahead", _load_optional(args.exact_gameplay), "#2980b9"),
        ("Heat-Goal\nLookahead", _load_optional(args.lookahead_gameplay), "#16a085"),
    ]
    present = [(label, data, color) for label, data, color in entries if data is not None]
    caps = [data.get("max_frames") for _, data, _ in present]
    is_uncapped = any(c is None for c in caps)
    all_means = [
        data["per_difficulty"][d]["mean_frames"]
        for _, data, _ in present
        for d in ("1", "2", "3")
    ]
    max_val = max(all_means)
    min_val = max(1.0, min(all_means))
    use_log = args.log_scale or is_uncapped or (max_val / min_val > 25.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))
    diffs = ["1", "2", "3"]
    x = np.arange(len(diffs))
    width = 0.84 / max(1, len(present))

    for idx, (label, data, color) in enumerate(present):
        means = [data["per_difficulty"][d]["mean_frames"] for d in diffs]
        offset = (idx - (len(present) - 1) / 2.0) * width
        bars = ax1.bar(
            x + offset,
            means,
            width=width * 0.88,
            label=label.replace("\n", " "),
            color=color,
            edgecolor="white",
            linewidth=0.45,
        )
        for bar, val in zip(bars, means):
            y_pos = val * 1.15 if use_log else val + max_val * 0.015
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_pos,
                _fmt_frames(val),
                ha="center",
                va="bottom",
                fontsize=6.9,
                rotation=90,
                color="#222222",
                zorder=6,
                bbox=dict(facecolor="white", alpha=0.78, edgecolor="none", pad=0.4),
            )
    if is_uncapped:
        # Median empirical fixed-point difficulty saturation frame per difficulty (powerups=false).
        sat_by_diff: dict[str, list[float]] = {d: [] for d in diffs}
        for _, data, _ in present:
            for d in diffs:
                m = data.get("per_difficulty", {}).get(d, {}).get("median_max_difficulty_frame")
                if m is not None:
                    sat_by_diff[d].append(float(m))
        for i, d in enumerate(diffs):
            if sat_by_diff[d]:
                sat_y = float(np.median(sat_by_diff[d]))
                ax1.hlines(
                    sat_y,
                    i - 0.44,
                    i + 0.44,
                    colors="#333333",
                    linestyles="--",
                    linewidth=1.15,
                    alpha=0.85,
                    zorder=4,
                    label="Max difficulty saturation" if i == 0 else None,
                )
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Difficulty {d}" for d in diffs])
    if use_log:
        ax1.set_yscale("log")
        ax1.set_ylim(80, max_val * 24.0)
        ax1.yaxis.set_major_formatter(FuncFormatter(_fmt_tick))
        ax1.grid(axis="y", which="major", alpha=0.35)
        ax1.grid(axis="y", which="minor", alpha=0.14)
    else:
        cap = int(caps[0] or max_val)
        ax1.set_ylim(0, cap * 1.32)
        ax1.grid(axis="y", alpha=0.3)
    cap_tag = "uncapped, play until death" if is_uncapped else f"cap {int(caps[0]):,}"
    ax1.set_ylabel(f"Mean survival frames ({cap_tag})")
    ax1.set_title("Per-Difficulty Survival on Held-Out Test Seeds")
    ax1.legend(fontsize=7.1, ncol=3, loc="upper center", frameon=True, framealpha=0.95)

    labels = [label for label, _, _ in present]
    means_all = [data["overall"]["mean_frames"] for _, data, _ in present]
    medians_all = [data["overall"]["median_frames"] for _, data, _ in present]
    colors = [color for _, _, color in present]
    xs = np.arange(len(present))
    bars2 = ax2.bar(
        xs,
        means_all,
        color=colors,
        width=0.62,
        edgecolor="white",
        linewidth=0.5,
        zorder=2,
    )
    ax2.scatter(
        xs,
        medians_all,
        marker="D",
        s=30,
        facecolor="white",
        edgecolor="#111111",
        linewidth=1.1,
        zorder=4,
        label="Median (48 games)",
    )
    for bar, val, med in zip(bars2, means_all, medians_all):
        top = max(val, med)
        y_pos = top * 1.15 if use_log else top + max_val * 0.02
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            y_pos,
            _fmt_frames(val),
            ha="center",
            va="bottom",
            fontsize=8.1,
            fontweight="bold",
            color="#222222",
        )
    ax2.set_xticks(xs)
    ax2.set_xticklabels(labels, fontsize=7.8)
    if use_log:
        ax2.set_yscale("log")
        ax2.set_ylim(80, max(means_all + medians_all) * 3.8)
        ax2.yaxis.set_major_formatter(FuncFormatter(_fmt_tick))
        ax2.grid(axis="y", which="major", alpha=0.35)
        ax2.grid(axis="y", which="minor", alpha=0.14)
    else:
        cap = int(caps[0] or max_val)
        ax2.set_ylim(0, cap * 1.15)
        ax2.grid(axis="y", alpha=0.3)
    ax2.set_ylabel(f"Survival frames (48 games, {cap_tag})")
    ax2.set_title("Pooled Survival on Held-Out Test Games (Mean Bars & Median)")
    ax2.legend(fontsize=7.8, loc="upper left", frameon=True, framealpha=0.95)

    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=220)
    plt.close(fig)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
