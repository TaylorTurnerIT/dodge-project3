"""Plot side-by-side Specialist vs. Generalist comparison figures from saved JSON evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load_optional(path: Path | None) -> dict | None:
    if path is None or not path.exists():
        return None
    return json.loads(path.read_text())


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
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if args.exact_gameplay is None and args.lookahead_gameplay is None:
        parser.error("provide at least one of --exact-gameplay or --lookahead-gameplay")

    entries = [
        ("Random", _load_optional(args.random_gameplay), "#7f8c8d"),
        ("Qwen3.5\nZero-shot", _load_optional(args.qwen_zs_gameplay), "#8e44ad"),
        ("Qwen3.5\nLoRA", _load_optional(args.qwen_lora_gameplay), "#27ae60"),
        ("Specialist\nArm B v2", _load_optional(args.arm_b_gameplay), "#d35400"),
        ("Specialist\nTier 1.1", _load_optional(args.hnn_gameplay), "#e67e22"),
        ("Specialist\nArm A v2", _load_optional(args.arm_a_gameplay), "#f39c12"),
        ("Exact\nLookahead", _load_optional(args.exact_gameplay), "#2980b9"),
        ("Lookahead\nHeat-Goal", _load_optional(args.lookahead_gameplay), "#16a085"),
    ]
    present = [(label, data, color) for label, data, color in entries if data is not None]
    cap = int(present[0][1].get("max_frames", 6000))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.9))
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
            linewidth=0.4,
        )
        for bar, val in zip(bars, means):
            if val < cap * 0.2:
                ax1.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val + cap * 0.015,
                    f"{val:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.0,
                    rotation=90,
                    color="#222222",
                )
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Difficulty {d}" for d in diffs])
    ax1.set_ylim(0, cap * 1.32)
    ax1.set_yticks(np.arange(0, cap + 1, 1000))
    ax1.set_ylabel(f"Mean survival frames (cap {cap:,})")
    ax1.set_title("Per-Difficulty Survival on Held-Out Test Seeds")
    ax1.legend(fontsize=7.8, ncol=3, loc="upper center", frameon=True, framealpha=0.95)
    ax1.grid(axis="y", alpha=0.3)

    labels = [label for label, _, _ in present]
    means_all = [data["overall"]["mean_frames"] for _, data, _ in present]
    colors = [color for _, _, color in present]
    bars2 = ax2.bar(
        np.arange(len(present)),
        means_all,
        color=colors,
        width=0.62,
        edgecolor="white",
        linewidth=0.5,
    )
    for bar, val in zip(bars2, means_all):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + cap * 0.016,
            f"{val:,.1f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#222222",
        )
    ax2.set_xticks(np.arange(len(present)))
    ax2.set_xticklabels(labels, fontsize=8.0)
    ax2.set_ylim(0, cap * 1.15)
    ax2.set_yticks(np.arange(0, cap + 1, 1000))
    ax2.set_ylabel(f"Pooled mean survival frames (48 games, cap {cap:,})")
    ax2.set_title("Pooled Mean Survival (48 Held-Out Games)")
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=220)
    plt.close(fig)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
