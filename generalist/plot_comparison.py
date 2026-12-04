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
        ("Random", _load_optional(args.random_gameplay), "tab:gray"),
        ("Qwen3.5-0.8B\n(Zero-shot)", _load_optional(args.qwen_zs_gameplay), "tab:purple"),
        ("Qwen3.5-0.8B\n(LoRA)", _load_optional(args.qwen_lora_gameplay), "tab:green"),
        ("HNN Specialist\n(Ours)", _load_optional(args.hnn_gameplay), "tab:orange"),
        ("Exact Lookahead\n(HNN Cost)", _load_optional(args.exact_gameplay), "tab:blue"),
        ("Lookahead\n(Heat-Goal)", _load_optional(args.lookahead_gameplay), "tab:cyan"),
    ]
    present = [(label, data, color) for label, data, color in entries if data is not None]
    cap = int(present[0][1].get("max_frames", 6000))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    diffs = ["1", "2", "3"]
    x = np.arange(len(diffs))
    width = 0.8 / max(1, len(present))

    for idx, (label, data, color) in enumerate(present):
        means = [data["per_difficulty"][d]["mean_frames"] for d in diffs]
        offset = (idx - (len(present) - 1) / 2.0) * width
        ax1.bar(x + offset, means, width=width * 0.9, label=label.replace("\n", " "), color=color)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Difficulty {d}" for d in diffs])
    ax1.set_ylabel(f"Mean survival frames (cap {cap:,})")
    ax1.set_title("Per-Difficulty Survival on Held-Out Seeds")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.3)

    labels = [label for label, _, _ in present]
    medians = [data["overall"]["median_frames"] for _, data, _ in present]
    colors = [color for _, _, color in present]
    ax2.bar(np.arange(len(present)), medians, color=colors)
    ax2.set_xticks(np.arange(len(present)))
    ax2.set_xticklabels(labels, fontsize=8)
    ax2.set_ylabel("Overall median survival frames")
    ax2.set_title("Pooled Median Survival")
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    plt.close(fig)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
