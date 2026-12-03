"""Generate specialist HNN ablation and data-scaling figures and summary JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_summary(path: Path) -> dict:
    return json.loads(path.read_text())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--d4-only", type=Path, required=True)
    parser.add_argument("--full", type=Path, required=True)
    parser.add_argument("--fracs", nargs="+", type=Path, required=True)
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument("--plot-out", type=Path, required=True)
    args = parser.parse_args()

    ablations = {
        "baseline": load_summary(args.baseline),
        "d4_only": load_summary(args.d4_only),
        "full_upgraded": load_summary(args.full),
    }
    scaling = [load_summary(p) for p in args.fracs]
    scaling.sort(key=lambda item: item["config"]["data_frac"])

    summary = {
        "ablations": {
            name: {
                "config": item["config"],
                "trainable_params": item["trainable_params"],
                "elapsed_sec": item["elapsed_sec"],
                "epochs_ran": item["epochs_ran"],
                "best_epoch": item["best_epoch"],
                "best_val_p_rmse": item["best_val_p_rmse"],
                "best_val_loss": item["best_val_metrics"]["loss"],
                "learned_gamma": item["learned_gamma"],
                "rollout_30": item.get("rollout_30", {}),
            }
            for name, item in ablations.items()
        },
        "data_scaling": [
            {
                "data_frac": item["config"]["data_frac"],
                "train_clean_transitions": item["train_clean_transitions"],
                "best_epoch": item["best_epoch"],
                "best_val_p_rmse": item["best_val_p_rmse"],
                "rollout_30": item.get("rollout_30", {}),
                "elapsed_sec": item["elapsed_sec"],
            }
            for item in scaling
        ],
    }

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(summary, indent=2) + "\n")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    styles = [
        ("baseline", "Baseline (no aug, no WD, no warmup)", "tab:gray", "--"),
        ("d4_only", "+ D4 Symmetry Augmentation", "tab:blue", "-."),
        ("full_upgraded", "+ D4 + AdamW WD + Warmup/EarlyStop", "tab:orange", "-"),
    ]
    for key, label, color, ls in styles:
        hist = ablations[key]["history"]
        ax1.plot(
            [row["epoch"] for row in hist],
            [row["val_p_rmse"] for row in hist],
            label=label,
            color=color,
            linestyle=ls,
            linewidth=1.8,
        )
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Val Velocity RMSE (px/frame)")
    ax1.set_title("Specialist Intentional-Training Ablation")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)

    fracs_pct = [item["data_frac"] * 100.0 for item in summary["data_scaling"]]
    rollout_errs = [item["rollout_30"].get("mean_px_error_model", 0.0) for item in summary["data_scaling"]]
    val_rmses = [item["best_val_p_rmse"] for item in summary["data_scaling"]]

    ax2.plot(fracs_pct, val_rmses, marker="o", color="tab:orange", linewidth=1.8, label="Val p-RMSE (left)")
    ax2.set_xlabel("Training Data Used (%)")
    ax2.set_ylabel("Val Velocity RMSE (px/frame)", color="tab:orange")
    ax2.tick_params(axis="y", labelcolor="tab:orange")
    ax2.set_xticks(fracs_pct)
    ax2.grid(alpha=0.3)

    ax2_r = ax2.twinx()
    ax2_r.plot(fracs_pct, rollout_errs, marker="s", color="tab:blue", linestyle="--", linewidth=1.8, label="30-frame Rollout px Err (right)")
    ax2_r.set_ylabel("30-Frame Rollout Mean Error (px)", color="tab:blue")
    ax2_r.tick_params(axis="y", labelcolor="tab:blue")
    ax2.set_title("Specialist Scaling vs. Training Size")

    fig.tight_layout()
    args.plot_out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.plot_out, dpi=150)
    plt.close(fig)
    print(f"wrote {args.json_out} and {args.plot_out}")


if __name__ == "__main__":
    main()
