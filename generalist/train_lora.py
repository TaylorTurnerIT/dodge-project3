"""Train Qwen3.5 single-pass LoRA generalist on 3-frame Dodge stacks."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from generalist.common import (
    INPUT_MODES,
    FrameStackDataset,
    compute_classification_metrics,
)
from generalist.model import (
    LORA_TARGET_PRESETS,
    SinglePassQwenDecisionModel,
    collate_decision_batch,
    compute_decision_loss,
)


def _check_not_test_leakage(data_dir: Path, splits_path: Path | None) -> None:
    if splits_path is None or not splits_path.exists():
        return
    manifest = data_dir / "manifest.json"
    if not manifest.exists():
        return
    splits = json.loads(splits_path.read_text())
    test_seeds = set(splits.get("shared_test_seeds", []))
    used_seeds = set(json.loads(manifest.read_text()).get("seeds", []))
    overlap = sorted(test_seeds & used_seeds)
    if overlap:
        raise ValueError(
            f"Refusing to train/validate on held-out test seeds in {data_dir}: {overlap}"
        )


def _compute_class_weights(labels: np.ndarray, mode: str, num_classes: int = 9) -> torch.Tensor | None:
    if mode == "none":
        return None
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    weights = np.zeros(num_classes, dtype=np.float64)
    present = counts > 0
    weights[present] = 1.0 / np.sqrt(counts[present])
    if present.any():
        weights[present] /= weights[present].mean()
    return torch.tensor(weights, dtype=torch.float32)


def _plot_training_curves(history: list[dict], best_epoch: int, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    ax1.plot(epochs, [r["train_loss"] for r in history], label="Train CE loss", linewidth=1.8)
    ax1.plot(epochs, [r["val_loss"] for r in history], label="Val CE loss", linewidth=1.8)
    if best_epoch > 0:
        ax1.axvline(best_epoch, color="tab:green", linestyle="--", label=f"Best epoch ({best_epoch})")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-entropy loss")
    ax1.set_title("Generalist LoRA Loss")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(epochs, [r["val_top1_acc"] for r in history], marker="o", label="Val Top-1 Acc", linewidth=1.8)
    ax2.plot(epochs, [r["val_macro_f1"] for r in history], marker="s", label="Val Macro-F1", linewidth=1.8)
    if best_epoch > 0:
        ax2.axvline(best_epoch, color="tab:green", linestyle="--", label=f"Best epoch ({best_epoch})")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score")
    ax2.set_ylim(0.0, 1.0)
    ax2.set_title("Generalist Validation Metrics")
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _unpack_batch(batch: tuple):
    if len(batch) == 3:
        return batch[0], batch[1], batch[2]
    return batch[0], batch[1], None


def _run_live_val(
    model: SinglePassQwenDecisionModel,
    processor: Any,
    *,
    val_seeds: list[int],
    difficulties: list[int],
    max_frames: int,
    eval_batch_size: int,
    upscale: int,
    input_mode: str,
    frame_stack: int,
    seed: int,
    threads: int,
) -> dict:
    from generalist.eval_gameplay import (
        _ensure_rust_bins,
        _run_bridge_gameplay,
        summarize_group,
    )

    _, vlm_bridge = _ensure_rust_bins(threads)
    rows = _run_bridge_gameplay(
        vlm_bridge,
        policy="qwen_lora",
        seeds=val_seeds,
        difficulties=difficulties,
        max_frames=max_frames if max_frames > 0 else None,
        patterns=True,
        powerups=False,
        frame_stack=frame_stack,
        frame_gap=2,
        upscale=upscale,
        master_seed=seed,
        input_mode=input_mode,
        eval_batch_size=eval_batch_size,
        model=model,
        processor=processor,
    )
    summary = summarize_group(rows, max_frames if max_frames > 0 else None)
    by_diff: dict[str, dict] = {}
    for d in difficulties:
        d_rows = [r for r in rows if int(r["difficulty"]) == d]
        if d_rows:
            by_diff[f"D{d}"] = summarize_group(d_rows, max_frames if max_frames > 0 else None)
    summary["by_difficulty"] = by_diff
    return summary


@torch.no_grad()
def evaluate_decision_model(
    model: SinglePassQwenDecisionModel,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    *,
    vit_cache: list[tuple[dict[str, torch.Tensor], tuple[torch.Tensor, ...], torch.Tensor]] | None = None,
    cost_kl_weight: float = 0.0,
    cost_temp: float = 5.0,
) -> tuple[float, dict]:
    model.eval()
    total_loss = 0.0
    total_n = 0
    all_true: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []

    use_cache = vit_cache is not None and model.vision_is_frozen()
    mm_out_cls = None
    if use_cache:
        from transformers.modeling_outputs import BaseModelOutputWithPooling

        mm_out_cls = BaseModelOutputWithPooling

    if use_cache and vit_cache:
        assert mm_out_cls is not None
        for entry in vit_cache:
            text_cpu, embs_cpu, labels = entry[0], entry[1], entry[2]
            costs_cpu = entry[3] if len(entry) > 3 else None
            moved = {k: v.to(device) for k, v in text_cpu.items()}
            embs_dev = tuple(e.to(device) for e in embs_cpu)
            labels_dev = labels.to(device)
            logits = model(**moved, mm_encoder_outputs={"image": mm_out_cls(pooler_output=embs_dev)}).float()
            loss = compute_decision_loss(
                logits,
                labels_dev,
                criterion=criterion,
                teacher_costs=costs_cpu,
                cost_kl_weight=cost_kl_weight,
                cost_temp=cost_temp,
            )
            bs = int(labels.shape[0])
            total_loss += float(loss.item()) * bs
            total_n += bs
            all_true.append(labels.numpy())
            all_pred.append(logits.argmax(dim=-1).cpu().numpy())
    else:
        for batch in loader:
            inputs, labels, costs = _unpack_batch(batch)
            moved = {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}
            labels_dev = labels.to(device)
            if use_cache and vit_cache is not None and mm_out_cls is not None and "pixel_values" in moved:
                embs_dev = model.encode_image_features(moved["pixel_values"], moved["image_grid_thw"])
                text_only = {k: v for k, v in moved.items() if k != "pixel_values"}
                vit_cache.append(
                    (
                        {k: v.cpu() for k, v in text_only.items() if torch.is_tensor(v)},
                        tuple(e.cpu() for e in embs_dev),
                        labels.clone(),
                        costs.clone() if costs is not None else None,
                    )
                )
                logits = model(
                    **text_only, mm_encoder_outputs={"image": mm_out_cls(pooler_output=embs_dev)}
                ).float()
            else:
                logits = model(**moved).float()
            loss = compute_decision_loss(
                logits,
                labels_dev,
                criterion=criterion,
                teacher_costs=costs,
                cost_kl_weight=cost_kl_weight,
                cost_temp=cost_temp,
            )
            bs = int(labels.shape[0])
            total_loss += float(loss.item()) * bs
            total_n += bs
            all_true.append(labels.numpy())
            all_pred.append(logits.argmax(dim=-1).cpu().numpy())

    y_true = np.concatenate(all_true) if all_true else np.empty((0,), dtype=np.int64)
    y_pred = np.concatenate(all_pred) if all_pred else np.empty((0,), dtype=np.int64)
    metrics = compute_classification_metrics(y_true, y_pred)
    mean_loss = total_loss / max(total_n, 1)
    return float(mean_loss), metrics


def train_lora_loop(
    model: SinglePassQwenDecisionModel,
    processor: Any,
    train_ds: FrameStackDataset,
    val_ds: FrameStackDataset,
    *,
    out_dir: Path,
    epochs: int = 5,
    batch_size: int = 4,
    val_batch_size: int | None = None,
    grad_accum: int = 8,
    lr: float = 2e-4,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.05,
    label_smoothing: float = 0.0,
    class_weight: str = "none",
    patience: int = 2,
    upscale: int = 2,
    input_mode: str = "pixels",
    seed: int = 1907,
    zero_shot_eval: bool = False,
    device: torch.device | None = None,
    num_workers: int = 0,
    resume_checkpoint: Path | None = None,
    max_runtime_sec: float | None = None,
    cost_kl_weight: float = 0.0,
    cost_temp: float = 5.0,
    lora_preset: str = "legacy",
    val_live_seeds: list[int] | None = None,
    val_live_difficulties: list[int] | None = None,
    val_live_max_frames: int = 1500,
    val_live_batch_size: int = 16,
    threads: int = 2,
) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if device is None:
        try:
            device = next(model.backbone.parameters()).device
        except StopIteration:
            device = torch.device("cpu")

    use_costs = cost_kl_weight > 0.0
    use_live_val = bool(val_live_seeds and val_live_difficulties)

    def collate_fn(items: list[dict]):
        return collate_decision_batch(
            items,
            processor,
            upscale=upscale,
            input_mode=input_mode,
            return_costs=use_costs,
        )

    gen = torch.Generator().manual_seed(seed)
    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        generator=gen,
        collate_fn=collate_fn,
        num_workers=max(0, int(num_workers)),
        pin_memory=pin,
    )
    val_bs = val_batch_size or max(batch_size, 16)
    val_loader = DataLoader(
        val_ds,
        batch_size=val_bs,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=max(0, int(num_workers)),
        pin_memory=pin,
    )
    val_vit_cache: list = []

    train_labels = train_ds.actions[train_ds.indices]
    weights = _compute_class_weights(train_labels, class_weight)
    if weights is not None:
        weights = weights.to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=label_smoothing)

    trainable_params = [p for p in model.backbone.parameters() if p.requires_grad]
    if not trainable_params:
        raise RuntimeError("No trainable LoRA parameters found in backbone")

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    steps_per_epoch = max(1, math.ceil(len(train_loader) / max(1, grad_accum)))
    total_steps = max(1, steps_per_epoch * epochs)
    warmup_steps = int(round(total_steps * warmup_ratio))

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return max(0.1, float(step + 1) / float(warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    best_score = (-1.0, -1.0, -float("inf")) if use_live_val else (-1.0, -float("inf"))
    best_epoch = 0
    stale = 0
    history: list[dict] = []
    start_epoch = 0
    zero_shot_summary = None

    if resume_checkpoint is not None and Path(resume_checkpoint).exists():
        ckpt = torch.load(Path(resume_checkpoint), map_location="cpu", weights_only=False)
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt["next_epoch"])
        best_score = tuple(ckpt["best_score"])
        best_epoch = int(ckpt["best_epoch"])
        stale = int(ckpt["stale"])
        history = list(ckpt.get("history", []))
        zero_shot_summary = ckpt.get("zero_shot")
        print(
            f"resumed training state from {resume_checkpoint} at epoch {start_epoch + 1}/{epochs} "
            f"(best_epoch={best_epoch}, best_score={best_score})",
            flush=True,
        )

    if zero_shot_eval and start_epoch == 0:
        zs_loss, zs_metrics = evaluate_decision_model(
            model,
            val_loader,
            criterion,
            device,
            vit_cache=val_vit_cache,
            cost_kl_weight=cost_kl_weight,
            cost_temp=cost_temp,
        )
        zero_shot_summary = {
            "val_loss": zs_loss,
            "val_top1_acc": zs_metrics["top1_acc"],
            "val_macro_f1": zs_metrics["macro_f1"],
        }
        print(
            f"zero-shot val: loss={zs_loss:.4f} acc={zs_metrics['top1_acc']:.4f} "
            f"macro_f1={zs_metrics['macro_f1']:.4f}",
            flush=True,
        )

    for epoch in range(start_epoch, epochs):
        ep_start = time.time()
        model.train()
        optimizer.zero_grad()
        running_loss = 0.0
        seen = 0

        for step_idx, batch in enumerate(train_loader):
            inputs, labels, costs = _unpack_batch(batch)
            moved = {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}
            labels_dev = labels.to(device)
            logits = model(**moved).float()
            loss = compute_decision_loss(
                logits,
                labels_dev,
                criterion=criterion,
                teacher_costs=costs,
                cost_kl_weight=cost_kl_weight,
                cost_temp=cost_temp,
            )
            (loss / max(1, grad_accum)).backward()

            bs = int(labels.shape[0])
            running_loss += float(loss.item()) * bs
            seen += bs

            if (step_idx + 1) % grad_accum == 0 or (step_idx + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                opt_step = (step_idx + 1 + grad_accum - 1) // grad_accum
                if opt_step % 50 == 0 or (step_idx + 1) == len(train_loader):
                    print(
                        f"  ep {epoch + 1}/{epochs} step {opt_step}/{steps_per_epoch} "
                        f"seen={seen}/{len(train_ds)} loss={running_loss / max(seen, 1):.4f} "
                        f"({time.time() - started:.1f}s)",
                        flush=True,
                    )

        train_loss = running_loss / max(seen, 1)
        if device.type == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()
        val_loss, val_metrics = evaluate_decision_model(
            model,
            val_loader,
            criterion,
            device,
            vit_cache=val_vit_cache,
            cost_kl_weight=cost_kl_weight,
            cost_temp=cost_temp,
        )
        if device.type == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()

        live_summary = None
        if use_live_val:
            assert val_live_seeds is not None and val_live_difficulties is not None
            live_summary = _run_live_val(
                model,
                processor,
                val_seeds=val_live_seeds,
                difficulties=val_live_difficulties,
                max_frames=val_live_max_frames,
                eval_batch_size=val_live_batch_size,
                upscale=upscale,
                input_mode=input_mode,
                frame_stack=train_ds.frame_stack,
                seed=seed + epoch + 1,
                threads=threads,
            )

        current_lr = optimizer.param_groups[0]["lr"]
        row = {
            "epoch": epoch + 1,
            "lr": float(current_lr),
            "train_loss": float(train_loss),
            "val_loss": float(val_loss),
            "val_top1_acc": float(val_metrics["top1_acc"]),
            "val_macro_f1": float(val_metrics["macro_f1"]),
        }
        if live_summary is not None:
            row["val_live_mean_frames"] = float(live_summary["mean_frames"])
            row["val_live_median_frames"] = float(live_summary["median_frames"])
            row["val_live_min_frames"] = int(live_summary["min_frames"])
            row["val_live_max_frames"] = int(live_summary["max_frames"])
            row["val_live_capped"] = int(live_summary["capped"])
            row["val_live_by_difficulty"] = live_summary["by_difficulty"]
        history.append(row)
        live_msg = (
            f" live_mean={live_summary['mean_frames']:.1f} live_med={live_summary['median_frames']:.1f}"
            if live_summary is not None
            else ""
        )
        print(
            f"epoch {epoch + 1}/{epochs} lr={current_lr:.6f} train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} acc={val_metrics['top1_acc']:.4f} "
            f"macro_f1={val_metrics['macro_f1']:.4f}{live_msg} ({time.time() - started:.1f}s)",
            flush=True,
        )

        if live_summary is not None:
            score = (
                float(live_summary["mean_frames"]),
                float(live_summary["median_frames"]),
                -float(val_loss),
            )
        else:
            score = (float(val_metrics["macro_f1"]), -float(val_loss))

        if score > best_score:
            best_score = score
            best_epoch = epoch + 1
            stale = 0
            extra_meta = {
                "seed": seed,
                "best_epoch": best_epoch,
                "best_val_top1_acc": float(val_metrics["top1_acc"]),
                "best_val_macro_f1": float(val_metrics["macro_f1"]),
                "best_val_loss": float(val_loss),
                "upscale": upscale,
                "frame_stack": train_ds.frame_stack,
                "input_mode": input_mode,
                "lora_preset": lora_preset,
                "cost_kl_weight": float(cost_kl_weight),
                "cost_temp": float(cost_temp),
                "selection_metric": "val_live_mean_frames" if use_live_val else "val_macro_f1",
            }
            if live_summary is not None:
                extra_meta["best_val_live_mean_frames"] = float(live_summary["mean_frames"])
                extra_meta["best_val_live_median_frames"] = float(live_summary["median_frames"])
            model.save_adapter(out_dir, extra_meta=extra_meta)
        else:
            stale += 1
            if patience > 0 and stale >= patience:
                print(f"early stop at epoch {epoch + 1}; best epoch {best_epoch}", flush=True)
                break

        # Persist resumable latest checkpoint atomically after each completed epoch.
        last_dir = out_dir / "last_adapter"
        model.save_adapter(
            last_dir,
            extra_meta={
                "seed": seed,
                "epoch": epoch + 1,
                "best_epoch": best_epoch,
                "upscale": upscale,
                "frame_stack": train_ds.frame_stack,
                "input_mode": input_mode,
            },
        )
        tmp_state = out_dir / "last_train_state.pt.tmp"
        torch.save(
            {
                "next_epoch": epoch + 1,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_score": best_score,
                "best_epoch": best_epoch,
                "stale": stale,
                "history": history,
                "zero_shot": zero_shot_summary,
            },
            tmp_state,
        )
        tmp_state.replace(out_dir / "last_train_state.pt")
        (out_dir / "history.json").write_text(
            json.dumps(
                {
                    "model_id": model.model_id,
                    "input_mode": input_mode,
                    "seed": seed,
                    "train_samples": len(train_ds),
                    "val_samples": len(val_ds),
                    "elapsed_sec": round(time.time() - started, 3),
                    "best_epoch": best_epoch,
                    "zero_shot": zero_shot_summary,
                    "history": history,
                },
                indent=2,
            )
            + "\n"
        )

        ep_elapsed = time.time() - ep_start
        if (
            max_runtime_sec is not None
            and (epoch + 1) < epochs
            and (time.time() - started + ep_elapsed * 1.15) > max_runtime_sec
        ):
            print(
                f"stopping cleanly before deadline after epoch {epoch + 1}/{epochs} "
                f"(elapsed={time.time() - started:.1f}s, last_ep={ep_elapsed:.1f}s, limit={max_runtime_sec:.1f}s)",
                flush=True,
            )
            break

    trainable_n, total_n = model.parameter_counts()
    summary = {
        "model_id": model.model_id,
        "input_mode": input_mode,
        "seed": seed,
        "trainable_params": trainable_n,
        "total_params": total_n,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "elapsed_sec": round(time.time() - started, 3),
        "best_epoch": best_epoch,
        "zero_shot": zero_shot_summary,
        "history": history,
    }
    (out_dir / "history.json").write_text(json.dumps(summary, indent=2) + "\n")
    _plot_training_curves(history, best_epoch, out_dir / "training_curves.png")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--val-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--resume-adapter", type=Path, default=None)
    parser.add_argument("--resume-checkpoint", type=Path, default=None)
    parser.add_argument("--splits", type=Path, default=Path("splits.json"))
    parser.add_argument("--seed", type=int, default=1907)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--val-batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--neutral-keep-ratio", type=float, default=1.0)
    parser.add_argument(
        "--neutral-to-active-ratio",
        type=float,
        default=None,
        help="Optional cap on neutral samples relative to active samples (e.g. 1.5 keeps 1.5x active).",
    )
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora-preset",
        choices=tuple(LORA_TARGET_PRESETS),
        default="legacy",
        help="LoRA target preset: legacy (self_attn+mlp), full_llm (+linear_attn), full_multimodal (+ViT).",
    )
    parser.add_argument("--augment", choices=("none", "d4"), default="d4")
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--class-weight", choices=("none", "sqrt_inv"), default="none")
    parser.add_argument("--cost-kl-weight", type=float, default=0.0)
    parser.add_argument("--cost-temp", type=float, default=5.0)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--data-frac", type=float, default=1.0)
    parser.add_argument("--upscale", type=int, default=2)
    parser.add_argument("--input-mode", choices=INPUT_MODES, default="pixels")
    parser.add_argument("--val-live-difficulties", default="", help="Comma-separated difficulties (e.g. '3') for live validation checkpoint selection.")
    parser.add_argument("--val-live-max-frames", type=int, default=1500)
    parser.add_argument("--val-live-batch-size", type=int, default=16)
    parser.add_argument("--val-live-max-seeds", type=int, default=None)
    parser.add_argument("--zero-shot-eval", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-runtime-sec", type=float, default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()

    torch.set_num_threads(max(1, args.threads))
    _check_not_test_leakage(args.train_dir, args.splits)
    _check_not_test_leakage(args.val_dir, args.splits)

    dtype = torch.bfloat16 if args.bf16 else (torch.float16 if args.fp16 else None)
    # Single-GPU training works cleanly with direct `.to(cuda)` and avoids Accelerate hook overhead.
    device_map = None if (torch.cuda.device_count() <= 1) else "auto"

    train_ds = FrameStackDataset(
        args.train_dir,
        data_frac=args.data_frac,
        max_samples=args.max_train_samples,
        seed=args.seed,
        augment=args.augment,
        input_mode=args.input_mode,
    )
    if args.neutral_to_active_ratio is not None and args.neutral_to_active_ratio > 0.0:
        rng_sub = np.random.default_rng(args.seed + 7919)
        acts_sub = train_ds.actions[train_ds.indices]
        neut_pos = np.flatnonzero(acts_sub == 0)
        actv_pos = np.flatnonzero(acts_sub != 0)
        keep_n = min(len(neut_pos), max(1, int(round(len(actv_pos) * args.neutral_to_active_ratio))))
        kept_neut = rng_sub.choice(neut_pos, size=keep_n, replace=False) if keep_n < len(neut_pos) else neut_pos
        kept = np.sort(np.concatenate([kept_neut, actv_pos]))
        train_ds.indices = train_ds.indices[kept]
        print(
            f"neutral-to-active cap ({args.neutral_to_active_ratio:.2f}x): "
            f"neutral {len(neut_pos)} -> {len(kept_neut)}, active {len(actv_pos)}, total={len(train_ds)}",
            flush=True,
        )
    elif 0.0 < args.neutral_keep_ratio < 1.0:
        rng_sub = np.random.default_rng(args.seed + 7919)
        acts_sub = train_ds.actions[train_ds.indices]
        neut_pos = np.flatnonzero(acts_sub == 0)
        actv_pos = np.flatnonzero(acts_sub != 0)
        keep_n = max(1, int(round(len(neut_pos) * args.neutral_keep_ratio)))
        kept_neut = rng_sub.choice(neut_pos, size=keep_n, replace=False)
        kept = np.sort(np.concatenate([kept_neut, actv_pos]))
        train_ds.indices = train_ds.indices[kept]
        print(
            f"neutral subsampling ({args.neutral_keep_ratio:.2f}): "
            f"neutral {len(neut_pos)} -> {len(kept_neut)}, active {len(actv_pos)}, total={len(train_ds)}",
            flush=True,
        )
    val_ds = FrameStackDataset(
        args.val_dir,
        max_samples=args.max_val_samples,
        seed=args.seed,
        augment="none",
        input_mode=args.input_mode,
    )

    val_live_difficulties: list[int] | None = None
    val_live_seeds: list[int] | None = None
    if args.val_live_difficulties.strip():
        val_live_difficulties = [
            int(tok.strip()) for tok in args.val_live_difficulties.split(",") if tok.strip()
        ]
        splits = json.loads(args.splits.read_text())
        val_live_seeds = [int(s) for s in splits["shared_val_seeds"]]
        if args.val_live_max_seeds is not None:
            val_live_seeds = val_live_seeds[: max(1, int(args.val_live_max_seeds))]

    resume_adapter = args.resume_adapter
    if resume_adapter is None and args.resume_checkpoint is not None:
        candidate = args.resume_checkpoint.parent / "last_adapter"
        if candidate.exists():
            resume_adapter = candidate

    model, processor = SinglePassQwenDecisionModel.from_pretrained(
        args.model_id,
        adapter_dir=resume_adapter,
        dtype=dtype,
        device_map=device_map,
        apply_lora=(resume_adapter is None),
        adapter_trainable=(resume_adapter is not None),
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_preset=args.lora_preset,
    )
    if args.gradient_checkpointing:
        model.enable_gradient_checkpointing()
    trainable, total = model.parameter_counts()
    print(
        f"loaded {args.model_id} [input_mode={args.input_mode}, lora_preset={args.lora_preset}]: "
        f"trainable={trainable:,} / total={total:,} ({100.0 * trainable / total:.2f}%)"
    )

    train_lora_loop(
        model,
        processor,
        train_ds,
        val_ds,
        out_dir=args.out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        val_batch_size=args.val_batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        label_smoothing=args.label_smoothing,
        class_weight=args.class_weight,
        patience=args.patience,
        upscale=args.upscale,
        input_mode=args.input_mode,
        seed=args.seed,
        zero_shot_eval=args.zero_shot_eval,
        num_workers=args.num_workers,
        resume_checkpoint=args.resume_checkpoint,
        max_runtime_sec=args.max_runtime_sec,
        cost_kl_weight=args.cost_kl_weight,
        cost_temp=args.cost_temp,
        lora_preset=args.lora_preset,
        val_live_seeds=val_live_seeds,
        val_live_difficulties=val_live_difficulties,
        val_live_max_frames=args.val_live_max_frames,
        val_live_batch_size=args.val_live_batch_size,
        threads=args.threads,
    )


if __name__ == "__main__":
    main()
