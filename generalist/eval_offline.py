"""Offline 9-action evaluation for recorded HNN, zero-shot Qwen3.5, and LoRA Qwen3.5."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from generalist.common import INPUT_MODES, FrameStackDataset, compute_classification_metrics
from generalist.model import SinglePassQwenDecisionModel, collate_decision_batch, sync_device


def _guard_test_split(data_dir: Path, splits_path: Path | None, split: str | None, confirm_final_test: bool) -> None:
    is_test = split == "test"
    if splits_path and splits_path.exists():
        manifest = data_dir / "manifest.json"
        if manifest.exists():
            test_seeds = set(json.loads(splits_path.read_text()).get("shared_test_seeds", []))
            used_seeds = set(json.loads(manifest.read_text()).get("seeds", []))
            if test_seeds & used_seeds:
                is_test = True
    if is_test and not confirm_final_test:
        raise ValueError(
            "Dataset contains held-out shared_test_seeds; pass --confirm-final-test only for the final test run."
        )


def evaluate_model_predictions(
    model: SinglePassQwenDecisionModel,
    processor: Any,
    dataset: FrameStackDataset,
    *,
    batch_size: int = 8,
    upscale: int = 2,
    input_mode: str = "pixels",
    device: torch.device | None = None,
) -> tuple[dict, float]:
    if device is None:
        try:
            device = next(model.backbone.parameters()).device
        except StopIteration:
            device = torch.device("cpu")

    def collate_fn(items: list[dict]):
        return collate_decision_batch(items, processor, upscale=upscale, input_mode=input_mode)

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    model.eval()
    all_true: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []
    elapsed_ms_total = 0.0
    total_n = 0

    with torch.no_grad():
        for b_idx, (inputs, labels) in enumerate(loader):
            moved = {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}
            t0 = time.perf_counter()
            probs = model.predict_probs(**moved)
            sync_device(device)
            elapsed_ms_total += (time.perf_counter() - t0) * 1000.0
            total_n += int(labels.shape[0])
            all_true.append(labels.numpy())
            all_pred.append(probs.argmax(dim=-1).cpu().numpy())
            if (b_idx + 1) % 50 == 0 or (b_idx + 1) == len(loader):
                print(
                    f"  eval_offline progress: {total_n}/{len(dataset)} "
                    f"({elapsed_ms_total / max(total_n, 1):.2f} ms/sample)",
                    flush=True,
                )

    y_true = np.concatenate(all_true) if all_true else np.empty((0,), dtype=np.int64)
    y_pred = np.concatenate(all_pred) if all_pred else np.empty((0,), dtype=np.int64)
    metrics = compute_classification_metrics(y_true, y_pred)
    mean_ms = elapsed_ms_total / max(total_n, 1)
    return metrics, float(mean_ms)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("hnn_recorded", "qwen_zeroshot", "qwen_lora"), required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--splits", type=Path, default=Path("splits.json"))
    parser.add_argument("--split", choices=("val", "test"), default=None)
    parser.add_argument("--confirm-final-test", action="store_true")
    parser.add_argument("--model-id", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--adapter-dir", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--upscale", type=int, default=None)
    parser.add_argument("--input-mode", choices=INPUT_MODES, default="pixels")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    torch.set_num_threads(max(1, args.threads))
    _guard_test_split(args.data_dir, args.splits, args.split, args.confirm_final_test)

    saved_upscale: int | None = None
    if args.mode == "qwen_lora" and args.adapter_dir is not None:
        meta_path = args.adapter_dir / "decision_meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            saved_mode = meta.get("input_mode")
            if saved_mode is not None and saved_mode != args.input_mode:
                raise ValueError(
                    f"Adapter {args.adapter_dir} was trained with input_mode={saved_mode!r}, "
                    f"not {args.input_mode!r}"
                )
            if meta.get("upscale") is not None:
                saved_upscale = int(meta["upscale"])
    if args.upscale is None:
        args.upscale = saved_upscale if saved_upscale is not None else 2
    elif saved_upscale is not None and args.upscale != saved_upscale:
        raise ValueError(
            f"Adapter {args.adapter_dir} was trained with upscale={saved_upscale}, "
            f"not {args.upscale}"
        )

    dataset = FrameStackDataset(
        args.data_dir, max_samples=args.max_samples, augment="none", input_mode=args.input_mode
    )
    mean_ms: float | None = None

    if args.mode == "hnn_recorded":
        if dataset.hnn_actions is None:
            raise ValueError(f"{args.data_dir}/samples.jsonl does not contain hnn_action predictions")
        y_true = dataset.actions[dataset.indices]
        y_pred = dataset.hnn_actions[dataset.indices]
        metrics = compute_classification_metrics(y_true, y_pred)
        trainable_params = 4738
        total_params = 4738
    else:
        if args.mode == "qwen_lora" and args.adapter_dir is None:
            raise ValueError("--adapter-dir is required for --mode qwen_lora")
        dtype = torch.bfloat16 if args.bf16 else None
        device_map = None if (torch.cuda.device_count() <= 1) else "auto"
        model, processor = SinglePassQwenDecisionModel.from_pretrained(
            args.model_id,
            adapter_dir=args.adapter_dir if args.mode == "qwen_lora" else None,
            dtype=dtype,
            device_map=device_map,
            apply_lora=False,
        )
        trainable_params, total_params = model.parameter_counts()
        if args.mode == "qwen_lora" and args.adapter_dir is not None:
            meta_path = args.adapter_dir / "decision_meta.json"
            if meta_path.exists():
                trainable_params = int(json.loads(meta_path.read_text()).get("trainable_params", trainable_params))
        elif args.mode == "qwen_zeroshot":
            trainable_params = 0
        metrics, mean_ms = evaluate_model_predictions(
            model,
            processor,
            dataset,
            batch_size=args.batch_size,
            upscale=args.upscale,
            input_mode=args.input_mode,
        )

    result = {
        "mode": args.mode,
        "input_mode": args.input_mode,
        "split": args.split,
        "data_dir": str(args.data_dir),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "mean_ms_per_sample": mean_ms,
        **metrics,
    }
    print(
        f"eval_offline ({args.mode}, n={result['samples']}): "
        f"top1_acc={result['top1_acc']:.4f} macro_f1={result['macro_f1']:.4f} "
        f"mean_ms={mean_ms if mean_ms is not None else 'n/a'}"
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
        print("wrote", args.out)


if __name__ == "__main__":
    main()
