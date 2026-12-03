"""Shared live-gameplay evaluation on identical Dodge seeds and difficulties."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import subprocess
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np
import torch

from generalist.common import FRAME_SIDE, build_decision_messages, frames_to_pil_rgb
from generalist.model import SinglePassQwenDecisionModel

ROOT = Path(__file__).resolve().parent.parent


def summarize_group(rows: list[dict], max_frames: int) -> dict:
    if not rows:
        return {"games": 0}
    values = sorted(int(r["alive_frames"]) for r in rows)
    n = len(values)
    q1 = values[math.ceil(0.25 * n) - 1]
    causes = dict(sorted(Counter(r["death_cause"] for r in rows if r.get("death_cause")).items()))
    capped = sum(1 for r in rows if not r["dead"] or int(r["alive_frames"]) >= max_frames)
    ms_values = [r["ms_per_decision"] for r in rows if r.get("ms_per_decision") is not None]
    return {
        "games": n,
        "mean_frames": float(sum(values) / n),
        "q1_frames": int(q1),
        "median_frames": float(statistics.median(values)),
        "min_frames": int(values[0]),
        "max_frames": int(values[-1]),
        "deaths": sum(1 for r in rows if r["dead"]),
        "capped": int(capped),
        "mean_ms_per_decision": float(sum(ms_values) / len(ms_values)) if ms_values else None,
        "death_causes": causes,
    }


def _ensure_rust_bins(threads: int) -> tuple[Path, Path]:
    dodge_danger = ROOT / "target" / "release" / "dodge-danger"
    vlm_bridge = ROOT / "target" / "release" / "examples" / "vlm_bridge"
    if dodge_danger.exists() and vlm_bridge.exists():
        return dodge_danger, vlm_bridge
    env = os.environ.copy()
    env["CARGO_BUILD_JOBS"] = str(threads)
    cargo_bin = Path.home() / ".cargo" / "bin"
    if cargo_bin.exists():
        env["PATH"] = f"{cargo_bin}:{env.get('PATH', '')}"
    subprocess.run(
        [
            "cargo",
            "build",
            "--release",
            "-p",
            "dodge-danger",
            "--bin",
            "dodge-danger",
            "--example",
            "vlm_bridge",
            "-j",
            str(threads),
        ],
        cwd=ROOT,
        env=env,
        check=True,
    )
    return dodge_danger, vlm_bridge


def _run_native_survival(
    dodge_danger: Path,
    *,
    policy: str,
    physics_model: Path | None,
    seeds: list[int],
    difficulties: list[int],
    max_frames: int,
    patterns: bool,
    threads: int,
) -> list[dict]:
    env = os.environ.copy()
    env["HNN_SURVIVAL_ROWS"] = "1"
    env["DODGE_THREADS"] = str(threads)
    contiguous = seeds == list(range(seeds[0], seeds[0] + len(seeds)))

    rows: list[dict] = []
    for diff in difficulties:
        t0 = time.perf_counter()
        diff_rows: list[dict] = []
        batches = [(seeds[0], len(seeds))] if contiguous else [(s, 1) for s in seeds]
        for first_seed, count in batches:
            cmd = [
                str(dodge_danger),
                "--survival",
                "--policy",
                policy,
                "--difficulty",
                str(diff),
                "--seed",
                str(first_seed),
                "--seeds",
                str(count),
                "--frames",
                str(max_frames),
            ]
            if patterns:
                cmd.append("--patterns")
            if policy == "hnn":
                if physics_model is None:
                    raise ValueError("--physics-model required for --policy hnn")
                cmd.extend(["--physics-model", str(physics_model)])
            proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, check=True)
            for line in proc.stdout.splitlines():
                parts = line.split()
                if len(parts) == 4 and parts[0] == "survival_seed":
                    diff_rows.append(
                        {
                            "difficulty": diff,
                            "seed": int(parts[1]),
                            "alive_frames": int(parts[2]),
                            "dead": parts[3] == "1",
                            "capped": int(parts[2]) >= max_frames and parts[3] != "1",
                            "death_cause": None,
                            "score": None,
                        }
                    )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        total_decisions = max(1, sum(r["alive_frames"] for r in diff_rows))
        # Multi-threaded wall ms / total decisions across threads (effective wall latency)
        ms_per_decision = elapsed_ms / total_decisions
        for r in diff_rows:
            r["ms_per_decision"] = float(ms_per_decision)
        rows.extend(diff_rows)
    return rows


class BridgeClient:
    """Persistent stdio client for `target/release/examples/vlm_bridge`."""

    def __init__(self, binary_path: Path) -> None:
        self.proc = subprocess.Popen(
            [str(binary_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def send(self, payload: dict) -> dict:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("vlm_bridge exited unexpectedly")
        resp = json.loads(line)
        if not resp.get("ok", False):
            raise RuntimeError(f"vlm_bridge error: {resp.get('error')}")
        return resp

    def close(self) -> None:
        try:
            self.send({"cmd": "quit"})
        except Exception:
            pass
        self.proc.wait(timeout=5)


def _decode_hex_frame(frame_hex: str) -> np.ndarray:
    raw = bytes.fromhex(frame_hex)
    return np.frombuffer(raw, dtype=np.uint8).reshape(FRAME_SIDE, FRAME_SIDE).copy()


def _run_bridge_gameplay(
    vlm_bridge: Path,
    *,
    policy: str,
    seeds: list[int],
    difficulties: list[int],
    max_frames: int,
    patterns: bool,
    powerups: bool,
    frame_stack: int,
    frame_gap: int,
    upscale: int,
    master_seed: int,
    model: SinglePassQwenDecisionModel | None = None,
    processor: object | None = None,
) -> list[dict]:
    rng = random.Random(master_seed)
    client = BridgeClient(vlm_bridge)
    rows: list[dict] = []
    ring_cap = (frame_stack - 1) * frame_gap + 1
    device = None
    if model is not None:
        try:
            device = next(model.backbone.parameters()).device
        except StopIteration:
            device = torch.device("cpu")
        model.eval()

    try:
        for diff in difficulties:
            for seed in seeds:
                resp = client.send(
                    {
                        "cmd": "reset",
                        "seed": seed,
                        "difficulty": diff,
                        "patterns": patterns,
                        "powerups": powerups,
                    }
                )
                ring: deque[np.ndarray] = deque(maxlen=ring_cap)
                ring.append(_decode_hex_frame(resp["frame_hex"]))
                decision_ms_sum = 0.0
                decisions = 0

                while not resp["dead"] and int(resp["alive_frames"]) < max_frames:
                    t0 = time.perf_counter()
                    if policy == "random":
                        action = rng.randrange(9)
                    else:
                        assert model is not None and processor is not None and device is not None
                        idxs = [max(0, len(ring) - 1 - k * frame_gap) for k in range(frame_stack - 1, -1, -1)]
                        stack = np.stack([ring[i] for i in idxs], axis=0)
                        imgs = frames_to_pil_rgb(stack, upscale=upscale)
                        msgs = build_decision_messages(imgs)
                        prompt = processor.apply_chat_template(
                            msgs, tokenize=False, add_generation_prompt=True
                        )
                        inputs = processor(
                            text=[prompt], images=[imgs], padding=True, return_tensors="pt"
                        )
                        moved = {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}
                        with torch.no_grad():
                            probs = model.predict_probs(**moved)
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        action = int(probs[0].argmax().item())
                    decision_ms_sum += (time.perf_counter() - t0) * 1000.0
                    decisions += 1

                    resp = client.send({"cmd": "step", "action": action, "repeat": 1})
                    ring.append(_decode_hex_frame(resp["frame_hex"]))

                rows.append(
                    {
                        "difficulty": diff,
                        "seed": seed,
                        "alive_frames": int(resp["alive_frames"]),
                        "dead": bool(resp["dead"]),
                        "capped": (not bool(resp["dead"])) and int(resp["alive_frames"]) >= max_frames,
                        "death_cause": resp.get("death_cause"),
                        "score": resp.get("score"),
                        "ms_per_decision": decision_ms_sum / max(decisions, 1),
                    }
                )
    finally:
        client.close()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--policy",
        choices=("hnn", "exact", "lookahead", "random", "qwen_zeroshot", "qwen_lora"),
        required=True,
    )
    parser.add_argument("--splits", type=Path, default=Path("splits.json"))
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--confirm-final-test", action="store_true")
    parser.add_argument("--physics-model", type=Path, default=Path("models/specialist_hnn_events.json"))
    parser.add_argument("--model-id", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--adapter-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=1907)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--upscale", type=int, default=2)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if args.split == "test" and not args.confirm_final_test:
        raise ValueError(
            "Refusing to run held-out shared_test_seeds without --confirm-final-test."
        )

    torch.set_num_threads(max(1, args.threads))
    splits = json.loads(args.splits.read_text())
    split_key = "shared_val_seeds" if args.split == "val" else "shared_test_seeds"
    seeds = [int(s) for s in splits[split_key]]
    eval_cfg = splits["gameplay_eval"]
    difficulties = [int(d) for d in eval_cfg["difficulties"]]
    max_frames = int(args.max_frames or eval_cfg["max_frames"])
    patterns = bool(eval_cfg["patterns"])
    powerups = bool(eval_cfg["powerups"])
    frame_stack = int(eval_cfg.get("frame_stack", 3))
    frame_gap = int(eval_cfg.get("frame_gap", 2))

    dodge_danger, vlm_bridge = _ensure_rust_bins(args.threads)

    if args.policy in ("hnn", "exact", "lookahead"):
        rows = _run_native_survival(
            dodge_danger,
            policy=args.policy,
            physics_model=args.physics_model if args.policy == "hnn" else None,
            seeds=seeds,
            difficulties=difficulties,
            max_frames=max_frames,
            patterns=patterns,
            threads=args.threads,
        )
    else:
        model = None
        processor = None
        if args.policy in ("qwen_zeroshot", "qwen_lora"):
            if args.policy == "qwen_lora" and args.adapter_dir is None:
                raise ValueError("--adapter-dir is required for --policy qwen_lora")
            dtype = torch.bfloat16 if args.bf16 else None
            device_map = "auto" if torch.cuda.is_available() else None
            model, processor = SinglePassQwenDecisionModel.from_pretrained(
                args.model_id,
                adapter_dir=args.adapter_dir if args.policy == "qwen_lora" else None,
                dtype=dtype,
                device_map=device_map,
                apply_lora=False,
            )
        rows = _run_bridge_gameplay(
            vlm_bridge,
            policy=args.policy,
            seeds=seeds,
            difficulties=difficulties,
            max_frames=max_frames,
            patterns=patterns,
            powerups=powerups,
            frame_stack=frame_stack,
            frame_gap=frame_gap,
            upscale=args.upscale,
            master_seed=args.seed,
            model=model,
            processor=processor,
        )

    per_difficulty = {
        str(d): summarize_group([r for r in rows if r["difficulty"] == d], max_frames)
        for d in difficulties
    }
    overall = summarize_group(rows, max_frames)

    result = {
        "policy": args.policy,
        "split": args.split,
        "seeds": seeds,
        "difficulties": difficulties,
        "patterns": patterns,
        "powerups": powerups,
        "max_frames": max_frames,
        "physics_model": str(args.physics_model) if args.policy == "hnn" else None,
        "model_id": args.model_id if args.policy.startswith("qwen_") else None,
        "adapter_dir": str(args.adapter_dir) if args.policy == "qwen_lora" else None,
        "per_difficulty": per_difficulty,
        "overall": overall,
        "rows": rows,
    }
    print(
        f"eval_gameplay ({args.policy}, split={args.split}, n={overall['games']}): "
        f"mean={overall['mean_frames']:.1f} median={overall['median_frames']:.1f} "
        f"q1={overall['q1_frames']} min={overall['min_frames']} capped={overall['capped']}/{overall['games']}"
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
        print("wrote", args.out)


if __name__ == "__main__":
    main()
