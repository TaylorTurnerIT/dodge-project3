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

from generalist.common import (
    FRAME_SIDE,
    INPUT_MODES,
    build_decision_messages,
    format_tier3_state,
    frames_to_pil_rgb,
    mode_includes_player_velocity,
    mode_uses_pixels,
    mode_uses_state,
)
from generalist.model import SinglePassQwenDecisionModel, sync_device

ROOT = Path(__file__).resolve().parent.parent


def summarize_group(rows: list[dict], max_frames: int | None) -> dict:
    if not rows:
        return {"games": 0}
    values = sorted(int(r["alive_frames"]) for r in rows)
    n = len(values)
    q1 = values[math.ceil(0.25 * n) - 1]
    causes = dict(sorted(Counter(r["death_cause"] for r in rows if r.get("death_cause")).items()))
    capped = (
        0
        if max_frames is None
        else sum(1 for r in rows if not r["dead"] or int(r["alive_frames"]) >= max_frames)
    )
    ms_values = [r["ms_per_decision"] for r in rows if r.get("ms_per_decision") is not None]
    scores = [float(r["score"]) for r in rows if r.get("score") is not None]
    sat_frames = [
        int(r["max_difficulty_frame"])
        for r in rows
        if r.get("max_difficulty_frame") is not None
    ]
    out = {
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
    if scores:
        out["mean_score"] = float(sum(scores) / len(scores))
        out["max_score"] = float(max(scores))
    if any("max_difficulty_frame" in r for r in rows):
        out["reached_max_difficulty"] = len(sat_frames)
        out["median_max_difficulty_frame"] = (
            float(statistics.median(sat_frames)) if sat_frames else None
        )
    return out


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
    max_frames: int | None,
    patterns: bool,
    threads: int,
) -> list[dict]:
    env = os.environ.copy()
    env["HNN_SURVIVAL_DETAIL"] = "1"
    env["DODGE_THREADS"] = str(threads)
    contiguous = seeds == list(range(seeds[0], seeds[0] + len(seeds)))
    frame_arg = 0 if max_frames is None else int(max_frames)
    diff_arg = ",".join(str(d) for d in difficulties)

    t0 = time.perf_counter()
    rows: list[dict] = []
    batches = [(seeds[0], len(seeds))] if contiguous else [(s, 1) for s in seeds]
    for first_seed, count in batches:
        cmd = [
            str(dodge_danger),
            "--survival",
            "--policy",
            policy,
            "--difficulties",
            diff_arg,
            "--seed",
            str(first_seed),
            "--seeds",
            str(count),
            "--frames",
            str(frame_arg),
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
            if len(parts) == 10 and parts[0] == "survival_detail":
                diff = int(parts[1])
                seed = int(parts[2])
                alive = int(parts[3])
                dead = parts[4] == "1"
                score = float(parts[5])
                cause = None if parts[6] == "none" else parts[6]
                sat_raw = int(parts[7])
                sat_frame = None if sat_raw < 0 else sat_raw
                end_speed = float(parts[8])
                end_enemy_est = float(parts[9])
                rows.append(
                    {
                        "difficulty": diff,
                        "seed": seed,
                        "alive_frames": alive,
                        "dead": dead,
                        "capped": (max_frames is not None) and (alive >= max_frames) and (not dead),
                        "death_cause": cause,
                        "score": score,
                        "max_difficulty_frame": sat_frame,
                        "end_speed": end_speed,
                        "end_enemy_est": end_enemy_est,
                    }
                )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    total_decisions = max(1, sum(r["alive_frames"] for r in rows))
    # Multi-threaded wall ms / total decisions across threads (effective amortized wall latency)
    ms_per_decision = elapsed_ms / total_decisions
    for r in rows:
        r["ms_per_decision"] = float(ms_per_decision)
    rows.sort(key=lambda r: (r["difficulty"], r["seed"]))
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
    max_frames: int | None,
    patterns: bool,
    powerups: bool,
    frame_stack: int,
    frame_gap: int,
    upscale: int,
    master_seed: int,
    input_mode: str = "pixels",
    eval_batch_size: int = 1,
    model: SinglePassQwenDecisionModel | None = None,
    processor: object | None = None,
) -> list[dict]:
    if input_mode not in INPUT_MODES:
        raise ValueError(f"input_mode must be one of {INPUT_MODES}, got {input_mode!r}")
    rng = random.Random(master_seed)
    queue = [(diff, seed) for diff in difficulties for seed in seeds]
    n_workers = 1 if policy == "random" else max(1, min(int(eval_batch_size), len(queue)))
    clients = [BridgeClient(vlm_bridge) for _ in range(n_workers)]
    rows_by_key: dict[tuple[int, int], dict] = {}
    ring_cap = (frame_stack - 1) * frame_gap + 1
    device = None
    if model is not None:
        try:
            device = next(model.backbone.parameters()).device
        except StopIteration:
            device = torch.device("cpu")
        model.eval()

    uses_pixels = mode_uses_pixels(input_mode)
    uses_state = mode_uses_state(input_mode)
    inc_pvel = mode_includes_player_velocity(input_mode)

    use_vit_cache = (
        policy != "random"
        and uses_pixels
        and model is not None
        and processor is not None
        and device is not None
        and model._inner_multimodal_model() is not None
    )
    mm_out_cls = None
    img_pad_tok: str | None = None
    img_pad_id: int | None = None
    n_pad_per_img: int = 0
    single_grid_thw: torch.Tensor | None = None
    dummy_imgs = None
    if use_vit_cache:
        from transformers.modeling_outputs import BaseModelOutputWithPooling

        assert processor is not None and device is not None
        mm_out_cls = BaseModelOutputWithPooling
        dummy_imgs = frames_to_pil_rgb(
            np.zeros((frame_stack, FRAME_SIDE, FRAME_SIDE), dtype=np.uint8), upscale=upscale
        )
        dummy_state_text = (
            format_tier3_state(
                {"d": 1, "spd": 1.0, "p": [64, 64, 0, 0, 3], "e": [], "r": []},
                include_player_velocity=inc_pvel,
            )
            if uses_state
            else None
        )
        dummy_prompt = processor.apply_chat_template(
            build_decision_messages(dummy_imgs, state_text=dummy_state_text, input_mode=input_mode),
            tokenize=False,
            add_generation_prompt=True,
        )
        full_in = processor(
            text=[dummy_prompt], images=[dummy_imgs], padding=True, return_tensors="pt"
        )
        img_pad_tok = getattr(processor, "image_token", "<|image_pad|>")
        img_pad_id = int(processor.tokenizer.convert_tokens_to_ids(img_pad_tok))
        n_pad_per_img = int((full_in["input_ids"][0] == img_pad_id).sum().item()) // frame_stack
        single_grid_thw = full_in["image_grid_thw"].to(device)

    def _encode_frames_batch(frames_list: list[np.ndarray]) -> list[torch.Tensor]:
        assert model is not None and processor is not None and device is not None
        pil_list = [frames_to_pil_rgb(f[None, ...], upscale=upscale)[0] for f in frames_list]
        enc_in = processor.image_processor(images=pil_list, return_tensors="pt")
        embs = model.encode_image_features(
            enc_in["pixel_values"].to(device),
            enc_in["image_grid_thw"].to(device),
        )
        return list(embs)

    def _init_slot(client: BridgeClient, diff: int, seed: int) -> dict:
        resp = client.send(
            {
                "cmd": "reset",
                "seed": seed,
                "difficulty": diff,
                "patterns": patterns,
                "powerups": powerups,
            }
        )
        slot: dict = {
            "client": client,
            "diff": diff,
            "seed": seed,
            "resp": resp,
            "ring": deque(maxlen=ring_cap),
            "emb_ring": deque(maxlen=ring_cap),
            "decision_ms_sum": 0.0,
            "decisions": 0,
            "needs_encode": False,
        }
        if uses_pixels:
            f0 = _decode_hex_frame(resp["frame_hex"])
            slot["ring"].append(f0)
            if use_vit_cache:
                slot["needs_encode"] = True
        return slot

    try:
        q_idx = 0
        active: list[dict] = []
        for client in clients:
            if q_idx < len(queue):
                diff, seed = queue[q_idx]
                q_idx += 1
                active.append(_init_slot(client, diff, seed))

        while active:
            # Batch-encode any newly reset or newly stepped frames for cached ViT modes.
            if use_vit_cache:
                to_enc = [s for s in active if s["needs_encode"]]
                if to_enc:
                    t_enc = time.perf_counter()
                    new_embs = _encode_frames_batch([s["ring"][-1] for s in to_enc])
                    assert device is not None
                    sync_device(device)
                    enc_ms_each = ((time.perf_counter() - t_enc) * 1000.0) / len(to_enc)
                    for s, emb in zip(to_enc, new_embs):
                        s["emb_ring"].append(emb)
                        s["needs_encode"] = False
                        s["decision_ms_sum"] += enc_ms_each

            t0 = time.perf_counter()
            if policy == "random":
                actions = [rng.randrange(9) for _ in active]
            elif not uses_pixels:
                assert model is not None and processor is not None and device is not None
                prompts = [
                    processor.apply_chat_template(
                        build_decision_messages(
                            None,
                            state_text=format_tier3_state(
                                s["resp"]["state"], include_player_velocity=inc_pvel
                            ),
                            input_mode=input_mode,
                        ),
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    for s in active
                ]
                inputs = processor(text=prompts, padding=True, return_tensors="pt")
                moved = {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}
                with torch.no_grad():
                    probs = model.predict_probs(**moved)
                sync_device(device)
                actions = [int(a) for a in probs.argmax(dim=-1).cpu().tolist()]
            elif use_vit_cache and mm_out_cls is not None and single_grid_thw is not None:
                assert (
                    model is not None
                    and processor is not None
                    and device is not None
                    and img_pad_tok is not None
                    and img_pad_id is not None
                    and dummy_imgs is not None
                )
                prompts = []
                stacked_embs: list[torch.Tensor] = []
                for s in active:
                    er = s["emb_ring"]
                    idxs = [max(0, len(er) - 1 - k * frame_gap) for k in range(frame_stack - 1, -1, -1)]
                    stacked_embs.extend(er[i] for i in idxs)
                    st_txt = (
                        format_tier3_state(s["resp"]["state"], include_player_velocity=inc_pvel)
                        if uses_state
                        else None
                    )
                    raw_prompt = processor.apply_chat_template(
                        build_decision_messages(dummy_imgs, state_text=st_txt, input_mode=input_mode),
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    prompts.append(raw_prompt.replace(img_pad_tok, img_pad_tok * n_pad_per_img))
                tok_in = processor.tokenizer(
                    prompts, padding=True, return_tensors="pt", add_special_tokens=False
                )
                input_ids = tok_in["input_ids"].to(device)
                attn_mask = tok_in["attention_mask"].to(device)
                mm_types = (input_ids == img_pad_id).to(torch.long)
                grid_thw = single_grid_thw.repeat(len(active), 1)
                with torch.no_grad():
                    probs = model.predict_probs(
                        input_ids=input_ids,
                        attention_mask=attn_mask,
                        mm_token_type_ids=mm_types,
                        image_grid_thw=grid_thw,
                        mm_encoder_outputs={"image": mm_out_cls(pooler_output=tuple(stacked_embs))},
                    )
                sync_device(device)
                actions = [int(a) for a in probs.argmax(dim=-1).cpu().tolist()]
            else:
                assert model is not None and processor is not None and device is not None
                prompts = []
                all_imgs = []
                for s in active:
                    ring = s["ring"]
                    idxs = [max(0, len(ring) - 1 - k * frame_gap) for k in range(frame_stack - 1, -1, -1)]
                    stack = np.stack([ring[i] for i in idxs], axis=0)
                    imgs = frames_to_pil_rgb(stack, upscale=upscale)
                    st_txt = (
                        format_tier3_state(s["resp"]["state"], include_player_velocity=inc_pvel)
                        if uses_state
                        else None
                    )
                    msgs = build_decision_messages(imgs, state_text=st_txt, input_mode=input_mode)
                    prompts.append(
                        processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                    )
                    all_imgs.append(imgs)
                inputs = processor(text=prompts, images=all_imgs, padding=True, return_tensors="pt")
                moved = {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}
                with torch.no_grad():
                    probs = model.predict_probs(**moved)
                sync_device(device)
                actions = [int(a) for a in probs.argmax(dim=-1).cpu().tolist()]

            step_ms_each = ((time.perf_counter() - t0) * 1000.0) / len(active)
            next_active: list[dict] = []
            for s, action in zip(active, actions):
                s["decision_ms_sum"] += step_ms_each
                s["decisions"] += 1
                resp = s["client"].send({"cmd": "step", "action": action, "repeat": 1})
                s["resp"] = resp
                finished = bool(resp["dead"]) or (
                    max_frames is not None and int(resp["alive_frames"]) >= max_frames
                )
                if not finished:
                    if uses_pixels:
                        s["ring"].append(_decode_hex_frame(resp["frame_hex"]))
                        if use_vit_cache:
                            s["needs_encode"] = True
                    next_active.append(s)
                else:
                    row_rec = {
                        "difficulty": s["diff"],
                        "seed": s["seed"],
                        "alive_frames": int(resp["alive_frames"]),
                        "dead": bool(resp["dead"]),
                        "capped": (not bool(resp["dead"]))
                        and (max_frames is not None and int(resp["alive_frames"]) >= max_frames),
                        "death_cause": resp.get("death_cause"),
                        "score": resp.get("score"),
                        "ms_per_decision": s["decision_ms_sum"] / max(s["decisions"], 1),
                    }
                    rows_by_key[(s["diff"], s["seed"])] = row_rec
                    if policy != "random":
                        print(
                            f"  [{policy}/{input_mode}] game {len(rows_by_key)}/{len(queue)} "
                            f"D{s['diff']} seed={s['seed']}: alive={row_rec['alive_frames']} "
                            f"dead={row_rec['dead']} ({row_rec['ms_per_decision']:.1f} ms/f)",
                            flush=True,
                        )
                    if q_idx < len(queue):
                        diff, seed = queue[q_idx]
                        q_idx += 1
                        next_active.append(_init_slot(s["client"], diff, seed))
            active = next_active
    finally:
        for client in clients:
            client.close()

    return [rows_by_key[key] for key in queue]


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
    parser.add_argument("--upscale", type=int, default=None)
    parser.add_argument("--input-mode", choices=INPUT_MODES, default="pixels")
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if args.split == "test" and not args.confirm_final_test:
        raise ValueError(
            "Refusing to run held-out shared_test_seeds without --confirm-final-test."
        )
    saved_upscale: int | None = None
    if args.policy == "qwen_lora" and args.adapter_dir is not None:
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

    torch.set_num_threads(max(1, args.threads))
    splits = json.loads(args.splits.read_text())
    split_key = "shared_val_seeds" if args.split == "val" else "shared_test_seeds"
    seeds = [int(s) for s in splits[split_key]]
    eval_cfg = splits["gameplay_eval"]
    difficulties = [int(d) for d in eval_cfg["difficulties"]]
    if args.max_frames is not None:
        max_frames: int | None = None if args.max_frames <= 0 else int(args.max_frames)
    else:
        raw_cap = eval_cfg.get("max_frames")
        max_frames = None if (raw_cap is None or int(raw_cap) <= 0) else int(raw_cap)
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
            device_map = None if (torch.cuda.device_count() <= 1) else "auto"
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
            input_mode=args.input_mode,
            eval_batch_size=args.eval_batch_size,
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
        "input_mode": args.input_mode if args.policy.startswith("qwen_") else None,
        "eval_batch_size": args.eval_batch_size if args.policy.startswith("qwen_") else None,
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
    cap_str = "uncapped" if max_frames is None else str(max_frames)
    sat_str = (
        f" sat={overall['reached_max_difficulty']}/{overall['games']}"
        if "reached_max_difficulty" in overall
        else ""
    )
    print(
        f"eval_gameplay ({args.policy}, split={args.split}, cap={cap_str}, n={overall['games']}): "
        f"mean={overall['mean_frames']:.1f} median={overall['median_frames']:.1f} "
        f"q1={overall['q1_frames']} min={overall['min_frames']} max={overall['max_frames']} "
        f"capped={overall['capped']}/{overall['games']}{sat_str}"
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
        print("wrote", args.out)


if __name__ == "__main__":
    main()
