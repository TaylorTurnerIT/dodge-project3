"""Stage 2 iterative DAgger with death-window mining and live validation selection."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader

from generalist.common import (
    FRAME_SIDE,
    INPUT_MODES,
    FrameStackDataset,
    InMemoryDecisionDataset,
    build_decision_messages,
    format_tier3_state,
    frames_to_pil_rgb,
    mode_includes_player_velocity,
    mode_uses_pixels,
    mode_uses_state,
)
from generalist.eval_gameplay import (
    BridgeClient,
    _decode_hex_frame,
    _ensure_rust_bins,
    _run_bridge_gameplay,
    summarize_group,
)
from generalist.model import (
    SinglePassQwenDecisionModel,
    collate_decision_batch,
    compute_decision_loss,
    sync_device,
)


def _parse_float_schedule(raw: str, rounds: int) -> list[float]:
    vals = [float(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals:
        return [0.0] * rounds
    if len(vals) < rounds:
        vals.extend([vals[-1]] * (rounds - len(vals)))
    return vals[:rounds]


def _parse_round_difficulties(raw: str, rounds: int) -> list[list[int]]:
    """Parse per-round difficulty specs such as '3,3,3,3:3:3:2:1,3:3:3:2:1'."""
    specs = [tok.strip() for tok in raw.split(",") if tok.strip()]
    if not specs:
        specs = ["3"]
    out: list[list[int]] = []
    for idx in range(rounds):
        spec = specs[min(idx, len(specs) - 1)]
        diffs = [int(d.strip()) for d in spec.split(":") if d.strip()]
        for d in diffs:
            if d not in (1, 2, 3):
                raise ValueError(f"invalid difficulty {d} in {raw!r}")
        out.append(diffs)
    return out


def mine_episode_indices(
    *,
    dead: bool,
    qwen_actions: list[int],
    teacher_costs: list[np.ndarray],
    sample_stride: int = 6,
    death_window: int = 60,
    lethal_threshold: float = 3000.0,
) -> list[int]:
    """Select high-value frame indices from one DAgger episode (strided + death window + lethal errors)."""
    n = len(qwen_actions)
    if n == 0:
        return []
    chosen: set[int] = set()
    stride = max(1, int(sample_stride))
    for i in range(0, n, stride):
        chosen.add(i)
    if dead and death_window > 0:
        start = max(0, n - int(death_window))
        for i in range(start, n):
            chosen.add(i)
    for i, (qa, costs) in enumerate(zip(qwen_actions, teacher_costs)):
        if len(costs) == 9 and float(costs[qa]) >= lethal_threshold and float(np.min(costs)) < lethal_threshold:
            chosen.add(i)
    return sorted(chosen)


@torch.no_grad()
def collect_dagger_round(
    model: SinglePassQwenDecisionModel,
    processor: Any,
    vlm_bridge: Path,
    *,
    episodes: list[tuple[int, int]],
    input_mode: str,
    upscale: int,
    frame_stack: int,
    frame_gap: int,
    max_frames: int,
    eval_batch_size: int,
    beta: float,
    sample_stride: int,
    death_window: int,
    seed: int,
) -> tuple[dict[str, list], dict[str, Any]]:
    """Run batched live episodes with inline Exact Lookahead oracle and mine recovery states."""
    model.eval()
    device = next(model.backbone.parameters()).device
    uses_pixels = mode_uses_pixels(input_mode)
    uses_state = mode_uses_state(input_mode)
    inc_pvel = mode_includes_player_velocity(input_mode)
    ring_cap = (frame_stack - 1) * frame_gap + 1
    rng = random.Random(seed)

    use_vit_cache = uses_pixels and model._inner_multimodal_model() is not None
    mm_out_cls = None
    img_pad_tok: str | None = None
    img_pad_id: int | None = None
    n_pad_per_img = 0
    single_grid_thw: torch.Tensor | None = None
    dummy_imgs = None
    if use_vit_cache:
        from transformers.modeling_outputs import BaseModelOutputWithPooling

        mm_out_cls = BaseModelOutputWithPooling
        dummy_imgs = frames_to_pil_rgb(
            np.zeros((frame_stack, FRAME_SIDE, FRAME_SIDE), dtype=np.uint8), upscale=upscale
        )
        dummy_state = (
            format_tier3_state(
                {"d": 3, "spd": 1.0, "p": [64, 64, 0, 0, 3], "e": [], "r": []},
                include_player_velocity=inc_pvel,
            )
            if uses_state
            else None
        )
        dummy_prompt = processor.apply_chat_template(
            build_decision_messages(dummy_imgs, state_text=dummy_state, input_mode=input_mode),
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
        pil_list = [frames_to_pil_rgb(f[None, ...], upscale=upscale)[0] for f in frames_list]
        enc_in = processor.image_processor(images=pil_list, return_tensors="pt")
        embs = model.encode_image_features(
            enc_in["pixel_values"].to(device),
            enc_in["image_grid_thw"].to(device),
        )
        return list(embs)

    n_workers = max(1, min(int(eval_batch_size), len(episodes)))
    clients = [BridgeClient(vlm_bridge) for _ in range(n_workers)]

    mined_frames: list[np.ndarray | None] = []
    mined_actions: list[int] = []
    mined_costs: list[np.ndarray] = []
    mined_states: list[dict[str, Any] | None] = []
    ep_alive: list[int] = []
    lethal_mistakes_total = 0
    total_frames_run = 0

    def _init_slot(client: BridgeClient, diff: int, ep_seed: int) -> dict[str, Any]:
        resp = client.send(
            {
                "cmd": "reset",
                "seed": ep_seed,
                "difficulty": diff,
                "patterns": True,
                "powerups": False,
                "query_exact": True,
            }
        )
        slot: dict[str, Any] = {
            "client": client,
            "diff": diff,
            "seed": ep_seed,
            "resp": resp,
            "ring": deque(maxlen=ring_cap),
            "emb_ring": deque(maxlen=ring_cap),
            "needs_encode": False,
            "traj_frames": [],
            "traj_states": [],
            "traj_teacher_act": [],
            "traj_teacher_costs": [],
            "traj_qwen_act": [],
        }
        if uses_pixels:
            slot["ring"].append(_decode_hex_frame(resp["frame_hex"]))
            if use_vit_cache:
                slot["needs_encode"] = True
        return slot

    try:
        q_idx = 0
        active: list[dict[str, Any]] = []
        for client in clients:
            if q_idx < len(episodes):
                d, s = episodes[q_idx]
                q_idx += 1
                active.append(_init_slot(client, d, s))

        while active:
            if use_vit_cache:
                to_enc = [s for s in active if s["needs_encode"]]
                if to_enc:
                    new_embs = _encode_frames_batch([s["ring"][-1] for s in to_enc])
                    for s, emb in zip(to_enc, new_embs):
                        s["emb_ring"].append(emb)
                        s["needs_encode"] = False

            if not uses_pixels:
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
                tok_in = processor(text=prompts, padding=True, return_tensors="pt")
                moved = {k: v.to(device) if torch.is_tensor(v) else v for k, v in tok_in.items()}
                probs = model.predict_probs(**moved)
            elif use_vit_cache and mm_out_cls is not None and single_grid_thw is not None:
                assert img_pad_tok is not None and img_pad_id is not None and dummy_imgs is not None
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
                probs = model.predict_probs(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    mm_token_type_ids=mm_types,
                    image_grid_thw=grid_thw,
                    mm_encoder_outputs={"image": mm_out_cls(pooler_output=tuple(stacked_embs))},
                )
            else:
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
                tok_in = processor(text=prompts, images=all_imgs, padding=True, return_tensors="pt")
                moved = {k: v.to(device) if torch.is_tensor(v) else v for k, v in tok_in.items()}
                probs = model.predict_probs(**moved)

            sync_device(device)
            qwen_actions = [int(a) for a in probs.argmax(dim=-1).cpu().tolist()]

            next_active: list[dict[str, Any]] = []
            for s, qa in zip(active, qwen_actions):
                resp = s["resp"]
                t_act = resp.get("teacher_action")
                t_costs = resp.get("teacher_costs")
                if t_act is not None and t_costs is not None:
                    costs_arr = np.asarray(t_costs, dtype=np.float32)
                    if uses_pixels:
                        ring = s["ring"]
                        idxs = [max(0, len(ring) - 1 - k * frame_gap) for k in range(frame_stack - 1, -1, -1)]
                        stack = np.stack([ring[i] for i in idxs], axis=0)
                    else:
                        stack = None
                    s["traj_frames"].append(stack)
                    s["traj_states"].append(resp["state"] if uses_state else None)
                    s["traj_teacher_act"].append(int(t_act))
                    s["traj_teacher_costs"].append(costs_arr)
                    s["traj_qwen_act"].append(qa)
                    if float(costs_arr[qa]) >= 3000.0 and float(np.min(costs_arr)) < 3000.0:
                        lethal_mistakes_total += 1
                    exec_act = int(t_act) if (beta > 0.0 and rng.random() < beta) else qa
                else:
                    exec_act = qa

                next_resp = s["client"].send(
                    {"cmd": "step", "action": exec_act, "repeat": 1, "query_exact": True}
                )
                s["resp"] = next_resp
                total_frames_run += 1
                dead = bool(next_resp["dead"])
                finished = dead or (max_frames > 0 and int(next_resp["alive_frames"]) >= max_frames)
                if not finished:
                    if uses_pixels:
                        s["ring"].append(_decode_hex_frame(next_resp["frame_hex"]))
                        if use_vit_cache:
                            s["needs_encode"] = True
                    next_active.append(s)
                else:
                    ep_alive.append(int(next_resp["alive_frames"]))
                    chosen = mine_episode_indices(
                        dead=dead,
                        qwen_actions=s["traj_qwen_act"],
                        teacher_costs=s["traj_teacher_costs"],
                        sample_stride=sample_stride,
                        death_window=death_window,
                    )
                    for idx in chosen:
                        mined_frames.append(s["traj_frames"][idx])
                        mined_actions.append(s["traj_teacher_act"][idx])
                        mined_costs.append(s["traj_teacher_costs"][idx])
                        mined_states.append(s["traj_states"][idx])
                    if q_idx < len(episodes):
                        d, ep_s = episodes[q_idx]
                        q_idx += 1
                        next_active.append(_init_slot(s["client"], d, ep_s))
            active = next_active
    finally:
        for client in clients:
            client.close()

    stats = {
        "episodes": len(ep_alive),
        "total_frames_run": total_frames_run,
        "rollout_mean_frames": float(np.mean(ep_alive)) if ep_alive else 0.0,
        "rollout_median_frames": float(np.median(ep_alive)) if ep_alive else 0.0,
        "mined_samples": len(mined_actions),
        "mined_active_frac": (
            float(np.mean([a != 0 for a in mined_actions])) if mined_actions else 0.0
        ),
        "lethal_mistakes_seen": lethal_mistakes_total,
    }
    mined = {
        "frames": mined_frames,
        "actions": mined_actions,
        "costs": mined_costs,
        "states": mined_states,
    }
    return mined, stats


def _save_buffer(path: Path, buf: dict[str, list], uses_pixels: bool) -> None:
    tmp = path.with_name(path.stem + ".tmp.npz")
    payload: dict[str, Any] = {
        "actions": np.asarray(buf["actions"], dtype=np.int64),
        "costs": (
            np.asarray(buf["costs"], dtype=np.float32)
            if buf["costs"]
            else np.empty((0, 9), dtype=np.float32)
        ),
    }
    if uses_pixels and buf["frames"]:
        payload["frames"] = np.stack(buf["frames"], axis=0).astype(np.uint8)
    np.savez_compressed(tmp, **payload)
    tmp.replace(path)


def _load_buffer(path: Path, uses_pixels: bool) -> dict[str, list]:
    data = np.load(path)
    actions = data["actions"].tolist()
    costs = [row.copy() for row in data["costs"]]
    if uses_pixels and "frames" in data:
        frames: list[np.ndarray | None] = [row.copy() for row in data["frames"]]
    else:
        frames = [None] * len(actions)
    states: list[dict[str, Any] | None] = [None] * len(actions)
    return {"frames": frames, "actions": actions, "costs": costs, "states": states}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--init-adapter", type=Path, required=True)
    parser.add_argument("--bc-dir", type=Path, required=True, help="Stage 1 BC dataset directory for replay mixing.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--splits", type=Path, default=Path("splits.json"))
    parser.add_argument("--input-mode", choices=INPUT_MODES, default=None)
    parser.add_argument("--upscale", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1907)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--episodes-per-round", type=int, default=40)
    parser.add_argument("--round-difficulties", default="3,3,3,3:3:3:2:1,3:3:3:2:1")
    parser.add_argument("--beta-schedule", default="0.20,0.10,0.0,0.0,0.0")
    parser.add_argument("--rollout-batch-size", type=int, default=32)
    parser.add_argument("--rollout-max-frames", type=int, default=2500)
    parser.add_argument("--sample-stride", type=int, default=6)
    parser.add_argument("--death-window", type=int, default=60)
    parser.add_argument("--max-buffer-samples", type=int, default=60000)
    parser.add_argument("--bc-mix-ratio", type=float, default=0.35)
    parser.add_argument("--epochs-per-round", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min-lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--cost-kl-weight", type=float, default=0.5)
    parser.add_argument("--cost-temp", type=float, default=5.0)
    parser.add_argument("--val-live-difficulties", default="3")
    parser.add_argument("--val-live-max-frames", type=int, default=2000)
    parser.add_argument("--val-live-batch-size", type=int, default=16)
    parser.add_argument("--max-runtime-sec", type=float, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    torch.set_num_threads(max(1, args.threads))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    meta_path = args.init_adapter / "decision_meta.json"
    init_meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    input_mode = args.input_mode or init_meta.get("input_mode", "pixels")
    upscale = int(args.upscale if args.upscale is not None else init_meta.get("upscale", 3))
    frame_stack = int(init_meta.get("frame_stack", 3))
    lora_preset = init_meta.get("lora_preset", "full_multimodal")
    uses_pixels = mode_uses_pixels(input_mode)

    splits = json.loads(args.splits.read_text())
    train_seeds = [int(s) for s in splits["shared_train_seeds"]]
    val_seeds = [int(s) for s in splits["shared_val_seeds"]]
    test_seeds = set(int(s) for s in splits["shared_test_seeds"])
    assert not (set(train_seeds) & test_seeds), "train_seeds overlap shared_test_seeds"
    assert not (set(val_seeds) & test_seeds), "val_seeds overlap shared_test_seeds"
    val_diffs = [int(d.strip()) for d in args.val_live_difficulties.split(",") if d.strip()]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    buf_path = out_dir / "dagger_buffer.npz"
    state_path = out_dir / "dagger_state.json"
    last_adapter_dir = out_dir / "last_adapter"

    start_round = 0
    best_score = (-1.0, -1.0)
    best_round = 0
    history: list[dict[str, Any]] = []
    buf: dict[str, list] = {"frames": [], "actions": [], "costs": [], "states": []}

    adapter_to_load = args.init_adapter
    if args.resume and state_path.exists() and last_adapter_dir.exists():
        st = json.loads(state_path.read_text())
        start_round = int(st["next_round"])
        best_score = tuple(st["best_score"])
        best_round = int(st["best_round"])
        history = list(st.get("history", []))
        adapter_to_load = last_adapter_dir
        if buf_path.exists():
            buf = _load_buffer(buf_path, uses_pixels=uses_pixels)
        print(
            f"resumed DAgger from round {start_round + 1}/{args.rounds} "
            f"(buffer={len(buf['actions'])}, best_round={best_round}, best_live={best_score[0]:.1f})",
            flush=True,
        )

    dtype = torch.bfloat16 if args.bf16 else None
    device_map = None if (torch.cuda.device_count() <= 1) else "auto"
    model, processor = SinglePassQwenDecisionModel.from_pretrained(
        args.model_id,
        adapter_dir=adapter_to_load,
        dtype=dtype,
        device_map=device_map,
        apply_lora=False,
        adapter_trainable=True,
    )
    if args.gradient_checkpointing:
        model.enable_gradient_checkpointing()
    device = next(model.backbone.parameters()).device
    trainable, total = model.parameter_counts()
    print(
        f"DAgger loaded {args.model_id} from {adapter_to_load} [mode={input_mode}, upscale={upscale}]: "
        f"trainable={trainable:,} / total={total:,}",
        flush=True,
    )

    bc_ds = FrameStackDataset(
        args.bc_dir,
        frame_stack=frame_stack,
        seed=args.seed,
        augment="d4",
        input_mode=input_mode,
    )
    _, vlm_bridge = _ensure_rust_bins(args.threads)

    betas = _parse_float_schedule(args.beta_schedule, args.rounds)
    round_diffs = _parse_round_difficulties(args.round_difficulties, args.rounds)
    started = time.time()

    def _eval_live(tag_seed: int) -> dict[str, Any]:
        rows = _run_bridge_gameplay(
            vlm_bridge,
            policy="qwen_lora",
            seeds=val_seeds,
            difficulties=val_diffs,
            max_frames=args.val_live_max_frames if args.val_live_max_frames > 0 else None,
            patterns=True,
            powerups=False,
            frame_stack=frame_stack,
            frame_gap=2,
            upscale=upscale,
            master_seed=tag_seed,
            input_mode=input_mode,
            eval_batch_size=args.val_live_batch_size,
            model=model,
            processor=processor,
        )
        summary = summarize_group(rows, args.val_live_max_frames if args.val_live_max_frames > 0 else None)
        summary["by_difficulty"] = {
            f"D{d}": summarize_group(
                [r for r in rows if int(r["difficulty"]) == d],
                args.val_live_max_frames if args.val_live_max_frames > 0 else None,
            )
            for d in val_diffs
        }
        return summary

    if start_round == 0:
        r0 = _eval_live(args.seed)
        best_score = (float(r0["mean_frames"]), float(r0["median_frames"]))
        best_round = 0
        model.save_adapter(
            out_dir,
            extra_meta={
                "seed": args.seed,
                "stage": "dagger",
                "best_round": 0,
                "best_val_live_mean_frames": float(r0["mean_frames"]),
                "best_val_live_median_frames": float(r0["median_frames"]),
                "upscale": upscale,
                "frame_stack": frame_stack,
                "input_mode": input_mode,
                "lora_preset": lora_preset,
                "selection_metric": "val_live_mean_frames",
            },
        )
        history.append({"round": 0, "val_live": r0})
        print(
            f"round 0 (Stage 1 baseline): live_mean={r0['mean_frames']:.1f} "
            f"live_med={r0['median_frames']:.1f} capped={r0['capped']}/{r0['games']}",
            flush=True,
        )

    criterion = nn.CrossEntropyLoss()
    trainable_params = [p for p in model.backbone.parameters() if p.requires_grad]

    def collate_fn(items: list[dict]):
        return collate_decision_batch(
            items, processor, upscale=upscale, input_mode=input_mode, return_costs=True
        )

    for rnd in range(start_round, args.rounds):
        r_start = time.time()
        beta = betas[rnd]
        diff_pool = round_diffs[rnd]
        rng_ep = random.Random(args.seed + 1009 * (rnd + 1))
        shuffled_seeds = list(train_seeds)
        rng_ep.shuffle(shuffled_seeds)
        episodes: list[tuple[int, int]] = []
        for i in range(args.episodes_per_round):
            d = diff_pool[i % len(diff_pool)]
            s = shuffled_seeds[i % len(shuffled_seeds)]
            episodes.append((d, s))

        mined, collect_stats = collect_dagger_round(
            model,
            processor,
            vlm_bridge,
            episodes=episodes,
            input_mode=input_mode,
            upscale=upscale,
            frame_stack=frame_stack,
            frame_gap=2,
            max_frames=args.rollout_max_frames,
            eval_batch_size=args.rollout_batch_size,
            beta=beta,
            sample_stride=args.sample_stride,
            death_window=args.death_window,
            seed=args.seed + rnd + 1,
        )
        buf["frames"].extend(mined["frames"])
        buf["actions"].extend(mined["actions"])
        buf["costs"].extend(mined["costs"])
        buf["states"].extend(mined["states"])
        if len(buf["actions"]) > args.max_buffer_samples:
            drop = len(buf["actions"]) - args.max_buffer_samples
            for key in ("frames", "actions", "costs", "states"):
                del buf[key][:drop]

        print(
            f"round {rnd + 1}/{args.rounds} collected: ep_mean={collect_stats['rollout_mean_frames']:.1f}, "
            f"mined={collect_stats['mined_samples']} (active={100*collect_stats['mined_active_frac']:.1f}%), "
            f"lethal_err={collect_stats['lethal_mistakes_seen']}, buffer={len(buf['actions'])} "
            f"({time.time() - r_start:.1f}s)",
            flush=True,
        )

        dagger_ds = InMemoryDecisionDataset(
            buf["frames"],
            buf["actions"],
            teacher_costs=buf["costs"],
            states=buf["states"],
            input_mode=input_mode,
            augment="d4",
            seed=args.seed + 31 * (rnd + 1),
        )
        if args.bc_mix_ratio > 0.0 and len(bc_ds) > 0:
            bc_count = min(
                len(bc_ds),
                max(1, int(round(len(dagger_ds) * args.bc_mix_ratio / max(1e-6, 1.0 - args.bc_mix_ratio)))),
            )
            rng_bc = np.random.default_rng(args.seed + 97 * (rnd + 1))
            sub_bc = FrameStackDataset.__new__(FrameStackDataset)
            sub_bc.__dict__.update(bc_ds.__dict__)
            sub_bc.rng = np.random.default_rng(args.seed + 131 * (rnd + 1))
            sub_bc.indices = np.sort(rng_bc.choice(bc_ds.indices, size=bc_count, replace=False))
            train_mix: Any = ConcatDataset([dagger_ds, sub_bc])
        else:
            train_mix = dagger_ds

        # Decay learning rate smoothly across DAgger rounds.
        frac = rnd / max(1, args.rounds - 1)
        round_lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * frac))
        optimizer = torch.optim.AdamW(trainable_params, lr=round_lr, weight_decay=args.weight_decay)

        gen = torch.Generator().manual_seed(args.seed + 17 * (rnd + 1))
        loader = DataLoader(
            train_mix,
            batch_size=args.batch_size,
            shuffle=True,
            generator=gen,
            collate_fn=collate_fn,
            pin_memory=(device.type == "cuda"),
        )
        steps_per_ep = max(1, math.ceil(len(loader) / max(1, args.grad_accum)))
        total_steps = steps_per_ep * args.epochs_per_round
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, total_steps), eta_min=args.min_lr * 0.5
        )

        ep_losses: list[float] = []
        for ep in range(args.epochs_per_round):
            model.train()
            optimizer.zero_grad()
            run_loss = 0.0
            seen = 0
            for step_idx, (inputs, labels, costs) in enumerate(loader):
                moved = {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}
                labels_dev = labels.to(device)
                logits = model(**moved).float()
                loss = compute_decision_loss(
                    logits,
                    labels_dev,
                    criterion=criterion,
                    teacher_costs=costs,
                    cost_kl_weight=args.cost_kl_weight,
                    cost_temp=args.cost_temp,
                )
                (loss / max(1, args.grad_accum)).backward()
                bs = int(labels.shape[0])
                run_loss += float(loss.item()) * bs
                seen += bs
                if (step_idx + 1) % args.grad_accum == 0 or (step_idx + 1) == len(loader):
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
            ep_losses.append(run_loss / max(seen, 1))
            print(
                f"  round {rnd + 1} ep {ep + 1}/{args.epochs_per_round}: "
                f"loss={ep_losses[-1]:.4f} seen={seen} ({time.time() - started:.1f}s)",
                flush=True,
            )

        val_live = _eval_live(args.seed + 500 + rnd)
        score = (float(val_live["mean_frames"]), float(val_live["median_frames"]))
        is_best = score > best_score
        if is_best:
            best_score = score
            best_round = rnd + 1
            model.save_adapter(
                out_dir,
                extra_meta={
                    "seed": args.seed,
                    "stage": "dagger",
                    "best_round": best_round,
                    "best_val_live_mean_frames": float(val_live["mean_frames"]),
                    "best_val_live_median_frames": float(val_live["median_frames"]),
                    "upscale": upscale,
                    "frame_stack": frame_stack,
                    "input_mode": input_mode,
                    "lora_preset": lora_preset,
                    "cost_kl_weight": float(args.cost_kl_weight),
                    "cost_temp": float(args.cost_temp),
                    "selection_metric": "val_live_mean_frames",
                },
            )
        model.save_adapter(
            last_adapter_dir,
            extra_meta={
                "seed": args.seed,
                "stage": "dagger",
                "round": rnd + 1,
                "best_round": best_round,
                "upscale": upscale,
                "frame_stack": frame_stack,
                "input_mode": input_mode,
                "lora_preset": lora_preset,
            },
        )
        _save_buffer(buf_path, buf, uses_pixels=uses_pixels)

        row = {
            "round": rnd + 1,
            "beta": float(beta),
            "difficulties": diff_pool,
            "lr": float(round_lr),
            "buffer_size": len(buf["actions"]),
            "train_mix_size": len(train_mix),
            "train_losses": ep_losses,
            "collect": collect_stats,
            "val_live": val_live,
            "is_best": is_best,
            "elapsed_sec": round(time.time() - r_start, 2),
        }
        history.append(row)
        state_payload = {
            "model_id": args.model_id,
            "input_mode": input_mode,
            "upscale": upscale,
            "next_round": rnd + 1,
            "best_round": best_round,
            "best_score": list(best_score),
            "elapsed_total_sec": round(time.time() - started, 2),
            "history": history,
        }
        state_path.write_text(json.dumps(state_payload, indent=2) + "\n")
        (out_dir / "dagger_history.json").write_text(json.dumps(state_payload, indent=2) + "\n")
        print(
            f"round {rnd + 1}/{args.rounds} done: live_mean={val_live['mean_frames']:.1f} "
            f"live_med={val_live['median_frames']:.1f} capped={val_live['capped']}/{val_live['games']} "
            f"{'[NEW BEST]' if is_best else ''} ({time.time() - r_start:.1f}s)",
            flush=True,
        )

        r_elapsed = time.time() - r_start
        if (
            args.max_runtime_sec is not None
            and (rnd + 1) < args.rounds
            and (time.time() - started + r_elapsed * 1.2) > args.max_runtime_sec
        ):
            print(
                f"stopping cleanly before deadline after round {rnd + 1}/{args.rounds}",
                flush=True,
            )
            break


if __name__ == "__main__":
    main()
