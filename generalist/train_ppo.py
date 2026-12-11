"""Stage 3 KL-anchored PPO on live Dodge rollouts, initialized from Stage 2 DAgger."""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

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
    sync_device,
)


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    last_values: np.ndarray,
    *,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Generalized Advantage Estimation over `[T, N]` rollout arrays."""
    steps, n_envs = rewards.shape
    advantages = np.zeros((steps, n_envs), dtype=np.float32)
    last_adv = np.zeros((n_envs,), dtype=np.float32)
    for t in range(steps - 1, -1, -1):
        non_terminal = 1.0 - dones[t]
        next_val = last_values if t == steps - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_val * non_terminal - values[t]
        last_adv = delta + gamma * gae_lambda * non_terminal * last_adv
        advantages[t] = last_adv
    returns = advantages + values
    return advantages, returns


def _save_default_adapter(
    model: SinglePassQwenDecisionModel,
    out_dir: Path,
    extra_meta: dict[str, Any],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        model.backbone.save_pretrained(out_dir, selected_adapters=["default"])
    except TypeError:
        model.backbone.save_pretrained(out_dir)
    trainable, total = model.parameter_counts()
    meta: dict[str, Any] = {
        "model_id": model.model_id,
        "action_letters": model.letters,
        "action_token_ids": model.action_token_ids,
        "trainable_params": trainable,
        "total_params": total,
    }
    meta.update(extra_meta)
    (out_dir / "decision_meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def _infer_hidden_dim(model: SinglePassQwenDecisionModel) -> int:
    head = model.backbone.get_output_embeddings()
    if head is not None and hasattr(head, "weight"):
        return int(head.weight.shape[1])
    cfg = getattr(model.backbone, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg)
    for attr in ("hidden_size", "n_embd"):
        if hasattr(text_cfg, attr):
            return int(getattr(text_cfg, attr))
    raise RuntimeError("Could not infer hidden dimension for PPO value head")


def _parse_difficulty_pool(raw: str) -> list[int]:
    vals = [int(x.strip()) for x in raw.split(":") if x.strip()]
    if not vals:
        vals = [3]
    for d in vals:
        if d not in (1, 2, 3):
            raise ValueError(f"invalid difficulty {d} in {raw!r}")
    return vals


class VecBridgeRolloutRunner:
    """Persistent parallel Dodge environments for on-policy PPO rollouts."""

    def __init__(
        self,
        vlm_bridge: Path,
        *,
        num_envs: int,
        train_seeds: list[int],
        diff_pool: list[int],
        input_mode: str,
        frame_stack: int,
        frame_gap: int,
        train_max_frames: int,
        seed: int,
    ) -> None:
        self.clients = [BridgeClient(vlm_bridge) for _ in range(num_envs)]
        self.num_envs = num_envs
        self.train_seeds = list(train_seeds)
        self.diff_pool = list(diff_pool)
        self.input_mode = input_mode
        self.uses_pixels = mode_uses_pixels(input_mode)
        self.uses_state = mode_uses_state(input_mode)
        self.frame_stack = frame_stack
        self.frame_gap = frame_gap
        self.ring_cap = (frame_stack - 1) * frame_gap + 1
        self.train_max_frames = train_max_frames
        self.rng = random.Random(seed)
        self.slots: list[dict[str, Any]] = [self._reset_slot(c) for c in self.clients]

    def _reset_slot(self, client: BridgeClient) -> dict[str, Any]:
        ep_seed = self.rng.choice(self.train_seeds)
        diff = self.rng.choice(self.diff_pool)
        resp = client.send(
            {
                "cmd": "reset",
                "seed": ep_seed,
                "difficulty": diff,
                "patterns": True,
                "powerups": False,
                "query_exact": False,
            }
        )
        slot: dict[str, Any] = {
            "client": client,
            "diff": diff,
            "seed": ep_seed,
            "resp": resp,
            "ring": deque(maxlen=self.ring_cap),
            "emb_ring": deque(maxlen=self.ring_cap),
            "needs_encode": False,
        }
        if self.uses_pixels:
            slot["ring"].append(_decode_hex_frame(resp["frame_hex"]))
            slot["needs_encode"] = True
        return slot

    def invalidate_emb_cache(self) -> None:
        """Clear cached ViT embeddings after adapter weights change."""
        for s in self.slots:
            s["emb_ring"].clear()
            s["needs_encode"] = self.uses_pixels

    def current_stacks(self) -> tuple[list[np.ndarray | None], list[dict[str, Any] | None]]:
        frames_out: list[np.ndarray | None] = []
        states_out: list[dict[str, Any] | None] = []
        for s in self.slots:
            if self.uses_pixels:
                ring = s["ring"]
                idxs = [max(0, len(ring) - 1 - k * self.frame_gap) for k in range(self.frame_stack - 1, -1, -1)]
                frames_out.append(np.stack([ring[i] for i in idxs], axis=0))
            else:
                frames_out.append(None)
            states_out.append(s["resp"]["state"] if self.uses_state else None)
        return frames_out, states_out

    def step_all(
        self,
        actions: list[int],
        *,
        alive_reward: float,
        death_penalty: float,
    ) -> tuple[np.ndarray, np.ndarray, list[int]]:
        rewards = np.zeros((self.num_envs,), dtype=np.float32)
        dones = np.zeros((self.num_envs,), dtype=np.float32)
        completed_lengths: list[int] = []
        for i, (s, act) in enumerate(zip(self.slots, actions)):
            resp = s["client"].send({"cmd": "step", "action": int(act), "repeat": 1, "query_exact": False})
            s["resp"] = resp
            dead = bool(resp["dead"])
            capped = (not dead) and self.train_max_frames > 0 and int(resp["alive_frames"]) >= self.train_max_frames
            if dead:
                rewards[i] = -float(death_penalty)
                dones[i] = 1.0
                completed_lengths.append(int(resp["alive_frames"]))
                self.slots[i] = self._reset_slot(s["client"])
            elif capped:
                rewards[i] = float(alive_reward)
                dones[i] = 1.0
                completed_lengths.append(int(resp["alive_frames"]))
                self.slots[i] = self._reset_slot(s["client"])
            else:
                rewards[i] = float(alive_reward)
                dones[i] = 0.0
                if self.uses_pixels:
                    s["ring"].append(_decode_hex_frame(resp["frame_hex"]))
                    s["needs_encode"] = True
        return rewards, dones, completed_lengths

    def close(self) -> None:
        for c in self.clients:
            c.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--init-adapter", type=Path, required=True, help="Stage 2 DAgger adapter (also used as frozen KL anchor).")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--splits", type=Path, default=Path("splits.json"))
    parser.add_argument("--input-mode", choices=INPUT_MODES, default=None)
    parser.add_argument("--upscale", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1907)
    parser.add_argument("--updates", type=int, default=50)
    parser.add_argument("--value-warmup-updates", type=int, default=2)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--steps-per-env", type=int, default=128)
    parser.add_argument("--train-difficulties", default="3:3:3:2:1")
    parser.add_argument("--train-max-frames", type=int, default=3000)
    parser.add_argument("--alive-reward", type=float, default=0.02)
    parser.add_argument("--death-penalty", type=float, default=5.0)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--ppo-epochs", type=int, default=2)
    parser.add_argument("--minibatch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--ref-batch-size", type=int, default=32)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--kl-coef", type=float, default=0.05)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--value-lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--val-live-difficulties", default="3")
    parser.add_argument("--val-live-max-frames", type=int, default=2500)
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
    uses_state = mode_uses_state(input_mode)
    inc_pvel = mode_includes_player_velocity(input_mode)

    splits = json.loads(args.splits.read_text())
    train_seeds = [int(s) for s in splits["shared_train_seeds"]]
    val_seeds = [int(s) for s in splits["shared_val_seeds"]]
    test_seeds = set(int(s) for s in splits["shared_test_seeds"])
    assert not (set(train_seeds) & test_seeds), "train_seeds overlap shared_test_seeds"
    assert not (set(val_seeds) & test_seeds), "val_seeds overlap shared_test_seeds"
    train_diff_pool = _parse_difficulty_pool(args.train_difficulties)
    val_diffs = [int(d.strip()) for d in args.val_live_difficulties.split(",") if d.strip()]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    last_adapter_dir = out_dir / "last_adapter"
    ckpt_path = out_dir / "ppo_state.pt"

    start_update = 0
    best_score = (-1.0, -1.0)
    best_update = 0
    history: list[dict[str, Any]] = []
    adapter_to_load = args.init_adapter
    resumed_ckpt = None
    if args.resume and ckpt_path.exists() and last_adapter_dir.exists():
        resumed_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        start_update = int(resumed_ckpt["next_update"])
        best_score = tuple(resumed_ckpt["best_score"])
        best_update = int(resumed_ckpt["best_update"])
        history = list(resumed_ckpt.get("history", []))
        adapter_to_load = last_adapter_dir
        print(
            f"resumed PPO from update {start_update + 1}/{args.updates} "
            f"(best_update={best_update}, best_live={best_score[0]:.1f})",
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
    # Load frozen Stage 2 DAgger adapter as second PEFT adapter on the same backbone for exact KL anchoring.
    model.backbone.load_adapter(str(args.init_adapter), adapter_name="ref", is_trainable=False)
    model.backbone.set_adapter("default")
    if args.gradient_checkpointing:
        model.enable_gradient_checkpointing()
    device = next(model.backbone.parameters()).device

    hidden_dim = _infer_hidden_dim(model)
    value_head = nn.Linear(hidden_dim, 1).to(device=device, dtype=torch.float32)
    nn.init.orthogonal_(value_head.weight, gain=0.1)
    nn.init.zeros_(value_head.bias)

    actor_params = [p for n, p in model.backbone.named_parameters() if p.requires_grad and ".default." in n]
    if not actor_params:
        actor_params = [p for p in model.backbone.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": actor_params, "lr": args.lr, "weight_decay": args.weight_decay},
            {"params": list(value_head.parameters()), "lr": args.value_lr, "weight_decay": 0.0},
        ]
    )

    if resumed_ckpt is not None:
        value_head.load_state_dict(resumed_ckpt["value_head"])
        optimizer.load_state_dict(resumed_ckpt["optimizer"])

    trainable, total = model.parameter_counts()
    print(
        f"PPO loaded {args.model_id} [mode={input_mode}, upscale={upscale}, hidden={hidden_dim}]: "
        f"actor_trainable={trainable:,} / total={total:,}",
        flush=True,
    )

    _, vlm_bridge = _ensure_rust_bins(args.threads)

    # Precompute static ViT prompt template for fast cached rollout stepping.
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

    @torch.no_grad()
    def _rollout_forward(runner: VecBridgeRolloutRunner) -> tuple[torch.Tensor, torch.Tensor]:
        model.eval()
        if use_vit_cache and mm_out_cls is not None and single_grid_thw is not None:
            assert img_pad_tok is not None and img_pad_id is not None and dummy_imgs is not None
            # Encode any missing frames in each slot's ring buffer.
            frames_to_encode: list[np.ndarray] = []
            slot_counts: list[tuple[dict[str, Any], int]] = []
            for s in runner.slots:
                if not s["emb_ring"]:
                    missing = list(s["ring"])
                elif s["needs_encode"]:
                    missing = [s["ring"][-1]]
                else:
                    missing = []
                if missing:
                    frames_to_encode.extend(missing)
                    slot_counts.append((s, len(missing)))
            if frames_to_encode:
                pil_list = [frames_to_pil_rgb(f[None, ...], upscale=upscale)[0] for f in frames_to_encode]
                enc_in = processor.image_processor(images=pil_list, return_tensors="pt")
                embs = list(
                    model.encode_image_features(
                        enc_in["pixel_values"].to(device),
                        enc_in["image_grid_thw"].to(device),
                    )
                )
                pos = 0
                for s, cnt in slot_counts:
                    for e in embs[pos : pos + cnt]:
                        s["emb_ring"].append(e)
                    s["needs_encode"] = False
                    pos += cnt

            prompts = []
            stacked_embs: list[torch.Tensor] = []
            for s in runner.slots:
                er = s["emb_ring"]
                idxs = [max(0, len(er) - 1 - k * runner.frame_gap) for k in range(frame_stack - 1, -1, -1)]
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
            grid_thw = single_grid_thw.repeat(len(runner.slots), 1)
            logits, hidden = model.forward_features(
                input_ids=input_ids,
                attention_mask=attn_mask,
                mm_token_type_ids=mm_types,
                image_grid_thw=grid_thw,
                mm_encoder_outputs={"image": mm_out_cls(pooler_output=tuple(stacked_embs))},
            )
        else:
            f_stacks, s_dicts = runner.current_stacks()
            items = [
                {
                    "frames": f,
                    "label": 0,
                    "state_text": (
                        format_tier3_state(st, include_player_velocity=inc_pvel)
                        if (uses_state and st is not None)
                        else None
                    ),
                }
                for f, st in zip(f_stacks, s_dicts)
            ]
            inputs, _ = collate_decision_batch(items, processor, upscale=upscale, input_mode=input_mode)
            moved = {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}
            logits, hidden = model.forward_features(**moved)
        assert hidden is not None, "backbone did not return final hidden state for PPO value head"
        values = value_head(hidden.float()).squeeze(-1)
        sync_device(device)
        return logits.float(), values

    def _eval_live(tag_seed: int) -> dict[str, Any]:
        model.backbone.set_adapter("default")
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

    runner = VecBridgeRolloutRunner(
        vlm_bridge,
        num_envs=args.num_envs,
        train_seeds=train_seeds,
        diff_pool=train_diff_pool,
        input_mode=input_mode,
        frame_stack=frame_stack,
        frame_gap=2,
        train_max_frames=args.train_max_frames,
        seed=args.seed,
    )
    started = time.time()

    try:
        if start_update == 0:
            r0 = _eval_live(args.seed)
            best_score = (float(r0["mean_frames"]), float(r0["median_frames"]))
            best_update = 0
            _save_default_adapter(
                model,
                out_dir,
                {
                    "seed": args.seed,
                    "stage": "ppo",
                    "best_update": 0,
                    "best_val_live_mean_frames": float(r0["mean_frames"]),
                    "best_val_live_median_frames": float(r0["median_frames"]),
                    "upscale": upscale,
                    "frame_stack": frame_stack,
                    "input_mode": input_mode,
                    "lora_preset": lora_preset,
                    "selection_metric": "val_live_mean_frames",
                },
            )
            history.append({"update": 0, "val_live": r0})
            print(
                f"update 0 (Stage 2 baseline): live_mean={r0['mean_frames']:.1f} "
                f"live_med={r0['median_frames']:.1f} capped={r0['capped']}/{r0['games']}",
                flush=True,
            )

        for upd in range(start_update, args.updates):
            u_start = time.time()
            model.backbone.set_adapter("default")
            runner.invalidate_emb_cache()

            steps = args.steps_per_env
            n_envs = args.num_envs
            obs_frames: list[np.ndarray | None] = []
            obs_states: list[dict[str, Any] | None] = []
            actions_arr = np.zeros((steps, n_envs), dtype=np.int64)
            logp_arr = np.zeros((steps, n_envs), dtype=np.float32)
            values_arr = np.zeros((steps, n_envs), dtype=np.float32)
            rewards_arr = np.zeros((steps, n_envs), dtype=np.float32)
            dones_arr = np.zeros((steps, n_envs), dtype=np.float32)
            completed_eps: list[int] = []

            for t in range(steps):
                f_stacks, s_dicts = runner.current_stacks()
                obs_frames.extend(f_stacks)
                obs_states.extend(s_dicts)
                logits, vals = _rollout_forward(runner)
                dist = torch.distributions.Categorical(logits=logits)
                act_t = dist.sample()
                logp_t = dist.log_prob(act_t)
                actions_np = act_t.cpu().numpy()
                actions_arr[t] = actions_np
                logp_arr[t] = logp_t.cpu().numpy()
                values_arr[t] = vals.cpu().numpy()

                rew, done, done_lens = runner.step_all(
                    actions_np.tolist(),
                    alive_reward=args.alive_reward,
                    death_penalty=args.death_penalty,
                )
                rewards_arr[t] = rew
                dones_arr[t] = done
                completed_eps.extend(done_lens)

            _, last_vals_t = _rollout_forward(runner)
            last_vals = last_vals_t.cpu().numpy()
            adv_arr, ret_arr = compute_gae(
                rewards_arr,
                values_arr,
                dones_arr,
                last_vals,
                gamma=args.gamma,
                gae_lambda=args.gae_lambda,
            )

            total_n = steps * n_envs
            flat_actions = torch.from_numpy(actions_arr.reshape(total_n))
            flat_old_logp = torch.from_numpy(logp_arr.reshape(total_n))
            flat_returns = torch.from_numpy(ret_arr.reshape(total_n))
            flat_adv = adv_arr.reshape(total_n)
            flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)
            flat_adv_t = torch.from_numpy(flat_adv.astype(np.float32))

            def _build_items(indices: list[int]) -> list[dict[str, Any]]:
                out = []
                for idx in indices:
                    st = obs_states[idx]
                    out.append(
                        {
                            "frames": obs_frames[idx],
                            "label": int(flat_actions[idx].item()),
                            "state_text": (
                                format_tier3_state(st, include_player_velocity=inc_pvel)
                                if (uses_state and st is not None)
                                else None
                            ),
                        }
                    )
                return out

            # Precompute exact frozen Stage 2 reference log-probs once per rollout batch.
            ref_log_probs_chunks: list[torch.Tensor] = []
            if args.kl_coef > 0.0:
                model.backbone.set_adapter("ref")
                model.eval()
                with torch.no_grad():
                    for start in range(0, total_n, args.ref_batch_size):
                        idxs = list(range(start, min(total_n, start + args.ref_batch_size)))
                        inputs, _ = collate_decision_batch(
                            _build_items(idxs), processor, upscale=upscale, input_mode=input_mode
                        )
                        moved = {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}
                        ref_logits = model(**moved).float()
                        ref_log_probs_chunks.append(F.log_softmax(ref_logits, dim=-1).cpu())
                flat_ref_logp = torch.cat(ref_log_probs_chunks, dim=0)
            else:
                flat_ref_logp = None

            model.backbone.set_adapter("default")
            value_only = upd < args.value_warmup_updates
            # Keep LoRA dropout disabled during PPO so old_logp and new_logp share an exact deterministic pass.
            model.eval()
            value_head.train()

            pg_losses: list[float] = []
            vf_losses: list[float] = []
            kl_vals: list[float] = []
            ent_vals: list[float] = []

            rng_mb = np.random.default_rng(args.seed + 7919 * (upd + 1))
            for _ in range(args.ppo_epochs):
                perm = rng_mb.permutation(total_n).tolist()
                optimizer.zero_grad()
                accum_count = 0
                for start in range(0, total_n, args.minibatch_size):
                    mb_idxs = perm[start : start + args.minibatch_size]
                    inputs, _ = collate_decision_batch(
                        _build_items(mb_idxs), processor, upscale=upscale, input_mode=input_mode
                    )
                    moved = {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}
                    mb_act = flat_actions[mb_idxs].to(device)
                    mb_old_logp = flat_old_logp[mb_idxs].to(device)
                    mb_adv = flat_adv_t[mb_idxs].to(device)
                    mb_ret = flat_returns[mb_idxs].to(device)

                    if value_only:
                        with torch.no_grad():
                            logits, hidden = model.forward_features(**moved)
                        assert hidden is not None
                        values = value_head(hidden.detach().float()).squeeze(-1)
                        vf_loss = F.mse_loss(values, mb_ret)
                        loss = vf_loss
                        pg_val = 0.0
                        kl_val = 0.0
                        ent_val = 0.0
                    else:
                        logits, hidden = model.forward_features(**moved)
                        assert hidden is not None
                        logits_f = logits.float()
                        log_probs = F.log_softmax(logits_f, dim=-1)
                        probs = log_probs.exp()
                        new_logp = log_probs.gather(-1, mb_act.unsqueeze(-1)).squeeze(-1)
                        ratio = (new_logp - mb_old_logp).exp()
                        surr1 = ratio * mb_adv
                        surr2 = ratio.clamp(1.0 - args.clip_eps, 1.0 + args.clip_eps) * mb_adv
                        pg_loss = -torch.min(surr1, surr2).mean()

                        values = value_head(hidden.float()).squeeze(-1)
                        vf_loss = F.mse_loss(values, mb_ret)
                        entropy = -(probs * log_probs).sum(dim=-1).mean()
                        if flat_ref_logp is not None and args.kl_coef > 0.0:
                            mb_ref_logp = flat_ref_logp[mb_idxs].to(device)
                            kl = (probs * (log_probs - mb_ref_logp)).sum(dim=-1).mean()
                        else:
                            kl = torch.zeros((), device=device)

                        loss = (
                            pg_loss
                            + args.vf_coef * vf_loss
                            - args.ent_coef * entropy
                            + args.kl_coef * kl
                        )
                        pg_val = float(pg_loss.item())
                        kl_val = float(kl.item())
                        ent_val = float(entropy.item())

                    (loss / max(1, args.grad_accum)).backward()
                    accum_count += 1
                    pg_losses.append(pg_val)
                    vf_losses.append(float(vf_loss.item()))
                    kl_vals.append(kl_val)
                    ent_vals.append(ent_val)

                    if accum_count % args.grad_accum == 0 or (start + args.minibatch_size) >= total_n:
                        if value_only:
                            torch.nn.utils.clip_grad_norm_(value_head.parameters(), 0.5)
                        else:
                            torch.nn.utils.clip_grad_norm_(actor_params + list(value_head.parameters()), 0.5)
                        optimizer.step()
                        optimizer.zero_grad()

            row: dict[str, Any] = {
                "update": upd + 1,
                "value_warmup": value_only,
                "frames_collected": total_n,
                "completed_episodes": len(completed_eps),
                "train_ep_mean_frames": float(np.mean(completed_eps)) if completed_eps else None,
                "pg_loss": float(np.mean(pg_losses)),
                "vf_loss": float(np.mean(vf_losses)),
                "kl": float(np.mean(kl_vals)),
                "entropy": float(np.mean(ent_vals)),
                "elapsed_sec": round(time.time() - u_start, 2),
            }

            should_eval = ((upd + 1) % max(1, args.eval_every) == 0) or ((upd + 1) == args.updates)
            is_best = False
            if should_eval:
                val_live = _eval_live(args.seed + 1000 + upd)
                row["val_live"] = val_live
                score = (float(val_live["mean_frames"]), float(val_live["median_frames"]))
                is_best = score > best_score
                if is_best:
                    best_score = score
                    best_update = upd + 1
                    _save_default_adapter(
                        model,
                        out_dir,
                        {
                            "seed": args.seed,
                            "stage": "ppo",
                            "best_update": best_update,
                            "best_val_live_mean_frames": float(val_live["mean_frames"]),
                            "best_val_live_median_frames": float(val_live["median_frames"]),
                            "upscale": upscale,
                            "frame_stack": frame_stack,
                            "input_mode": input_mode,
                            "lora_preset": lora_preset,
                            "kl_coef": float(args.kl_coef),
                            "selection_metric": "val_live_mean_frames",
                        },
                    )
                row["is_best"] = is_best

            history.append(row)
            val_msg = ""
            if "val_live" in row:
                vl = row["val_live"]
                val_msg = (
                    f" | val_live_mean={vl['mean_frames']:.1f} med={vl['median_frames']:.1f}"
                    f"{' [NEW BEST]' if is_best else ''}"
                )
            train_ep_msg = (
                f"{row['train_ep_mean_frames']:.1f}" if row["train_ep_mean_frames"] is not None else "n/a"
            )
            print(
                f"update {upd + 1}/{args.updates} {'[VF-WARMUP] ' if value_only else ''}"
                f"train_ep={train_ep_msg} pg={row['pg_loss']:.4f} vf={row['vf_loss']:.4f} "
                f"kl={row['kl']:.4f} H={row['entropy']:.3f}{val_msg} ({row['elapsed_sec']:.1f}s)",
                flush=True,
            )

            # Persist resumable latest checkpoint after every eval or on final update.
            u_elapsed = time.time() - u_start
            near_deadline = (
                args.max_runtime_sec is not None
                and (upd + 1) < args.updates
                and (time.time() - started + u_elapsed * 1.5) > args.max_runtime_sec
            )
            if should_eval or near_deadline:
                _save_default_adapter(
                    model,
                    last_adapter_dir,
                    {
                        "seed": args.seed,
                        "stage": "ppo",
                        "update": upd + 1,
                        "best_update": best_update,
                        "upscale": upscale,
                        "frame_stack": frame_stack,
                        "input_mode": input_mode,
                        "lora_preset": lora_preset,
                    },
                )
                tmp_pt = out_dir / "ppo_state.pt.tmp"
                torch.save(
                    {
                        "next_update": upd + 1,
                        "best_update": best_update,
                        "best_score": list(best_score),
                        "value_head": value_head.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "history": history,
                    },
                    tmp_pt,
                )
                tmp_pt.replace(ckpt_path)
                (out_dir / "ppo_history.json").write_text(
                    json.dumps(
                        {
                            "model_id": args.model_id,
                            "input_mode": input_mode,
                            "upscale": upscale,
                            "best_update": best_update,
                            "best_score": list(best_score),
                            "elapsed_total_sec": round(time.time() - started, 2),
                            "history": history,
                        },
                        indent=2,
                    )
                    + "\n"
                )
                if near_deadline:
                    print(
                        f"stopping cleanly before deadline after update {upd + 1}/{args.updates}",
                        flush=True,
                    )
                    break
    finally:
        runner.close()


if __name__ == "__main__":
    main()
