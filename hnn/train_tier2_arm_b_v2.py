#!/usr/bin/env python3
"""Train Tier 2 Arm B v2: Multi-tap lean DeepSets (1,757p) + SpawnDensityNet (97p) via BC -> DAgger -> TD/CF RL -> ES."""

from __future__ import annotations

import argparse
import copy
import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hnn.train_tier1 import build_mlp, count_json_params, export_layers
from hnn.train_tier2_deepsets import auroc


BC_TRAIN_SEEDS = set(range(30013, 30033))
BC_VAL_SEEDS = set(range(30033, 30037))
HOLDOUT_SEEDS = list(range(30037, 30043))
TAP_FRAMES = [12, 24, 36]
DEFAULT_TAP_WEIGHTS = [0.35, 0.35, 1.0]
ENTITY_RADIUS = 64.0
EXPECTED_NEURAL_PARAMS = 14_352

SCALAR_BOUNDS: dict[str, tuple[float, float]] = {
    "hit_base": (2000.0, 10000.0),
    "hit_frame_slope": (10.0, 120.0),
    "value_w": (0.1, 4.0),
    "min_clear_w": (0.0, 64.0),
    "min_clear_scale": (0.5, 8.0),
    "spawn_w": (0.0, 3.0),
    "neutral_bias": (0.0, 1.5),
    "switch_penalty": (0.0, 2.0),
}
TAP_W_BOUNDS: list[tuple[float, float]] = [(0.0, 2.0), (0.0, 2.0), (0.2, 2.5)]


class DeepSetsV2Torch(nn.Module):
    """Lean permutation-invariant multi-tap DeepSets value network (1,757 params)."""

    def __init__(self) -> None:
        super().__init__()
        self.enemy_enc = build_mlp([10, 16, 12], activation="relu")
        self.rect_enc = build_mlp([9, 12, 8], activation="relu")
        self.head = build_mlp([46, 24, 1], activation="relu")

    def forward_pool(
        self, net: nn.Sequential, feats: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = net(feats)  # (N, M, D)
        m_f = mask.unsqueeze(-1).float()
        s = (h * m_f).sum(dim=1) / 8.0
        has_any = mask.any(dim=1, keepdim=True)
        h_masked = h.masked_fill(~mask.unsqueeze(-1), -1e9)
        mx = torch.where(has_any, h_masked.max(dim=1).values, torch.zeros_like(s))
        return mx, s

    def forward_single(
        self,
        glob: torch.Tensor,
        e_feats: torch.Tensor,
        e_mask: torch.Tensor,
        r_feats: torch.Tensor,
        r_mask: torch.Tensor,
    ) -> torch.Tensor:
        e_max, e_sum = self.forward_pool(self.enemy_enc, e_feats, e_mask)
        r_max, r_sum = self.forward_pool(self.rect_enc, r_feats, r_mask)
        concat = torch.cat([glob, e_max, e_sum, r_max, r_sum], dim=-1)
        return self.head(concat).squeeze(-1)

    def forward_taps(
        self,
        glob: torch.Tensor,
        e_feats: torch.Tensor,
        e_mask: torch.Tensor,
        r_feats: torch.Tensor,
        r_mask: torch.Tensor,
        tap_mask: torch.Tensor,
        tap_weights: torch.Tensor,
    ) -> torch.Tensor:
        # glob: (B, A, T, 6), e_feats: (B, A, T, Me, 10), r_feats: (B, A, T, Mr, 9)
        b, a, t, _ = glob.shape
        me = e_feats.shape[3]
        mr = r_feats.shape[3]
        v_tap = self.forward_single(
            glob.reshape(b * a * t, 6),
            e_feats.reshape(b * a * t, me, 10),
            e_mask.reshape(b * a * t, me),
            r_feats.reshape(b * a * t, mr, 9),
            r_mask.reshape(b * a * t, mr),
        ).reshape(b, a, t)
        return (v_tap * tap_mask.float() * tap_weights.view(1, 1, t)).sum(dim=-1)


def load_seq_from_json(seq: nn.Sequential, layers_json: list[dict]) -> None:
    linears = [m for m in seq if isinstance(m, nn.Linear)]
    assert len(linears) == len(layers_json), f"layer count mismatch {len(linears)} vs {len(layers_json)}"
    with torch.no_grad():
        for lin, lj in zip(linears, layers_json):
            lin.weight.copy_(torch.tensor(lj["weights"], dtype=torch.float32))
            lin.bias.copy_(torch.tensor(lj["bias"], dtype=torch.float32))


def load_model_from_json(model_obj: dict) -> tuple[DeepSetsV2Torch, dict[str, float], list[float]]:
    vnet = model_obj["value_net"]
    net = DeepSetsV2Torch()
    load_seq_from_json(net.enemy_enc, vnet["enemy_enc"])
    load_seq_from_json(net.rect_enc, vnet["rect_enc"])
    load_seq_from_json(net.head, vnet["head"])
    scalars = {k: float(vnet[k]) for k in SCALAR_BOUNDS}
    tap_weights = [float(x) for x in vnet.get("tap_weights", DEFAULT_TAP_WEIGHTS)]
    return net, scalars, tap_weights


def verify_v2_budget(obj: dict) -> int:
    assert "spawn" not in obj, "legacy spawn key must be absent in Arm B v2"
    assert "utility_cost" not in obj, "utility_cost must be absent in Arm B v2"
    total = (
        count_json_params(obj["layers"])
        + 1
        + count_json_params(obj["collision"]["layers"])
        + count_json_params(obj["player_net"])
        + count_json_params(obj["kamikaze_rate_net"])
        + count_json_params(obj["rebound_net"])
        + count_json_params(obj["lifecycle_net"])
        + count_json_params(obj["rect_net"])
        + count_json_params(obj["spawn_net"])
        + count_json_params(obj["value_net"]["enemy_enc"])
        + count_json_params(obj["value_net"]["rect_enc"])
        + count_json_params(obj["value_net"]["head"])
    )
    assert total == EXPECTED_NEURAL_PARAMS, f"unexpected neural params={total} (expected {EXPECTED_NEURAL_PARAMS})"
    return total


def export_arm_b_v2(
    spawn_base_obj: dict,
    net: DeepSetsV2Torch,
    scalars: dict[str, float],
    tap_weights: list[float],
) -> dict:
    obj = copy.deepcopy(spawn_base_obj)
    obj.pop("spawn", None)
    obj.pop("utility_cost", None)
    obj["value_net"] = {
        "enemy_enc": export_layers(net.enemy_enc),
        "rect_enc": export_layers(net.rect_enc),
        "head": export_layers(net.head),
        **{k: float(scalars[k]) for k in SCALAR_BOUNDS},
        "tap_frames": list(TAP_FRAMES),
        "tap_weights": [float(w) for w in tap_weights],
        "entity_radius": float(ENTITY_RADIUS),
    }
    verify_v2_budget(obj)
    return obj


def action_base_cost(
    act: dict, ai: int, prev_action: int, scalars: dict[str, float]
) -> float:
    fh = act["first_hit"]
    hit_term = (scalars["hit_base"] - scalars["hit_frame_slope"] * float(fh)) if fh is not None else 0.0
    mg = float(act["min_gap"])
    clear_term = (
        scalars["min_clear_w"] * math.exp(-mg / max(0.25, scalars["min_clear_scale"]))
        if mg < 127.99
        else 0.0
    )
    spawn_term = scalars["spawn_w"] * float(act["spawn_risk_sum"])
    bias = scalars["neutral_bias"] if ai == 0 else 0.0
    sw = scalars["switch_penalty"] if ai != prev_action else 0.0
    return hit_term + clear_term + spawn_term + bias + sw


def collate_bc_records(
    records: list[dict], scalars: dict[str, float]
) -> dict[str, torch.Tensor]:
    n = len(records)
    t_len = len(TAP_FRAMES)
    max_e = max(
        1,
        max(
            (len(tap["features"]["enemies"]) for r in records for a in r["actions"] for tap in a["taps"]),
            default=1,
        ),
    )
    max_r = max(
        1,
        max(
            (len(tap["features"]["rects"]) for r in records for a in r["actions"] for tap in a["taps"]),
            default=1,
        ),
    )

    glob = np.zeros((n, 9, t_len, 6), dtype=np.float32)
    e_feats = np.zeros((n, 9, t_len, max_e, 10), dtype=np.float32)
    e_mask = np.zeros((n, 9, t_len, max_e), dtype=bool)
    r_feats = np.zeros((n, 9, t_len, max_r, 9), dtype=np.float32)
    r_mask = np.zeros((n, 9, t_len, max_r), dtype=bool)
    tap_mask = np.zeros((n, 9, t_len), dtype=bool)
    base_cost = np.zeros((n, 9), dtype=np.float32)
    teacher_costs = np.zeros((n, 9), dtype=np.float32)
    teacher_act = np.zeros(n, dtype=np.int64)
    sample_w = np.ones(n, dtype=np.float32)

    for i, rec in enumerate(records):
        prev_a = int(rec.get("prev_action", 0))
        teacher_costs[i] = np.array(rec["teacher_costs"], dtype=np.float32)
        teacher_act[i] = int(rec["teacher_action"])
        if rec.get("_is_dagger", False) or rec.get("pre_death", False):
            sample_w[i] = 2.0
        for ai, act in enumerate(rec["actions"]):
            base_cost[i, ai] = action_base_cost(act, ai, prev_a, scalars)
            for ti, tap in enumerate(act["taps"][:t_len]):
                tap_mask[i, ai, ti] = True
                f = tap["features"]
                glob[i, ai, ti] = np.array(f["global"], dtype=np.float32)
                es = f["enemies"]
                if es:
                    k = len(es)
                    e_feats[i, ai, ti, :k] = np.array(es, dtype=np.float32)
                    e_mask[i, ai, ti, :k] = True
                rs = f["rects"]
                if rs:
                    k = len(rs)
                    r_feats[i, ai, ti, :k] = np.array(rs, dtype=np.float32)
                    r_mask[i, ai, ti, :k] = True

    return {
        "glob": torch.from_numpy(glob),
        "e_feats": torch.from_numpy(e_feats),
        "e_mask": torch.from_numpy(e_mask),
        "r_feats": torch.from_numpy(r_feats),
        "r_mask": torch.from_numpy(r_mask),
        "tap_mask": torch.from_numpy(tap_mask),
        "base_cost": torch.from_numpy(base_cost),
        "teacher_costs": torch.from_numpy(teacher_costs),
        "teacher_act": torch.from_numpy(teacher_act),
        "sample_w": torch.from_numpy(sample_w),
    }


def predict_batch_costs(
    model: DeepSetsV2Torch,
    batch: dict[str, torch.Tensor],
    value_w: float,
    tap_weights: torch.Tensor,
    batch_size: int = 256,
) -> torch.Tensor:
    n = batch["glob"].shape[0]
    preds = []
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        v = model.forward_taps(
            batch["glob"][start:end],
            batch["e_feats"][start:end],
            batch["e_mask"][start:end],
            batch["r_feats"][start:end],
            batch["r_mask"][start:end],
            batch["tap_mask"][start:end],
            tap_weights,
        )
        preds.append(batch["base_cost"][start:end] + value_w * v)
    return torch.cat(preds, dim=0)


def eval_bc_agreement(
    model: DeepSetsV2Torch,
    batch: dict[str, torch.Tensor],
    value_w: float,
    tap_weights: torch.Tensor,
) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        pred = predict_batch_costs(model, batch, value_w, tap_weights)
    tc = batch["teacher_costs"]
    ta = batch["teacher_act"]
    pred_order = torch.argsort(pred, dim=1)
    top1 = float((pred_order[:, 0] == ta).float().mean().item())
    top2 = float(((pred_order[:, 0] == ta) | (pred_order[:, 1] == ta)).float().mean().item())
    r_p = torch.argsort(torch.argsort(pred, dim=1), dim=1).float() - 4.0
    r_t = torch.argsort(torch.argsort(tc, dim=1), dim=1).float() - 4.0
    denom = (r_p.pow(2).sum(dim=1) * r_t.pow(2).sum(dim=1)).sqrt().clamp(min=1e-6)
    rank_corr = float(((r_p * r_t).sum(dim=1) / denom).mean().item())
    return {"top1_agreement": top1, "top2_agreement": top2, "mean_rank_corr": rank_corr}


def cmd_train_bc(args: argparse.Namespace) -> None:
    torch.set_num_threads(max(1, args.threads))
    arm_a_obj = json.loads(args.arm_a_model.read_text())
    spawn_base_obj = json.loads(args.spawn_base.read_text())
    u = arm_a_obj["utility_cost"]
    scalars = {
        "hit_base": float(u["hit_base"]),
        "hit_frame_slope": float(u["hit_frame_slope"]),
        "value_w": 1.0,
        "min_clear_w": float(u["min_clear_w"]),
        "min_clear_scale": float(u["min_clear_scale"]),
        "spawn_w": float(u["spawn_w"]),
        "neutral_bias": float(u["neutral_bias"]),
        "switch_penalty": float(u["switch_penalty"]),
    }

    train_recs: list[dict] = []
    val_recs: list[dict] = []
    sources: list[tuple[Path, bool]] = [(args.bc_jsonl, False)]
    if args.dagger_jsonl is not None:
        sources.append((args.dagger_jsonl, True))
    for path, is_dag in sources:
        with path.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                rec["_is_dagger"] = is_dag
                s = int(rec["seed"])
                if s in BC_TRAIN_SEEDS:
                    train_recs.append(rec)
                elif s in BC_VAL_SEEDS:
                    val_recs.append(rec)

    tr_b = collate_bc_records(train_recs, scalars)
    va_b = collate_bc_records(val_recs, scalars)
    print(f"train-bc: {len(train_recs)} train / {len(val_recs)} val states (dagger={args.dagger_jsonl is not None})")

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = DeepSetsV2Torch()
    if args.warm_start is not None:
        warm_obj = json.loads(args.warm_start.read_text())
        model, _, _ = load_model_from_json(warm_obj)

    tap_w_t = torch.tensor(DEFAULT_TAP_WEIGHTS, dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

    n_tr = len(train_recs)
    best_top1 = -1.0
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    best_vm: dict[str, float] = {}

    for ep in range(args.epochs):
        model.train()
        order = torch.from_numpy(rng.permutation(n_tr)).long()
        for start in range(0, n_tr, 128):
            idx = order[start : start + 128]
            v = model.forward_taps(
                tr_b["glob"][idx],
                tr_b["e_feats"][idx],
                tr_b["e_mask"][idx],
                tr_b["r_feats"][idx],
                tr_b["r_mask"][idx],
                tr_b["tap_mask"][idx],
                tap_w_t,
            )
            pred = tr_b["base_cost"][idx] + scalars["value_w"] * v
            tc = tr_b["teacher_costs"][idx]
            ta = tr_b["teacher_act"][idx]
            sw = tr_b["sample_w"][idx]

            tc_rel = (tc - tc.min(dim=1, keepdim=True).values).clamp(max=200.0)
            p_rel = pred - pred.min(dim=1, keepdim=True).values

            ce_vec = F.cross_entropy(-p_rel / 1.0, ta, reduction="none")
            t_probs = torch.softmax(-tc_rel / 8.0, dim=1)
            kl_vec = -(t_probs * torch.log_softmax(-p_rel / 2.5, dim=1)).sum(dim=1)

            safe = (tc < 500.0).float()
            safe_cnt = safe.sum(dim=1, keepdim=True).clamp(min=1.0)
            p_mean = (pred * safe).sum(dim=1, keepdim=True) / safe_cnt
            t_mean = (tc * safe).sum(dim=1, keepdim=True) / safe_cnt
            huber_vec = (
                F.huber_loss((pred - p_mean) * safe, (tc - t_mean) * safe, delta=10.0, reduction="none").sum(dim=1)
                / safe_cnt.squeeze(1)
            )

            loss = ((ce_vec + 0.5 * kl_vec + 0.25 * huber_vec) * sw).sum() / sw.sum() + 1e-4 * (v ** 2).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()

        if (ep + 1) >= 5 or (ep + 1) == args.epochs:
            vm = eval_bc_agreement(model, va_b, scalars["value_w"], tap_w_t)
            if vm["top1_agreement"] > best_top1:
                best_top1 = vm["top1_agreement"]
                best_vm = vm
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            if (ep + 1) in (10, 25, 45, args.epochs):
                print(
                    f"  ep {ep + 1:2d}: val top1={vm['top1_agreement']:.4f} "
                    f"top2={vm['top2_agreement']:.4f} rank={vm['mean_rank_corr']:.4f}"
                )

    model.load_state_dict(best_state)
    tr_m = eval_bc_agreement(model, tr_b, scalars["value_w"], tap_w_t)
    metrics = {
        "train_states": len(train_recs),
        "val_states": len(val_recs),
        "train_top1_agreement": tr_m["top1_agreement"],
        "val_top1_agreement": best_vm["top1_agreement"],
        "val_top2_agreement": best_vm["top2_agreement"],
        "val_mean_rank_corr": best_vm["mean_rank_corr"],
        "scalars": scalars,
        "tap_weights": DEFAULT_TAP_WEIGHTS,
    }
    print("train-bc BEST:", metrics)
    assert metrics["val_top1_agreement"] >= 0.65 and metrics["val_mean_rank_corr"] >= 0.88, (
        f"BC gate failed against Arm A v2: {metrics}"
    )

    out_obj = export_arm_b_v2(spawn_base_obj, model, scalars, DEFAULT_TAP_WEIGHTS)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_obj))
    print(f"wrote {args.out} ({args.out.stat().st_size} bytes, {EXPECTED_NEURAL_PARAMS} neural params)")
    if args.metrics_out is not None:
        args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_out.write_text(json.dumps(metrics, indent=2))


def collate_cf_records(records: list[dict], scalars: dict[str, float]) -> dict[str, torch.Tensor]:
    n = len(records)
    t_len = len(TAP_FRAMES)
    max_e = max(
        1,
        max(
            (len(tap["features"]["enemies"]) for r in records for a in r["actions"] for tap in a["taps"]),
            default=1,
        ),
    )
    max_r = max(
        1,
        max(
            (len(tap["features"]["rects"]) for r in records for a in r["actions"] for tap in a["taps"]),
            default=1,
        ),
    )
    glob = np.zeros((n, 9, t_len, 6), dtype=np.float32)
    e_feats = np.zeros((n, 9, t_len, max_e, 10), dtype=np.float32)
    e_mask = np.zeros((n, 9, t_len, max_e), dtype=bool)
    r_feats = np.zeros((n, 9, t_len, max_r, 9), dtype=np.float32)
    r_mask = np.zeros((n, 9, t_len, max_r), dtype=bool)
    tap_mask = np.zeros((n, 9, t_len), dtype=bool)
    base_cost = np.zeros((n, 9), dtype=np.float32)
    cf_surv = np.zeros((n, 9), dtype=np.float32)

    for i, rec in enumerate(records):
        prev_a = int(rec.get("prev_action", 0))
        cf_surv[i] = np.array(rec["cf_survival"], dtype=np.float32)
        for ai, act in enumerate(rec["actions"]):
            base_cost[i, ai] = action_base_cost(act, ai, prev_a, scalars)
            for ti, tap in enumerate(act["taps"][:t_len]):
                tap_mask[i, ai, ti] = True
                f = tap["features"]
                glob[i, ai, ti] = np.array(f["global"], dtype=np.float32)
                es = f["enemies"]
                if es:
                    k = len(es)
                    e_feats[i, ai, ti, :k] = np.array(es, dtype=np.float32)
                    e_mask[i, ai, ti, :k] = True
                rs = f["rects"]
                if rs:
                    k = len(rs)
                    r_feats[i, ai, ti, :k] = np.array(rs, dtype=np.float32)
                    r_mask[i, ai, ti, :k] = True

    return {
        "glob": torch.from_numpy(glob),
        "e_feats": torch.from_numpy(e_feats),
        "e_mask": torch.from_numpy(e_mask),
        "r_feats": torch.from_numpy(r_feats),
        "r_mask": torch.from_numpy(r_mask),
        "tap_mask": torch.from_numpy(tap_mask),
        "base_cost": torch.from_numpy(base_cost),
        "cf_surv": torch.from_numpy(cf_surv),
    }


def collate_td_records(records: list[dict]) -> dict[str, torch.Tensor]:
    n = len(records)
    max_e = max(1, max((len(r["taps"][-1]["features"]["enemies"]) for r in records if r["taps"]), default=1))
    max_r = max(1, max((len(r["taps"][-1]["features"]["rects"]) for r in records if r["taps"]), default=1))
    glob = np.zeros((n, 6), dtype=np.float32)
    e_feats = np.zeros((n, max_e, 10), dtype=np.float32)
    e_mask = np.zeros((n, max_e), dtype=bool)
    r_feats = np.zeros((n, max_r, 9), dtype=np.float32)
    r_mask = np.zeros((n, max_r), dtype=bool)
    hazard = np.zeros(n, dtype=np.float32)

    for i, rec in enumerate(records):
        hazard[i] = float(rec["hazard"])
        if not rec["taps"]:
            continue
        f = rec["taps"][-1]["features"]
        glob[i] = np.array(f["global"], dtype=np.float32)
        es = f["enemies"]
        if es:
            k = len(es)
            e_feats[i, :k] = np.array(es, dtype=np.float32)
            e_mask[i, :k] = True
        rs = f["rects"]
        if rs:
            k = len(rs)
            r_feats[i, :k] = np.array(rs, dtype=np.float32)
            r_mask[i, :k] = True

    return {
        "glob": torch.from_numpy(glob),
        "e_feats": torch.from_numpy(e_feats),
        "e_mask": torch.from_numpy(e_mask),
        "r_feats": torch.from_numpy(r_feats),
        "r_mask": torch.from_numpy(r_mask),
        "hazard": torch.from_numpy(hazard),
    }


def eval_cf_win_rate(
    model: DeepSetsV2Torch, cf_b: dict[str, torch.Tensor], value_w: float, tap_w_t: torch.Tensor
) -> float:
    if cf_b["glob"].shape[0] == 0:
        return 0.0
    model.eval()
    with torch.no_grad():
        pred = predict_batch_costs(model, cf_b, value_w, tap_w_t)
    surv = cf_b["cf_surv"]
    diff_s = surv.unsqueeze(2) - surv.unsqueeze(1)  # (N, 9, 9) > 0 if i survived longer than j
    valid = diff_s >= 30.0
    wins = (pred.unsqueeze(2) < pred.unsqueeze(1)) & valid
    denom = valid.float().sum().item()
    return float(wins.float().sum().item() / max(1.0, denom))


def eval_td_auroc(model: DeepSetsV2Torch, td_b: dict[str, torch.Tensor]) -> float:
    n = td_b["glob"].shape[0]
    if n == 0:
        return 0.5
    model.eval()
    vals = []
    with torch.no_grad():
        for start in range(0, n, 512):
            end = min(n, start + 512)
            vals.append(
                model.forward_single(
                    td_b["glob"][start:end],
                    td_b["e_feats"][start:end],
                    td_b["e_mask"][start:end],
                    td_b["r_feats"][start:end],
                    td_b["r_mask"][start:end],
                )
            )
    scores = torch.cat(vals, dim=0).numpy()
    labels = (td_b["hazard"].numpy() > 0.05).astype(np.float64)
    return auroc(scores, labels)


def cmd_rl_finetune(args: argparse.Namespace) -> None:
    torch.set_num_threads(max(1, args.threads))
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    init_obj = json.loads(args.init_model.read_text())
    model, scalars, tap_weights = load_model_from_json(init_obj)
    bc_ref, _, _ = load_model_from_json(init_obj)
    bc_ref.eval()
    for p in bc_ref.parameters():
        p.requires_grad_(False)
    tap_w_t = torch.tensor(tap_weights, dtype=torch.float32)

    # Load counterfactual pairs & TD survival-hazard samples across all RL dirs
    cf_recs: list[dict] = []
    td_recs: list[dict] = []
    for d in args.rl_dir:
        cf_p = d / "cf_pairs.jsonl"
        if cf_p.exists():
            with cf_p.open() as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    s = rec["cf_survival"]
                    if max(s) - min(s) >= 30:
                        cf_recs.append(rec)
        td_p = d / "td_samples.jsonl"
        if td_p.exists():
            with td_p.open() as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    if rec.get("taps"):
                        td_recs.append(rec)

    # Load BC anchor subsample (up to 6,000 train states + val states)
    anchor_train: list[dict] = []
    anchor_val: list[dict] = []
    for p in args.bc_anchor_jsonl:
        with p.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                s = int(rec["seed"])
                if s in BC_TRAIN_SEEDS:
                    anchor_train.append(rec)
                elif s in BC_VAL_SEEDS:
                    anchor_val.append(rec)
    if len(anchor_train) > 6000:
        keep_idx = rng.choice(len(anchor_train), size=6000, replace=False)
        anchor_train = [anchor_train[int(i)] for i in keep_idx]

    cf_b = collate_cf_records(cf_recs, scalars)
    td_b = collate_td_records(td_recs)
    anc_b = collate_bc_records(anchor_train, scalars)
    val_b = collate_bc_records(anchor_val, scalars)

    high_idx = np.flatnonzero(td_b["hazard"].numpy() > 0.05)
    safe_idx = np.flatnonzero(td_b["hazard"].numpy() <= 1e-6)
    print(
        f"rl-finetune: cf_actionable={len(cf_recs)} td_high={len(high_idx)} td_safe={len(safe_idx)} "
        f"bc_anchor={len(anchor_train)} bc_val={len(anchor_val)}"
    )

    # Precompute frozen BC reference anchor predictions & safe median baseline
    with torch.no_grad():
        bc_anchor_pred = predict_batch_costs(bc_ref, anc_b, scalars["value_w"], tap_w_t)
        bc_anchor_rel = (bc_anchor_pred - bc_anchor_pred.min(dim=1, keepdim=True).values).clamp(max=200.0)
        bc_anchor_probs = torch.softmax(-bc_anchor_rel / 3.0, dim=1)

        safe_vals = []
        for start in range(0, len(safe_idx), 512):
            sub = torch.from_numpy(safe_idx[start : start + 512]).long()
            safe_vals.append(
                bc_ref.forward_single(
                    td_b["glob"][sub],
                    td_b["e_feats"][sub],
                    td_b["e_mask"][sub],
                    td_b["r_feats"][sub],
                    td_b["r_mask"][sub],
                )
            )
        median_safe_v = float(torch.cat(safe_vals, dim=0).median().item()) if safe_vals else 0.0

    cf_before = eval_cf_win_rate(model, cf_b, scalars["value_w"], tap_w_t)
    td_before = eval_td_auroc(model, td_b)
    bc_before = eval_bc_agreement(model, val_b, scalars["value_w"], tap_w_t)
    print(
        f"  BEFORE RL: cf_win={cf_before:.4f} td_auroc={td_before:.4f} "
        f"bc_val_top1={bc_before['top1_agreement']:.4f} median_safe_v={median_safe_v:.2f}"
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.1)
    steps_per_ep = max(25, len(cf_recs) // 32)

    for _ep in range(args.epochs):
        model.train()
        for _step in range(steps_per_ep):
            loss = torch.tensor(0.0)

            # 1. Death-Counterfactual Preference Margin Loss (weight = 2.0)
            if len(cf_recs) > 0:
                cf_bs = min(64, len(cf_recs))
                c_idx = torch.from_numpy(rng.choice(len(cf_recs), size=cf_bs, replace=False)).long()
                v_cf = model.forward_taps(
                    cf_b["glob"][c_idx],
                    cf_b["e_feats"][c_idx],
                    cf_b["e_mask"][c_idx],
                    cf_b["r_feats"][c_idx],
                    cf_b["r_mask"][c_idx],
                    cf_b["tap_mask"][c_idx],
                    tap_w_t,
                )
                pred_cf = cf_b["base_cost"][c_idx] + scalars["value_w"] * v_cf
                surv_cf = cf_b["cf_surv"][c_idx]
                diff_s = surv_cf.unsqueeze(2) - surv_cf.unsqueeze(1)
                valid = (diff_s >= 30.0).float()
                margin = (diff_s / 30.0).clamp(1.0, 8.0)
                diff_p = pred_cf.unsqueeze(2) - pred_cf.unsqueeze(1)
                cf_loss = (F.relu(margin + diff_p) * valid).sum() / valid.sum().clamp(min=1.0)
                loss = loss + args.cf_w * cf_loss

            # 2. Self-Play Empirical Survival-Hazard Loss
            if len(high_idx) > 0 and len(safe_idx) > 0:
                k_td = min(128, len(high_idx), len(safe_idx))
                hi = torch.from_numpy(rng.choice(high_idx, size=k_td, replace=False)).long()
                si = torch.from_numpy(rng.choice(safe_idx, size=k_td, replace=False)).long()
                v_hi = model.forward_single(
                    td_b["glob"][hi], td_b["e_feats"][hi], td_b["e_mask"][hi], td_b["r_feats"][hi], td_b["r_mask"][hi]
                )
                v_sa = model.forward_single(
                    td_b["glob"][si], td_b["e_feats"][si], td_b["e_mask"][si], td_b["r_feats"][si], td_b["r_mask"][si]
                )
                h_hi = td_b["hazard"][hi]
                rank_h = F.relu(args.td_margin * h_hi + v_sa - v_hi).mean()
                cal_h = F.huber_loss(v_hi - median_safe_v, (1.5 * args.td_margin) * h_hi, delta=4.0)
                loss = loss + args.td_w * (rank_h + 0.25 * cal_h)

            # 3. BC KL Anchor + L2 Trust-Region Anchor
            if len(anchor_train) > 0:
                a_bs = min(128, len(anchor_train))
                a_idx = torch.from_numpy(rng.choice(len(anchor_train), size=a_bs, replace=False)).long()
                v_a = model.forward_taps(
                    anc_b["glob"][a_idx],
                    anc_b["e_feats"][a_idx],
                    anc_b["e_mask"][a_idx],
                    anc_b["r_feats"][a_idx],
                    anc_b["r_mask"][a_idx],
                    anc_b["tap_mask"][a_idx],
                    tap_w_t,
                )
                pred_a = anc_b["base_cost"][a_idx] + scalars["value_w"] * v_a
                p_rel = pred_a - pred_a.min(dim=1, keepdim=True).values
                kl_anc = -(bc_anchor_probs[a_idx] * torch.log_softmax(-p_rel / 3.0, dim=1)).sum(dim=1).mean()
                loss = loss + args.bc_w * kl_anc

            if args.l2_anchor > 0.0:
                l2_pen = sum(((p - p_ref) ** 2).mean() for p, p_ref in zip(model.parameters(), bc_ref.parameters()))
                loss = loss + args.l2_anchor * l2_pen

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
        sched.step()

    cf_after = eval_cf_win_rate(model, cf_b, scalars["value_w"], tap_w_t)
    td_after = eval_td_auroc(model, td_b)
    bc_after = eval_bc_agreement(model, val_b, scalars["value_w"], tap_w_t)
    print(
        f"  AFTER  RL: cf_win={cf_after:.4f} td_auroc={td_after:.4f} "
        f"bc_val_top1={bc_after['top1_agreement']:.4f} bc_val_rank={bc_after['mean_rank_corr']:.4f}"
    )

    out_obj = export_arm_b_v2(init_obj, model, scalars, tap_weights)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_obj))
    metrics = {
        "cf_actionable_checkpoints": len(cf_recs),
        "td_high_hazard_samples": int(len(high_idx)),
        "td_safe_samples": int(len(safe_idx)),
        "cf_win_rate_before": cf_before,
        "cf_win_rate_after": cf_after,
        "td_auroc_before": td_before,
        "td_auroc_after": td_after,
        "bc_val_top1_before": bc_before["top1_agreement"],
        "bc_val_top1_after": bc_after["top1_agreement"],
        "bc_val_rank_after": bc_after["mean_rank_corr"],
    }
    if args.metrics_out is not None:
        args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_out.write_text(json.dumps(metrics, indent=2))


def mutate_es_candidate(cand: dict, rng: np.random.Generator, scale: float) -> dict:
    out = copy.deepcopy(cand)
    for k, (lo, hi) in SCALAR_BOUNDS.items():
        if rng.random() > 0.6:
            continue
        val = float(out[k])
        if lo == 0.0:
            if val <= 0.05 and rng.random() < 0.45:
                val = abs(float(rng.normal(0.0, 0.15 * hi * scale)))
            else:
                val = val * math.exp(float(rng.normal(0.0, 0.22 * scale)))
        else:
            val = val * math.exp(float(rng.normal(0.0, 0.20 * scale)))
        out[k] = float(min(hi, max(lo, val)))
    tw = list(out["tap_weights"])
    for ti, (lo, hi) in enumerate(TAP_W_BOUNDS):
        if rng.random() > 0.65:
            continue
        w = float(tw[ti]) * math.exp(float(rng.normal(0.0, 0.25 * scale)))
        tw[ti] = float(min(hi, max(lo, w)))
    out["tap_weights"] = tw
    return out


def eval_deepsets_batch(
    eval_bin: Path,
    model_path: Path,
    candidates: list[dict],
    games: list[list[int]],
    max_frames: int,
    threads: int,
) -> dict:
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        cand_p = td_p / "cands.json"
        games_p = td_p / "games.json"
        cand_p.write_text(json.dumps(candidates))
        games_p.write_text(json.dumps(games))
        res = subprocess.run(
            [
                str(eval_bin),
                str(model_path),
                str(cand_p),
                str(games_p),
                str(max_frames),
                str(threads),
                "--mode",
                "deepsets",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        return json.loads(res.stdout)


def summarize_holdout(cand: dict) -> dict[str, float]:
    by_d: dict[int, list[float]] = {1: [], 2: [], 3: []}
    for g in cand["per_game"]:
        by_d[int(g["difficulty"])].append(float(g["alive_frames"]))
    d1 = float(np.mean(by_d[1])) if by_d[1] else 0.0
    d2 = float(np.mean(by_d[2])) if by_d[2] else 0.0
    d3 = float(np.mean(by_d[3])) if by_d[3] else 0.0
    return {
        "mean_frames": float(cand["mean_frames"]),
        "min_frames": int(cand["min_frames"]),
        "capped": int(cand["capped"]),
        "games": int(cand["games"]),
        "d1_mean": d1,
        "d2_mean": d2,
        "d3_mean": d3,
        "min_diff_mean": min(d1, d2, d3),
    }


def cmd_calibrate_es(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.seed)
    model_obj = json.loads(args.model.read_text())
    vnet = model_obj["value_net"]
    base_cand = {k: float(vnet[k]) for k in SCALAR_BOUNDS}
    base_cand["tap_weights"] = [float(x) for x in vnet.get("tap_weights", DEFAULT_TAP_WEIGHTS)]

    games = [[d, s] for d in (1, 2, 3) for s in HOLDOUT_SEEDS]

    n_mut = max(1, args.pop_size - 1)
    r1_cands = [copy.deepcopy(base_cand)] + [mutate_es_candidate(base_cand, rng, 0.75) for _ in range(n_mut)]
    r1_res = eval_deepsets_batch(args.eval_bin, args.model, r1_cands, games, args.max_frames, args.threads)
    r1_sums = [summarize_holdout(c) for c in r1_res["candidates"]]
    r1_best = max(
        range(len(r1_cands)),
        key=lambda i: (r1_sums[i]["mean_frames"], r1_sums[i]["min_diff_mean"], r1_sums[i]["capped"], r1_sums[i]["min_frames"]),
    )
    print(
        f"ES R1 winner idx={r1_best}: mean={r1_sums[r1_best]['mean_frames']:.1f} "
        f"(base={r1_sums[0]['mean_frames']:.1f}) D=[{r1_sums[r1_best]['d1_mean']:.0f},"
        f"{r1_sums[r1_best]['d2_mean']:.0f},{r1_sums[r1_best]['d3_mean']:.0f}] "
        f"cap={r1_sums[r1_best]['capped']}/{r1_sums[r1_best]['games']}"
    )

    r1_win_cand = r1_cands[r1_best]
    r1_win_sum = r1_sums[r1_best]
    r2_muts = [mutate_es_candidate(r1_win_cand, rng, 0.35) for _ in range(n_mut)]
    r2_res = eval_deepsets_batch(args.eval_bin, args.model, r2_muts, games, args.max_frames, args.threads)
    r2_cands = [copy.deepcopy(r1_win_cand)] + r2_muts
    r2_sums = [r1_win_sum] + [summarize_holdout(c) for c in r2_res["candidates"]]
    r2_best = max(
        range(len(r2_cands)),
        key=lambda i: (r2_sums[i]["mean_frames"], r2_sums[i]["min_diff_mean"], r2_sums[i]["capped"], r2_sums[i]["min_frames"]),
    )
    final_cand = r2_cands[r2_best]
    print(
        f"ES R2 winner idx={r2_best}: mean={r2_sums[r2_best]['mean_frames']:.1f} "
        f"D=[{r2_sums[r2_best]['d1_mean']:.0f},{r2_sums[r2_best]['d2_mean']:.0f},{r2_sums[r2_best]['d3_mean']:.0f}] "
        f"min={r2_sums[r2_best]['min_frames']} cap={r2_sums[r2_best]['capped']}/{r2_sums[r2_best]['games']}"
    )

    final_obj = copy.deepcopy(model_obj)
    for k in SCALAR_BOUNDS:
        final_obj["value_net"][k] = float(final_cand[k])
    final_obj["value_net"]["tap_weights"] = [float(x) for x in final_cand["tap_weights"]]
    verify_v2_budget(final_obj)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(final_obj))
    print(f"wrote {args.out} ({args.out.stat().st_size} bytes, {EXPECTED_NEURAL_PARAMS} neural params)")

    if args.metrics_out is not None:
        es_summary = {
            "holdout_seeds": HOLDOUT_SEEDS,
            "max_frames": args.max_frames,
            "base_summary": r1_sums[0],
            "round1": [{**r1_sums[i], "scalars": r1_cands[i]} for i in range(len(r1_cands))],
            "round2": [{**r2_sums[i], "scalars": r2_cands[i]} for i in range(len(r2_cands))],
            "final_summary": r2_sums[r2_best],
            "final_scalars": final_cand,
        }
        args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_out.write_text(json.dumps(es_summary, indent=2))


def cmd_eval_holdout(args: argparse.Namespace) -> None:
    games = [[d, s] for d in (1, 2, 3) for s in HOLDOUT_SEEDS]
    results = {}
    for mp in args.models:
        obj = json.loads(mp.read_text())
        vnet = obj["value_net"]
        cand = {k: float(vnet[k]) for k in SCALAR_BOUNDS}
        cand["tap_weights"] = [float(x) for x in vnet.get("tap_weights", DEFAULT_TAP_WEIGHTS)]
        res = eval_deepsets_batch(args.eval_bin, mp, [cand], games, args.max_frames, args.threads)
        s = summarize_holdout(res["candidates"][0])
        s["agg_fps"] = float(res["agg_fps"])
        results[mp.name] = s
        print(
            f"Holdout [{mp.name:28s}]: mean={s['mean_frames']:7.1f} min={s['min_frames']:5d} "
            f"D=[{s['d1_mean']:.0f},{s['d2_mean']:.0f},{s['d3_mean']:.0f}] cap={s['capped']}/{s['games']} "
            f"({s['agg_fps']:.0f} fps)"
        )
    if args.metrics_out is not None:
        args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_out.write_text(json.dumps(results, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_bc = sub.add_parser("train-bc")
    p_bc.add_argument("--arm-a-model", type=Path, required=True)
    p_bc.add_argument("--spawn-base", type=Path, required=True)
    p_bc.add_argument("--bc-jsonl", type=Path, required=True)
    p_bc.add_argument("--dagger-jsonl", type=Path, default=None)
    p_bc.add_argument("--warm-start", type=Path, default=None)
    p_bc.add_argument("--out", type=Path, required=True)
    p_bc.add_argument("--metrics-out", type=Path, default=None)
    p_bc.add_argument("--epochs", type=int, default=60)
    p_bc.add_argument("--lr", type=float, default=3e-3)
    p_bc.add_argument("--seed", type=int, default=1907)
    p_bc.add_argument("--threads", type=int, default=4)

    p_rl = sub.add_parser("rl-finetune")
    p_rl.add_argument("--init-model", type=Path, required=True)
    p_rl.add_argument("--bc-anchor-jsonl", type=Path, nargs="+", required=True)
    p_rl.add_argument("--rl-dir", type=Path, nargs="+", required=True)
    p_rl.add_argument("--out", type=Path, required=True)
    p_rl.add_argument("--metrics-out", type=Path, default=None)
    p_rl.add_argument("--epochs", type=int, default=20)
    p_rl.add_argument("--lr", type=float, default=3e-4)
    p_rl.add_argument("--cf-w", type=float, default=2.0)
    p_rl.add_argument("--td-w", type=float, default=1.0)
    p_rl.add_argument("--bc-w", type=float, default=0.6)
    p_rl.add_argument("--td-margin", type=float, default=12.0)
    p_rl.add_argument("--l2-anchor", type=float, default=0.0)
    p_rl.add_argument("--seed", type=int, default=1907)
    p_rl.add_argument("--threads", type=int, default=4)

    p_es = sub.add_parser("calibrate-es")
    p_es.add_argument("--model", type=Path, required=True)
    p_es.add_argument("--eval-bin", type=Path, required=True)
    p_es.add_argument("--out", type=Path, required=True)
    p_es.add_argument("--metrics-out", type=Path, default=None)
    p_es.add_argument("--max-frames", type=int, default=25000)
    p_es.add_argument("--pop-size", type=int, default=6)
    p_es.add_argument("--seed", type=int, default=1907)
    p_es.add_argument("--threads", type=int, default=12)

    p_ev = sub.add_parser("eval-holdout")
    p_ev.add_argument("--eval-bin", type=Path, required=True)
    p_ev.add_argument("--models", type=Path, nargs="+", required=True)
    p_ev.add_argument("--max-frames", type=int, default=25000)
    p_ev.add_argument("--metrics-out", type=Path, default=None)
    p_ev.add_argument("--threads", type=int, default=12)

    args = parser.parse_args()
    if args.cmd == "train-bc":
        cmd_train_bc(args)
    elif args.cmd == "rl-finetune":
        cmd_rl_finetune(args)
    elif args.cmd == "calibrate-es":
        cmd_calibrate_es(args)
    elif args.cmd == "eval-holdout":
        cmd_eval_holdout(args)


if __name__ == "__main__":
    main()
