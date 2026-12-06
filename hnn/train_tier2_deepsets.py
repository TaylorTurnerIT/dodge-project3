#!/usr/bin/env python3
"""Train Tier 2 Arm B: SpawnDensityNet (97p) + DeepSetsValueNet (4,601p + 8 scalars)."""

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


TRAIN_SEEDS = set(range(30013, 30033))
VAL_SEEDS = set(range(30033, 30037))

DEFAULT_SCALARS: dict[str, float] = {
    "hit_base": 5000.0,
    "hit_frame_slope": 50.0,
    "value_w": 1.0,
    "min_clear_w": 8.0,
    "min_clear_scale": 3.0,
    "spawn_w": 1.0,
    "neutral_bias": 0.25,
    "switch_penalty": 0.0,
}

SCALAR_BOUNDS: dict[str, tuple[float, float]] = {
    "hit_base": (2000.0, 10000.0),
    "hit_frame_slope": (10.0, 120.0),
    "value_w": (0.05, 5.0),
    "min_clear_w": (0.0, 64.0),
    "min_clear_scale": (0.5, 8.0),
    "spawn_w": (0.0, 3.0),
    "neutral_bias": (0.0, 1.5),
    "switch_penalty": (0.0, 2.0),
}


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels > 0.5]
    neg = scores[labels <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    pos_ranks = ranks[labels > 0.5].sum()
    n_p = float(len(pos))
    n_n = float(len(neg))
    return float((pos_ranks - n_p * (n_p + 1.0) / 2.0) / (n_p * n_n))


def train_spawn_density_net(
    csv_path: Path, seed: int
) -> tuple[nn.Sequential, dict[str, object]]:
    """Train 4 -> 16 -> 1 ReLU SpawnDensityNet (97 params) via teacher-student Bayes distillation."""
    with csv_path.open() as f:
        header = f.readline().strip().split(",")
        arr = np.loadtxt(f, delimiter=",", dtype=np.float64)
    cols = {name: arr[:, i] for i, name in enumerate(header)}
    seeds = cols["seed"].astype(int)
    diff = cols["difficulty"]
    rc = cols["rect_count"]
    x = cols["x"]
    y = cols["y"]
    sp = cols["spawned"] > 0.5

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    def build_split(seed_set: set[int], jitter_k: int) -> tuple[np.ndarray, np.ndarray, int, int]:
        in_split = np.isin(seeds, list(seed_set))
        neg_mask = in_split & (~sp)
        pos_mask = in_split & sp

        neg_x = np.stack(
            [
                (x[neg_mask] - 64.0) / 64.0,
                (y[neg_mask] - 64.0) / 64.0,
                np.minimum(rc[neg_mask] / 16.0, 1.5),
                diff[neg_mask] / 3.0,
            ],
            axis=1,
        )

        # Uniform disk radius 10 importance sampling clipped to [0, 128]^2.
        bx = x[pos_mask]
        by = y[pos_mask]
        brc = rc[pos_mask]
        bdiff = diff[pos_mask]
        n_b = len(bx)
        ang = rng.uniform(0.0, 2.0 * math.pi, size=(n_b, jitter_k))
        rad = 10.0 * np.sqrt(rng.uniform(0.0, 1.0, size=(n_b, jitter_k)))
        jx = np.repeat(bx[:, None], jitter_k, axis=1) + rad * np.cos(ang)
        jy = np.repeat(by[:, None], jitter_k, axis=1) + rad * np.sin(ang)
        jrc = np.repeat(brc[:, None], jitter_k, axis=1)
        jdiff = np.repeat(bdiff[:, None], jitter_k, axis=1)
        keep = (jx >= 0.0) & (jx <= 128.0) & (jy >= 0.0) & (jy <= 128.0)

        pos_x = np.stack(
            [
                (jx[keep] - 64.0) / 64.0,
                (jy[keep] - 64.0) / 64.0,
                np.minimum(jrc[keep] / 16.0, 1.5),
                jdiff[keep] / 3.0,
            ],
            axis=1,
        )

        all_x = np.concatenate([neg_x, pos_x], axis=0)
        all_y = np.concatenate([np.zeros(len(neg_x)), np.ones(len(pos_x))], axis=0)
        return all_x, all_y, len(pos_x), len(neg_x)

    jitter_k = 32
    x_tr_np, y_tr_np, n_pos_tr, n_neg_tr = build_split(TRAIN_SEEDS, jitter_k=jitter_k)
    x_va_np, y_va_np, n_pos_va, n_neg_va = build_split(VAL_SEEDS, jitter_k=jitter_k)

    pos_idx = np.flatnonzero(y_tr_np > 0.5)
    neg_idx = np.flatnonzero(y_tr_np <= 0.5)
    neg_rc16_idx = np.flatnonzero((y_tr_np <= 0.5) & (x_tr_np[:, 2] >= 0.99))

    x_tr = torch.from_numpy(x_tr_np).float()
    y_tr = torch.from_numpy(y_tr_np).float()
    x_va = torch.from_numpy(x_va_np).float()

    # Stage A: balanced 50/50 BCE teacher (4 -> 32 -> 16 -> 1 ReLU).
    teacher = build_mlp([4, 32, 16, 1], activation="relu")
    opt_t = torch.optim.Adam(teacher.parameters(), lr=5e-3)
    sched_t = torch.optim.lr_scheduler.CosineAnnealingLR(opt_t, T_max=80, eta_min=1e-4)
    best_teacher_auc = -1.0
    best_teacher_state = {k: v.clone() for k, v in teacher.state_dict().items()}
    for ep in range(80):
        teacher.train()
        half = 2048
        for _ in range(max(4, len(pos_idx) // half)):
            pi = rng.choice(pos_idx, size=half, replace=(len(pos_idx) < half))
            ni = rng.choice(neg_idx, size=half, replace=(len(neg_idx) < half))
            idx = np.concatenate([pi, ni])
            loss = F.binary_cross_entropy_with_logits(teacher(x_tr[idx]).squeeze(1), y_tr[idx])
            opt_t.zero_grad()
            loss.backward()
            opt_t.step()
        sched_t.step()
        if (ep + 1) % 10 == 0:
            teacher.eval()
            with torch.no_grad():
                auc = auroc(teacher(x_va).squeeze(1).numpy(), y_va_np)
            if auc > best_teacher_auc:
                best_teacher_auc = auc
                best_teacher_state = {k: v.clone() for k, v in teacher.state_dict().items()}

    teacher.load_state_dict(best_teacher_state)
    teacher.eval()

    # Exact Bayes density-ratio scale factor -> calibrated birth rate per frame inside disk(r=10).
    a_disk = math.pi * 100.0
    a_box = 128.0 * 128.0
    rate_factor = (n_pos_tr / max(1, n_neg_tr)) * (4.0 * a_disk) / (float(jitter_k) * a_box)

    with torch.no_grad():
        t_rates_tr = (torch.exp(teacher(x_tr).squeeze(1).clamp(max=15.0)) * rate_factor).clamp(0.0, 0.25)
        t_rates_va = (torch.exp(teacher(x_va).squeeze(1).clamp(max=15.0)) * rate_factor).clamp(0.0, 0.25)

    # Scale targets by 10000 during MSE fit so gradients remain crisp, then divide output linear weights by 10000.
    scale = 10000.0
    y_dist_tr = scale * t_rates_tr - torch.where(
        t_rates_tr < 3e-5, torch.full_like(t_rates_tr, 0.25), torch.zeros_like(t_rates_tr)
    )

    spawn_net = build_mlp([4, 16, 1], activation="relu")
    opt_s = torch.optim.Adam(spawn_net.parameters(), lr=8e-3)
    sched_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s, T_max=150, eta_min=1e-4)
    best_rate_mse = float("inf")
    best_s_state = {k: v.clone() for k, v in spawn_net.state_dict().items()}
    rc16_pool = neg_rc16_idx if len(neg_rc16_idx) > 0 else neg_idx
    for ep in range(150):
        spawn_net.train()
        q = 1024
        for _ in range(max(6, len(pos_idx) // (2 * q))):
            pi = rng.choice(pos_idx, size=2 * q, replace=(len(pos_idx) < 2 * q))
            ni1 = rng.choice(neg_idx, size=q, replace=(len(neg_idx) < q))
            ni2 = rng.choice(rc16_pool, size=q, replace=(len(rc16_pool) < q))
            idx = np.concatenate([pi, ni1, ni2])
            pred = spawn_net(x_tr[idx]).squeeze(1)
            loss = F.mse_loss(pred, y_dist_tr[idx])
            opt_s.zero_grad()
            loss.backward()
            opt_s.step()
        sched_s.step()
        if (ep + 1) % 10 == 0:
            spawn_net.eval()
            with torch.no_grad():
                p_va = (spawn_net(x_va).squeeze(1) / scale).clamp(0.0, 0.25)
                vloss = float(F.mse_loss(p_va, t_rates_va).item())
            if vloss < best_rate_mse:
                best_rate_mse = vloss
                best_s_state = {k: v.clone() for k, v in spawn_net.state_dict().items()}

    spawn_net.load_state_dict(best_s_state)
    with torch.no_grad():
        last_lin = [m for m in spawn_net if isinstance(m, nn.Linear)][-1]
        last_lin.weight.div_(scale)
        last_lin.bias.div_(scale)

    spawn_net.eval()
    def clamped_rate(x_pos: float, y_pos: float, rc_val: float, diff_val: float) -> float:
        feat = torch.tensor(
            [[(x_pos - 64.0) / 64.0, (y_pos - 64.0) / 64.0, min(rc_val / 16.0, 1.5), diff_val / 3.0]],
            dtype=torch.float32,
        )
        raw = float(spawn_net(feat).item())
        return float(max(0.0, min(0.25, raw)))

    with torch.no_grad():
        va_raw = spawn_net(x_va).squeeze(1).numpy()
        va_clamped = np.clip(va_raw, 0.0, 0.25)
        val_auc_raw = auroc(va_raw, y_va_np)
        val_auc_clamped = auroc(va_clamped, y_va_np)
        edge_rates_rc16_d3 = {
            "left": clamped_rate(2.0, 64.0, 16.0, 3.0),
            "right": clamped_rate(126.0, 64.0, 16.0, 3.0),
            "top": clamped_rate(64.0, 2.0, 16.0, 3.0),
            "bottom": clamped_rate(64.0, 126.0, 16.0, 3.0),
        }
        center_rate_rc16_d3 = clamped_rate(64.0, 64.0, 16.0, 3.0)
        center_rate_rc0_d3 = clamped_rate(64.0, 64.0, 0.0, 3.0)
        edge_left_rc0_d3 = clamped_rate(2.0, 64.0, 0.0, 3.0)

    metrics: dict[str, object] = {
        "train_neg_rows": n_neg_tr,
        "train_pos_jitter_rows": n_pos_tr,
        "val_neg_rows": n_neg_va,
        "val_pos_jitter_rows": n_pos_va,
        "teacher_val_auroc": best_teacher_auc,
        "val_auroc": val_auc_clamped,
        "val_auroc_raw": val_auc_raw,
        "val_rate_mse": best_rate_mse,
        "edge_rates_rc16_d3": edge_rates_rc16_d3,
        "center_rate_rc16_d3": center_rate_rc16_d3,
        "center_rate_rc0_d3": center_rate_rc0_d3,
        "edge_left_rc0_d3": edge_left_rc0_d3,
    }
    return spawn_net, metrics


class DeepSetsTorch(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.enemy_enc = build_mlp([10, 32, 24], activation="relu")
        self.rect_enc = build_mlp([9, 24, 16], activation="relu")
        self.head = build_mlp([86, 32, 1], activation="relu")

    def forward_pool(
        self,
        net: nn.Sequential,
        feats: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = net(feats)  # (B9, M, W)
        m_f = mask.unsqueeze(-1).float()
        s = (h * m_f).sum(dim=1) / 8.0
        has_any = mask.any(dim=1, keepdim=True)
        h_masked = h.masked_fill(~mask.unsqueeze(-1), -1e9)
        mx = torch.where(has_any, h_masked.max(dim=1).values, torch.zeros_like(s))
        return mx, s

    def forward(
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


def load_decision_records(jsonl_path: Path) -> tuple[list[dict], list[dict]]:
    train_recs: list[dict] = []
    val_recs: list[dict] = []
    with jsonl_path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            s = int(rec["seed"])
            if s in TRAIN_SEEDS:
                train_recs.append(rec)
            elif s in VAL_SEEDS:
                val_recs.append(rec)
    return train_recs, val_recs


def collate_records(records: list[dict]) -> dict[str, torch.Tensor]:
    n = len(records)
    max_e = max(
        1,
        max(len(a["features"]["enemies"]) for r in records for a in r["actions"]),
    )
    max_r = max(
        1,
        max(len(a["features"]["rects"]) for r in records for a in r["actions"]),
    )
    glob = np.zeros((n, 9, 6), dtype=np.float32)
    e_feats = np.zeros((n, 9, max_e, 10), dtype=np.float32)
    e_mask = np.zeros((n, 9, max_e), dtype=bool)
    r_feats = np.zeros((n, 9, max_r, 9), dtype=np.float32)
    r_mask = np.zeros((n, 9, max_r), dtype=bool)
    base_cost = np.zeros((n, 9), dtype=np.float32)
    teacher_costs = np.zeros((n, 9), dtype=np.float32)
    teacher_act = np.zeros(n, dtype=np.int64)

    for i, rec in enumerate(records):
        teacher_costs[i] = np.array(rec["teacher_costs"], dtype=np.float32)
        teacher_act[i] = int(rec["teacher_action"])
        for ai, act in enumerate(rec["actions"]):
            fh = act["first_hit"]
            hit_term = (5000.0 - 50.0 * float(fh)) if fh is not None else 0.0
            mg = float(act["min_gap"])
            clear_term = 8.0 * math.exp(-mg / 3.0) if mg < 127.9 else 0.0
            base_cost[i, ai] = hit_term + clear_term + float(act["spawn_risk_sum"])
            glob[i, ai] = np.array(act["features"]["global"], dtype=np.float32)
            es = act["features"]["enemies"]
            if es:
                k = len(es)
                e_feats[i, ai, :k] = np.array(es, dtype=np.float32)
                e_mask[i, ai, :k] = True
            rs = act["features"]["rects"]
            if rs:
                k = len(rs)
                r_feats[i, ai, :k] = np.array(rs, dtype=np.float32)
                r_mask[i, ai, :k] = True

    return {
        "glob": torch.from_numpy(glob),
        "e_feats": torch.from_numpy(e_feats),
        "e_mask": torch.from_numpy(e_mask),
        "r_feats": torch.from_numpy(r_feats),
        "r_mask": torch.from_numpy(r_mask),
        "base_cost": torch.from_numpy(base_cost),
        "teacher_costs": torch.from_numpy(teacher_costs),
        "teacher_act": torch.from_numpy(teacher_act),
    }


def eval_deepsets_agreement(model: DeepSetsTorch, batch: dict[str, torch.Tensor]) -> dict[str, float]:
    model.eval()
    n = batch["glob"].shape[0]
    pred_all = []
    with torch.no_grad():
        for start in range(0, n, 256):
            end = min(n, start + 256)
            m = end - start
            me = int(batch["e_mask"][start:end].any(dim=(0, 1)).sum().item())
            me = max(1, me)
            mr = int(batch["r_mask"][start:end].any(dim=(0, 1)).sum().item())
            mr = max(1, mr)
            v = model(
                batch["glob"][start:end].reshape(m * 9, 6),
                batch["e_feats"][start:end, :, :me].reshape(m * 9, me, 10),
                batch["e_mask"][start:end, :, :me].reshape(m * 9, me),
                batch["r_feats"][start:end, :, :mr].reshape(m * 9, mr, 9),
                batch["r_mask"][start:end, :, :mr].reshape(m * 9, mr),
            ).reshape(m, 9)
            bias = torch.zeros_like(v)
            bias[:, 0] = 0.25
            pred_all.append(batch["base_cost"][start:end] + v + bias)
    pred = torch.cat(pred_all, dim=0)
    tc = batch["teacher_costs"]
    ta = batch["teacher_act"]
    pred_order = torch.argsort(pred, dim=1)
    top1 = float((pred_order[:, 0] == ta).float().mean().item())
    top2 = float(((pred_order[:, 0] == ta) | (pred_order[:, 1] == ta)).float().mean().item())
    # Spearman-like rank correlation over the 9 actions averaged per state
    r_p = torch.argsort(torch.argsort(pred, dim=1), dim=1).float() - 4.0
    r_t = torch.argsort(torch.argsort(tc, dim=1), dim=1).float() - 4.0
    denom = (r_p.pow(2).sum(dim=1) * r_t.pow(2).sum(dim=1)).sqrt().clamp(min=1e-6)
    rank_corr = float(((r_p * r_t).sum(dim=1) / denom).mean().item())
    return {"top1_agreement": top1, "top2_agreement": top2, "mean_rank_corr": rank_corr}


def train_deepsets_net(
    jsonl_path: Path, seed: int
) -> tuple[DeepSetsTorch, dict[str, float]]:
    train_recs, val_recs = load_decision_records(jsonl_path)
    tr_b = collate_records(train_recs)
    va_b = collate_records(val_recs)

    # Weight states with tight clearance (< 8 px) or any predicted hit 3x higher.
    min_gap_tr = tr_b["glob"][:, :, 5] * 32.0
    tight_tr = (min_gap_tr.min(dim=1).values < 8.0) | (tr_b["base_cost"] > 500.0).any(dim=1)
    state_w_tr = torch.where(tight_tr, torch.full((len(train_recs),), 3.0), torch.ones((len(train_recs),)))
    print(f"DeepSets dataset: {len(train_recs)} train ({int(tight_tr.sum().item())} tight/hit) / {len(val_recs)} val states")

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = DeepSetsTorch()
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    epochs = 60
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    n_tr = len(train_recs)
    best_top1 = -1.0
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    best_val_metrics: dict[str, float] = {}

    for _ep in range(epochs):
        model.train()
        order = torch.from_numpy(rng.permutation(n_tr)).long()
        for start in range(0, n_tr, 128):
            idx = order[start : start + 128]
            m = len(idx)
            v = model(
                tr_b["glob"][idx].reshape(m * 9, 6),
                tr_b["e_feats"][idx].reshape(m * 9, tr_b["e_feats"].shape[2], 10),
                tr_b["e_mask"][idx].reshape(m * 9, tr_b["e_mask"].shape[2]),
                tr_b["r_feats"][idx].reshape(m * 9, tr_b["r_feats"].shape[2], 9),
                tr_b["r_mask"][idx].reshape(m * 9, tr_b["r_mask"].shape[2]),
            ).reshape(m, 9)
            bias = torch.zeros_like(v)
            bias[:, 0] = 0.25
            pred = tr_b["base_cost"][idx] + v + bias
            tc = tr_b["teacher_costs"][idx]
            ta = tr_b["teacher_act"][idx]
            sw = state_w_tr[idx]

            tc_rel = (tc - tc.min(dim=1, keepdim=True).values).clamp(max=200.0)
            p_rel = pred - pred.min(dim=1, keepdim=True).values

            ce_vec = F.cross_entropy(-p_rel / 1.0, ta, reduction="none")
            t_probs = torch.softmax(-tc_rel / 18.0, dim=1)
            kl_vec = -(t_probs * torch.log_softmax(-p_rel / 2.5, dim=1)).sum(dim=1)

            safe = (tc < 500.0).float()
            safe_cnt = safe.sum(dim=1, keepdim=True).clamp(min=1.0)
            p_mean = (pred * safe).sum(dim=1, keepdim=True) / safe_cnt
            t_mean = (tc * safe).sum(dim=1, keepdim=True) / safe_cnt
            huber_vec = (
                F.huber_loss((pred - p_mean) * safe, ((tc - t_mean) / 8.0) * safe, delta=4.0, reduction="none").sum(dim=1)
                / safe_cnt.squeeze(1)
            )

            loss = ((ce_vec + 0.6 * kl_vec + 0.15 * huber_vec) * sw).sum() / sw.sum() + 1e-3 * (v ** 2).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()

        vm = eval_deepsets_agreement(model, va_b)
        if vm["top1_agreement"] > best_top1:
            best_top1 = vm["top1_agreement"]
            best_val_metrics = vm
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    tr_m = eval_deepsets_agreement(model, tr_b)
    with torch.no_grad():
        m_va = va_b["glob"].shape[0]
        vv = model(
            va_b["glob"].reshape(m_va * 9, 6),
            va_b["e_feats"].reshape(m_va * 9, va_b["e_feats"].shape[2], 10),
            va_b["e_mask"].reshape(m_va * 9, va_b["e_mask"].shape[2]),
            va_b["r_feats"].reshape(m_va * 9, va_b["r_feats"].shape[2], 9),
            va_b["r_mask"].reshape(m_va * 9, va_b["r_mask"].shape[2]),
        ).reshape(m_va, 9)
        v_spread = float((vv.max(dim=1).values - vv.min(dim=1).values).mean().item())
    metrics = {
        "train_states": len(train_recs),
        "val_states": len(val_recs),
        "train_top1_agreement": tr_m["top1_agreement"],
        "val_top1_agreement": best_val_metrics["top1_agreement"],
        "val_top2_agreement": best_val_metrics["top2_agreement"],
        "val_mean_rank_corr": best_val_metrics["mean_rank_corr"],
        "val_mean_v_spread": v_spread,
    }
    return model, metrics


def clamp_scalars(sc: dict[str, float]) -> dict[str, float]:
    return {
        k: float(min(SCALAR_BOUNDS[k][1], max(SCALAR_BOUNDS[k][0], sc[k])))
        for k in DEFAULT_SCALARS
    }


def mutate_scalars(sc: dict[str, float], rng: np.random.Generator, scale: float) -> dict[str, float]:
    out = dict(sc)
    for k, (lo, hi) in SCALAR_BOUNDS.items():
        if rng.random() > 0.65:
            continue
        if lo == 0.0:
            if out[k] <= 0.05 and rng.random() < 0.45:
                out[k] = abs(float(rng.normal(0.0, 0.15 * hi * scale)))
            else:
                out[k] = out[k] * math.exp(float(rng.normal(0.0, 0.25 * scale)))
        else:
            out[k] = out[k] * math.exp(float(rng.normal(0.0, 0.22 * scale)))
    return clamp_scalars(out)


def run_deepsets_es_batch(
    eval_bin: Path,
    model_path: Path,
    candidates: list[dict[str, float]],
    games: list[list[int]],
    max_frames: int,
    threads: int,
) -> dict:
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        cand_path = td_p / "cands.json"
        games_path = td_p / "games.json"
        cand_path.write_text(json.dumps(candidates))
        games_path.write_text(json.dumps(games))
        res = subprocess.run(
            [
                str(eval_bin),
                str(model_path),
                str(cand_path),
                str(games_path),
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--eval-bin", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary-out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1907)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--es-threads", type=int, default=12)
    args = parser.parse_args()

    torch.set_num_threads(max(1, args.threads))

    spawn_net, spawn_metrics = train_spawn_density_net(args.data_dir / "spawn_samples.csv", args.seed)
    print("SpawnDensityNet:", spawn_metrics)
    assert float(spawn_metrics["val_auroc"]) > 0.90, f"SpawnDensityNet AUROC gate failed: {spawn_metrics}"
    assert float(spawn_metrics["center_rate_rc16_d3"]) == 0.0 and float(spawn_metrics["center_rate_rc0_d3"]) == 0.0, (
        f"SpawnDensityNet center rate not 0: {spawn_metrics}"
    )
    edge_rates = spawn_metrics["edge_rates_rc16_d3"]
    assert isinstance(edge_rates, dict) and all(v > 0.0 for v in edge_rates.values()), (
        f"SpawnDensityNet edge rates not all > 0: {spawn_metrics}"
    )

    ds_net, ds_metrics = train_deepsets_net(args.data_dir / "deepsets_decisions.jsonl", args.seed + 1)
    print("DeepSetsValueNet:", ds_metrics)
    assert (
        ds_metrics["val_top1_agreement"] >= 0.52
        and ds_metrics["val_top2_agreement"] >= 0.72
        and ds_metrics["val_mean_rank_corr"] >= 0.80
    ), f"DeepSets agreement gate failed: {ds_metrics}"

    base_obj = json.loads(args.base_model.read_text())
    stage1_obj = copy.deepcopy(base_obj)
    stage1_obj.pop("spawn", None)
    stage1_obj.pop("utility_cost", None)
    stage1_obj["spawn_net"] = export_layers(spawn_net)
    stage1_obj["value_net"] = {
        "enemy_enc": export_layers(ds_net.enemy_enc),
        "rect_enc": export_layers(ds_net.rect_enc),
        "head": export_layers(ds_net.head),
        **DEFAULT_SCALARS,
    }

    # Check exact neural param count before ES
    neural_params = (
        count_json_params(stage1_obj["layers"])
        + 1
        + count_json_params(stage1_obj["collision"]["layers"])
        + count_json_params(stage1_obj["player_net"])
        + count_json_params(stage1_obj["kamikaze_rate_net"])
        + count_json_params(stage1_obj["rebound_net"])
        + count_json_params(stage1_obj["lifecycle_net"])
        + count_json_params(stage1_obj["rect_net"])
        + count_json_params(stage1_obj["spawn_net"])
        + count_json_params(stage1_obj["value_net"]["enemy_enc"])
        + count_json_params(stage1_obj["value_net"]["rect_enc"])
        + count_json_params(stage1_obj["value_net"]["head"])
    )
    assert neural_params == 17_196, f"unexpected Arm B neural_params={neural_params}"
    assert "spawn" not in stage1_obj

    # Stage-2 16-candidate scalar calibration ES on train seeds 30013..30018 (D2/D3 @ 18k)
    rng = np.random.default_rng(args.seed + 2)
    es_games = [[d, s] for d in (2, 3) for s in range(30013, 30019)]
    with tempfile.TemporaryDirectory() as td:
        stage1_path = Path(td) / "arm_b_stage1.json"
        stage1_path.write_text(json.dumps(stage1_obj))

        anchor1 = {
            **DEFAULT_SCALARS,
            "value_w": 1.0,
            "min_clear_w": 16.0,
            "min_clear_scale": 4.0,
            "switch_penalty": 0.15,
        }
        anchor2 = {
            **DEFAULT_SCALARS,
            "value_w": 2.0,
            "min_clear_w": 24.0,
            "min_clear_scale": 4.0,
            "switch_penalty": 0.15,
        }
        r1_cands = [
            dict(DEFAULT_SCALARS),
            anchor1,
            anchor2,
            mutate_scalars(anchor1, rng, 0.8),
            mutate_scalars(anchor1, rng, 0.8),
            mutate_scalars(anchor2, rng, 0.8),
            mutate_scalars(anchor2, rng, 0.8),
            mutate_scalars(DEFAULT_SCALARS, rng, 1.0),
        ]
        r1_res = run_deepsets_es_batch(
            args.eval_bin, stage1_path, r1_cands, es_games, 18_000, args.es_threads
        )
        r1_best_i = max(
            range(len(r1_cands)),
            key=lambda i: (
                r1_res["candidates"][i]["mean_frames"],
                r1_res["candidates"][i]["capped"],
                r1_res["candidates"][i]["min_frames"],
            ),
        )
        r1_winner = r1_cands[r1_best_i]
        print(
            f"Stage-2 ES R1 winner idx={r1_best_i}: mean={r1_res['candidates'][r1_best_i]['mean_frames']:.1f} "
            f"(default mean={r1_res['candidates'][0]['mean_frames']:.1f})"
        )

        r2_cands = [dict(r1_winner)] + [
            mutate_scalars(r1_winner, rng, 0.5) for _ in range(7)
        ]
        r2_res = run_deepsets_es_batch(
            args.eval_bin, stage1_path, r2_cands, es_games, 18_000, args.es_threads
        )
        r2_best_i = max(
            range(len(r2_cands)),
            key=lambda i: (
                r2_res["candidates"][i]["mean_frames"],
                r2_res["candidates"][i]["capped"],
                r2_res["candidates"][i]["min_frames"],
            ),
        )
        final_scalars = r2_cands[r2_best_i]
        print(
            f"Stage-2 ES R2 winner idx={r2_best_i}: mean={r2_res['candidates'][r2_best_i]['mean_frames']:.1f} "
            f"cap={r2_res['candidates'][r2_best_i]['capped']}/{r2_res['candidates'][r2_best_i]['games']}"
        )

    final_obj = copy.deepcopy(stage1_obj)
    final_obj["value_net"].update(final_scalars)
    assert "spawn" not in final_obj

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(final_obj))
    print(f"wrote {args.out} ({args.out.stat().st_size} bytes, {neural_params} neural params)")

    summary = {
        "train_seeds": sorted(TRAIN_SEEDS),
        "internal_val_seeds": sorted(VAL_SEEDS),
        "es_calibration_seeds": list(range(30013, 30019)),
        "neural_params": neural_params,
        "scalar_params": len(DEFAULT_SCALARS),
        "spawn_net": spawn_metrics,
        "value_net": ds_metrics,
        "es_round1": [
            {
                "index": i,
                "mean_frames": r1_res["candidates"][i]["mean_frames"],
                "min_frames": r1_res["candidates"][i]["min_frames"],
                "capped": r1_res["candidates"][i]["capped"],
                "scalars": r1_cands[i],
            }
            for i in range(len(r1_cands))
        ],
        "es_round2": [
            {
                "index": i,
                "mean_frames": r2_res["candidates"][i]["mean_frames"],
                "min_frames": r2_res["candidates"][i]["min_frames"],
                "capped": r2_res["candidates"][i]["capped"],
                "scalars": r2_cands[i],
            }
            for i in range(len(r2_cands))
        ],
        "final_scalars": final_scalars,
    }
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(summary, indent=2))
    print(f"wrote {args.summary_out}")


if __name__ == "__main__":
    main()
