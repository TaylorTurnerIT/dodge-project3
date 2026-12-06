"""Train the 5 Tier 1 neural modules from black-box traces and export specialist_tier1_events.json."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

VAL_SEEDS = {30011, 30012}

# Exact 2D Dihedral Group D4 orthogonal matrices (shared with hnn/physics.py).
D4_MATRICES = torch.tensor(
    [
        [[1.0, 0.0], [0.0, 1.0]],
        [[-1.0, 0.0], [0.0, 1.0]],
        [[1.0, 0.0], [0.0, -1.0]],
        [[-1.0, 0.0], [0.0, -1.0]],
        [[0.0, 1.0], [1.0, 0.0]],
        [[0.0, -1.0], [1.0, 0.0]],
        [[0.0, 1.0], [-1.0, 0.0]],
        [[0.0, -1.0], [-1.0, 0.0]],
    ],
    dtype=torch.float32,
)


def build_mlp(widths: list[int], activation: str = "tanh") -> nn.Sequential:
    """Create a Tanh or ReLU MLP with a linear output layer."""
    mods: list[nn.Module] = []
    act_cls = nn.ReLU if activation == "relu" else nn.Tanh
    for idx in range(len(widths) - 1):
        mods.append(nn.Linear(widths[idx], widths[idx + 1]))
        if idx + 2 < len(widths):
            mods.append(act_cls())
    return nn.Sequential(*mods)


def export_layers(net: nn.Sequential) -> list[dict]:
    """Serialize linear layers cleanly to hnnplan JSON format."""
    mods = list(net)
    exported = []
    for idx, mod in enumerate(mods):
        if isinstance(mod, nn.Linear):
            entry: dict = {
                "weights": mod.weight.detach().double().tolist(),
                "bias": mod.bias.detach().double().tolist(),
            }
            if idx + 1 < len(mods) and isinstance(mods[idx + 1], nn.ReLU):
                entry["activation"] = "relu"
            exported.append(entry)
    return exported


def count_json_params(layers: list[dict]) -> int:
    return sum(len(row) for layer in layers for row in layer["weights"]) + sum(
        len(layer["bias"]) for layer in layers
    )


def load_csv(path: Path) -> dict[str, np.ndarray]:
    cols: dict[str, list[float]] = defaultdict(list)
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            for k, v in row.items():
                cols[k].append(float(v))
    return {k: np.asarray(v, dtype=np.float32) for k, v in cols.items()}


def balanced_indices(
    buckets: np.ndarray, target_size: int, rng: np.random.Generator
) -> np.ndarray:
    """Sample balanced indices across non-empty discrete strata."""
    unique_buckets = np.unique(buckets)
    per_bucket = max(1, target_size // max(1, len(unique_buckets)))
    picked = []
    for b in unique_buckets:
        idxs = np.flatnonzero(buckets == b)
        chosen = rng.choice(idxs, size=per_bucket, replace=len(idxs) < per_bucket)
        picked.append(chosen)
    merged = np.concatenate(picked)
    rng.shuffle(merged)
    return merged


def train_regression_mlp(
    widths: list[int],
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    epochs: int,
    batch_size: int,
    lr: float,
    beta: float,
    seed: int,
    train_buckets: np.ndarray | None = None,
    d4_player: bool = False,
    activation: str = "tanh",
    weight_decay: float = 1e-5,
    sample_cap: int = 48_000,
    use_mse: bool = False,
    transpose_rebound: bool = False,
) -> tuple[nn.Sequential, dict[str, float]]:
    """Train a regression MLP with AdamW + cosine decay and best val RMSE checkpoint."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = build_mlp(widths, activation=activation)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    best_rmse = float("inf")
    best_state = {k: v.clone() for k, v in net.state_dict().items()}
    n_train = len(x_train)
    sample_count = min(max(n_train, 8192), sample_cap)

    for _epoch in range(epochs):
        net.train()
        if train_buckets is not None:
            order_np = balanced_indices(train_buckets, sample_count, rng)
        else:
            order_np = rng.permutation(n_train)
        order = torch.from_numpy(order_np).long()
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            xb = x_train[idx]
            yb = y_train[idx]
            if transpose_rebound:
                swap = torch.rand(len(xb)) < 0.5
                if swap.any():
                    xb = xb.clone()
                    yb = yb.clone()
                    for a_i, b_i in ((0, 1), (3, 5), (4, 6), (8, 10), (9, 11)):
                        tmp = xb[swap, a_i].clone()
                        xb[swap, a_i] = xb[swap, b_i]
                        xb[swap, b_i] = tmp
                    tmp_y = yb[swap, 0].clone()
                    yb[swap, 0] = yb[swap, 1]
                    yb[swap, 1] = tmp_y
            if d4_player:
                t_ids = torch.randint(0, len(D4_MATRICES), (len(idx),))
                mats = D4_MATRICES[t_ids]
                xb = torch.cat(
                    [
                        torch.einsum("bij,bj->bi", mats, xb[:, 0:2]),
                        torch.einsum("bij,bj->bi", mats, xb[:, 2:4]),
                        torch.einsum("bij,bj->bi", mats, xb[:, 4:6]),
                    ],
                    dim=1,
                )
                yb = torch.cat(
                    [
                        torch.einsum("bij,bj->bi", mats, yb[:, 0:2]),
                        torch.einsum("bij,bj->bi", mats, yb[:, 2:4]),
                    ],
                    dim=1,
                )
            pred = net(xb)
            if use_mse:
                loss = nn.functional.mse_loss(pred, yb)
            else:
                loss = nn.functional.smooth_l1_loss(pred, yb, beta=beta)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

        net.eval()
        with torch.no_grad():
            v_pred = net(x_val)
            rmse = float(((v_pred - y_val) ** 2).mean().sqrt().item())
            if rmse < best_rmse:
                best_rmse = rmse
                best_state = {k: v.clone() for k, v in net.state_dict().items()}

    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        v_pred = net(x_val)
        mae = float((v_pred - y_val).abs().mean().item())
    return net, {"val_rmse": best_rmse, "val_mae": mae}


def train_mixed_mlp(
    widths: list[int],
    n_reg: int,
    x_train: torch.Tensor,
    y_reg_train: torch.Tensor,
    y_cls_train: torch.Tensor,
    x_val: torch.Tensor,
    y_reg_val: torch.Tensor,
    y_cls_val: torch.Tensor,
    epochs: int,
    batch_size: int,
    lr: float,
    beta: float,
    seed: int,
    train_buckets: np.ndarray,
    activation: str = "tanh",
    sample_cap: int = 40_000,
    use_mse: bool = False,
) -> tuple[nn.Sequential, dict[str, float]]:
    """Train a mixed continuous + binary-logit MLP with stratified batches."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = build_mlp(widths, activation=activation)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    best_score = float("inf")
    best_state = {k: v.clone() for k, v in net.state_dict().items()}
    sample_count = min(max(len(x_train), 12_000), sample_cap)

    for _epoch in range(epochs):
        net.train()
        order = torch.from_numpy(balanced_indices(train_buckets, sample_count, rng)).long()
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            out = net(x_train[idx])
            cls_loss = nn.functional.binary_cross_entropy_with_logits(
                out[:, n_reg:], y_cls_train[idx]
            )
            if use_mse:
                reg_loss = nn.functional.mse_loss(out[:, :n_reg], y_reg_train[idx])
                loss = 10.0 * reg_loss + cls_loss
            else:
                reg_loss = nn.functional.smooth_l1_loss(out[:, :n_reg], y_reg_train[idx], beta=beta)
                loss = reg_loss + cls_loss
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

        net.eval()
        with torch.no_grad():
            v_out = net(x_val)
            v_reg_rmse = float(((v_out[:, :n_reg] - y_reg_val) ** 2).mean().sqrt().item())
            v_cls_acc = float(
                ((torch.sigmoid(v_out[:, n_reg:]) > 0.5) == (y_cls_val > 0.5))
                .float()
                .mean()
                .item()
            )
            score = v_reg_rmse + (1.0 - v_cls_acc)
            if score < best_score:
                best_score = score
                best_state = {k: v.clone() for k, v in net.state_dict().items()}

    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        v_out = net(x_val)
        v_reg_rmse = float(((v_out[:, :n_reg] - y_reg_val) ** 2).mean().sqrt().item())
        per_bit = (
            ((torch.sigmoid(v_out[:, n_reg:]) > 0.5) == (y_cls_val > 0.5))
            .float()
            .mean(dim=0)
            .tolist()
        )
    return net, {
        "val_reg_rmse": v_reg_rmse,
        "val_cls_acc_mean": float(np.mean(per_bit)),
        "val_cls_acc_min": float(np.min(per_bit)),
    }


def _apply_rebound_transpose(xb: torch.Tensor, yb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    swap = torch.rand(len(xb)) < 0.5
    if not swap.any():
        return xb, yb
    xb = xb.clone()
    yb = yb.clone()
    for a_i, b_i in ((0, 1), (3, 5), (4, 6), (8, 10), (9, 11)):
        tmp = xb[swap, a_i].clone()
        xb[swap, a_i] = xb[swap, b_i]
        xb[swap, b_i] = tmp
    tmp_y = yb[swap, 0].clone()
    yb[swap, 0] = yb[swap, 1]
    yb[swap, 1] = tmp_y
    return xb, yb


def train_gated_event_mlp(
    widths: list[int],
    n_gated: int,
    n_reg_total: int,
    gate_cls_idx: int,
    x_train: torch.Tensor,
    y_reg_train: torch.Tensor,
    y_cls_train: torch.Tensor,
    x_val: torch.Tensor,
    y_reg_val: torch.Tensor,
    y_cls_val: torch.Tensor,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    train_buckets: np.ndarray,
    sample_cap: int,
    transpose_rebound: bool = False,
    un_gated_weight: float = 0.0,
    pos_weight: float = 5.0,
    neg_weight: float = 0.05,
    cls_val_penalty: float = 0.5,
) -> tuple[nn.Sequential, dict[str, float]]:
    """Train a gated continuous + binary-event MLP where out[n_reg_total + gate_cls_idx] gates out[:n_gated]."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = build_mlp(widths, activation="relu")
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    best_score = float("inf")
    best_state = {k: v.clone() for k, v in net.state_dict().items()}
    sample_count = min(max(len(x_train), 12_000), sample_cap)

    for _epoch in range(epochs):
        net.train()
        order = torch.from_numpy(balanced_indices(train_buckets, sample_count, rng)).long()
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            xb, yb_reg, yb_cls = x_train[idx], y_reg_train[idx], y_cls_train[idx]
            if transpose_rebound:
                xb, yb_reg = _apply_rebound_transpose(xb, yb_reg)
            out = net(xb)
            cls_loss = nn.functional.binary_cross_entropy_with_logits(
                out[:, n_reg_total:], yb_cls
            )
            pos_mask = yb_cls[:, gate_cls_idx] > 0.5
            loss = cls_loss
            if pos_mask.any():
                loss = loss + pos_weight * nn.functional.mse_loss(
                    out[pos_mask, :n_gated], yb_reg[pos_mask, :n_gated]
                )
            if (~pos_mask).any():
                loss = loss + neg_weight * nn.functional.mse_loss(
                    out[~pos_mask, :n_gated], yb_reg[~pos_mask, :n_gated]
                )
            if un_gated_weight > 0.0 and n_reg_total > n_gated:
                loss = loss + un_gated_weight * nn.functional.mse_loss(
                    out[:, n_gated:n_reg_total], yb_reg[:, n_gated:n_reg_total]
                )
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

        net.eval()
        with torch.no_grad():
            v_out = net(x_val)
            gate_on = (v_out[:, n_reg_total + gate_cls_idx : n_reg_total + gate_cls_idx + 1] > 0.0).float()
            pred_gated = v_out[:, :n_gated] * gate_on
            if n_reg_total > n_gated:
                pred_all = torch.cat([pred_gated, v_out[:, n_gated:n_reg_total]], dim=1)
            else:
                pred_all = pred_gated
            v_reg_rmse = float(((pred_all - y_reg_val) ** 2).mean().sqrt().item())
            v_cls_acc = float(
                ((torch.sigmoid(v_out[:, n_reg_total:]) > 0.5) == (y_cls_val > 0.5))
                .float()
                .mean(dim=0)
                .min()
                .item()
            )
            score = v_reg_rmse + cls_val_penalty * (1.0 - v_cls_acc)
            if score < best_score:
                best_score = score
                best_state = {k: v.clone() for k, v in net.state_dict().items()}

    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        v_out = net(x_val)
        gate_on = (v_out[:, n_reg_total + gate_cls_idx : n_reg_total + gate_cls_idx + 1] > 0.0).float()
        pred_gated = v_out[:, :n_gated] * gate_on
        if n_reg_total > n_gated:
            pred_all = torch.cat([pred_gated, v_out[:, n_gated:n_reg_total]], dim=1)
        else:
            pred_all = pred_gated
        v_reg_rmse = float(((pred_all - y_reg_val) ** 2).mean().sqrt().item())
        v_reg_mae = float((pred_all - y_reg_val).abs().mean().item())
        per_bit = (
            ((torch.sigmoid(v_out[:, n_reg_total:]) > 0.5) == (y_cls_val > 0.5))
            .float()
            .mean(dim=0)
            .tolist()
        )
    return net, {
        "val_rmse": v_reg_rmse,
        "val_mae": v_reg_mae,
        "val_cls_acc_mean": float(np.mean(per_bit)),
        "val_cls_acc_min": float(np.min(per_bit)),
    }


def eval_player_rollout36(
    net: nn.Sequential, val_states: list[tuple[float, float]] | None = None
) -> dict[str, float]:
    """Check 36-step open-loop rollout error across reachable grid cases and real val states."""
    errs = []
    coast_errs = []
    interior_coast_errs = []
    val_errs = []
    net.eval()
    dtype = next(net.parameters()).dtype
    with torch.no_grad():
        for p0 in (16.0, 64.0, 112.0):
            for v0 in (-1.5, -0.5, 0.0, 0.5, 1.5):
                pt, vt = p0, v0
                pm, vm = p0, v0
                for _ in range(36):
                    vt = 0.8 * vt
                    pt = min(125.0, max(2.0, pt + vt))
                    dp, dv = net(torch.tensor([[(pm - 64.0) / 64.0, vm / 3.0, 0.0]], dtype=dtype))[0].tolist()
                    pm += dp
                    vm += dv
                    interior_coast_errs.append(abs(pm - pt))
        for p0 in (2.0, 2.5, 4.0, 10.0, 64.0, 118.0, 124.5, 125.0):
            for v0 in (-2.5, -1.5, -0.5, 0.0, 0.5, 1.5, 2.5):
                # Exclude unphysical teleport corners at the arena walls moving strongly inward-out.
                if (p0 <= 4.0 and v0 > 0.5) or (p0 >= 123.0 and v0 < -0.5):
                    continue
                for a in (-1.0, 0.0, 1.0):
                    pt, vt = p0, v0
                    pm, vm = p0, v0
                    for _ in range(36):
                        vt = 0.8 * vt + 0.5 * a
                        pt = min(125.0, max(2.0, pt + vt))
                        dp, dv = net(torch.tensor([[(pm - 64.0) / 64.0, vm / 3.0, a]], dtype=dtype))[0].tolist()
                        pm += dp
                        vm += dv
                        e = abs(pm - pt)
                        errs.append(e)
                        if a == 0.0:
                            coast_errs.append(e)
        if val_states:
            for p0, v0 in val_states:
                for a in (-1.0, 0.0, 1.0):
                    pt, vt = p0, v0
                    pm, vm = p0, v0
                    for _ in range(36):
                        vt = 0.8 * vt + 0.5 * a
                        pt = min(125.0, max(2.0, pt + vt))
                        dp, dv = net(torch.tensor([[(pm - 64.0) / 64.0, vm / 3.0, a]], dtype=dtype))[0].tolist()
                        pm += dp
                        vm += dv
                        val_errs.append(abs(pm - pt))
    return {
        "rollout36_mean_px": float(np.mean(errs)),
        "rollout36_max_px": float(np.max(errs)),
        "grid_max_px": float(np.max(errs)),
        "coast_max_px": float(np.max(coast_errs)),
        "interior_coast_max_px": float(np.max(interior_coast_errs)),
        "val_rollout36_max_px": float(np.max(val_errs)) if val_errs else float(np.max(errs)),
    }


def _curve_at(points: list[list[float]], x: float) -> float:
    if x <= points[0][0]:
        return float(points[0][1])
    if x >= points[-1][0]:
        return float(points[-1][1])
    for w0, w1 in zip(points, points[1:]):
        if x <= w1[0]:
            t = (x - w0[0]) / max(w1[0] - w0[0], 1e-9)
            return float(w0[1] + t * (w1[1] - w0[1]))
    return float(points[-1][1])


def eval_rebound_audit(net: nn.Sequential, base: dict) -> dict[str, float]:
    """Direct post-training check on all 4 arena walls plus static/moving rect left-edge hits."""
    curve = base["bounce_curve"]["2"]
    gs = 1.6
    true_stat = _curve_at(curve["static"], gs)
    true_mov = _curve_at(curve["moving"], gs)

    def make_inp(
        x: float, y: float, vx: float, vy: float, rect: tuple[float, float, float, float, float, float] | None
    ) -> list[float]:
        size = 4.0
        if rect is None:
            has_r, sl, sr, st, sb, rm, rp = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        else:
            rx, ry, rw, rh, rm, prog = rect
            has_r = 1.0
            sl = max(-2.0, min(2.0, (rx - (x + vx)) / 8.0))
            sr = max(-2.0, min(2.0, ((x + vx + size) - (rx + rw)) / 8.0))
            st = max(-2.0, min(2.0, (ry - (y + vy)) / 8.0))
            sb = max(-2.0, min(2.0, ((y + vy + size) - (ry + rh)) / 8.0))
            rp = prog / 2.0
        return [
            vx,
            vy,
            1.0,
            max(-1.0, min(2.0, x / 8.0)),
            max(-1.0, min(2.0, (128.0 - x - size) / 8.0)),
            max(-1.0, min(2.0, y / 8.0)),
            max(-1.0, min(2.0, (128.0 - y - size) / 8.0)),
            has_r,
            sl,
            sr,
            st,
            sb,
            rm,
            gs / 3.0,
            0.0,
            1.0,
            0.0,
            rp,
        ]

    def eval_gated(inp: list[float]) -> tuple[float, float]:
        raw = net(torch.tensor([inp]))[0].tolist()
        if len(raw) >= 3 and raw[2] <= 0.0:
            return 0.0, 0.0
        return float(raw[0]), float(raw[1])

    net.eval()
    wall_errs: list[float] = []
    prewall_errs: list[float] = []
    with torch.no_grad():
        for x, y, vx, vy in [
            (-2.5, 64.0, -0.75, 0.0),
            (126.0, 64.0, 0.75, 0.0),
            (64.0, -2.5, 0.0, -0.75),
            (64.0, 126.0, 0.0, 0.75),
        ]:
            dvx, dvy = eval_gated(make_inp(x, y, vx, vy, None))
            err = ((vx + dvx - (-vx)) ** 2 + (vy + dvy - (-vy)) ** 2) ** 0.5
            wall_errs.append(float(err))
        for x, y, vx, vy in [
            (2.0, 64.0, -0.8, 0.2),
            (123.5, 64.0, 0.7, -0.1),
            (124.5, 64.0, 0.7, -0.1),
            (64.0, 2.0, 0.2, -0.8),
            (64.0, 123.5, -0.1, 0.7),
        ]:
            dvx, dvy = eval_gated(make_inp(x, y, vx, vy, None))
            prewall_errs.append(float((dvx ** 2 + dvy ** 2) ** 0.5))
        dvx_s, dvy_s = eval_gated(make_inp(37.0, 70.0, 1.0, 0.0, (40.0, 40.0, 64.0, 64.0, 0.0, 2.0)))
        dvx_m, dvy_m = eval_gated(make_inp(37.0, 70.0, 1.0, 0.0, (40.0, 40.0, 64.0, 64.0, 1.0, 2.0)))
    err_stat = (((1.0 + dvx_s) - (-true_stat)) ** 2 + dvy_s ** 2) ** 0.5
    err_mov = (((1.0 + dvx_m) - (-true_mov)) ** 2 + dvy_m ** 2) ** 0.5
    return {
        "wall_left_err": wall_errs[0],
        "wall_right_err": wall_errs[1],
        "wall_top_err": wall_errs[2],
        "wall_bottom_err": wall_errs[3],
        "max_wall_err": max(wall_errs),
        "max_prewall_err": max(prewall_errs),
        "rect_stat_bounce_err": float(err_stat),
        "rect_mov_bounce_err": float(err_mov),
        "max_rect_bounce_err": float(max(err_stat, err_mov)),
    }


def eval_rect_audit(net: nn.Sequential) -> dict[str, float]:
    """Check static charge-to-plateau, 510-frame late-plateau turn-off, narrow mover, and 36f drift."""
    net.eval()

    def make_inp(
        x: float, y: float, w: float, h: float, vx: float, vy: float, prog: float, trend: float, moving: float, age: float
    ) -> list[float]:
        return [
            x / 128.0,
            y / 128.0,
            w / 128.0,
            h / 128.0,
            vx / 4.0,
            vy / 4.0,
            0.0,
            0.0,
            prog / 2.0,
            trend,
            moving,
            min(age / 512.0, 1.5),
            0.0,
            0.0,
        ]

    def step_static(prog: float, trend: float, lethal: bool, lethal_age: int, steps: int) -> tuple[int, bool, bool]:
        lethal_steps = 0
        saw_lethal = lethal
        turned_off_after_lethal = False
        prog_dropped = False
        for _ in range(steps):
            age_val = float(lethal_age) if lethal else 0.0
            out = net(torch.tensor([make_inp(32.0, 32.0, 64.0, 64.0, 0.0, 0.0, prog, trend, 0.0, age_val)]))[0].tolist()
            was_lethal = lethal
            prev_prog = prog
            prog = min(2.0, max(0.0, prog + out[4]))
            actual_dprog = prog - prev_prog
            trend = 1.0 if actual_dprog > 0.010 else (-1.0 if actual_dprog < -0.010 else 0.0)
            lethal = out[5] > 0.0
            if was_lethal and not lethal:
                trend = -1.0
            if lethal:
                saw_lethal = True
                lethal_steps += 1
                lethal_age = (lethal_age + 1) if was_lethal else 1
            else:
                lethal_age = 0
                if saw_lethal:
                    turned_off_after_lethal = True
                    if prog < 1.98:
                        prog_dropped = True
        return lethal_steps, turned_off_after_lethal, prog_dropped

    drift_cases = [
        (63.3, 64.0, 16.0, 63.0, 0.7, 0.0, 2.0, 1.0),
        (47.7, 0.0, 16.0, 63.0, -0.7, 0.0, 2.0, 1.0),
        (0.0, 0.0, 52.0, 16.0, 0.0, 0.0, 2.0, 0.0),
        (50.0, -9.0, 2.0, 7.0, 0.0, 0.0, 2.0, 0.0),
    ]
    max_36f_drift = 0.0
    with torch.no_grad():
        charge_steps, _, _ = step_static(1.80, 1.0, False, 0, 36)
        late_steps, turned_off, prog_dropped = step_static(2.0, 0.0, True, 500, 25)
        narrow_out = net(
            torch.tensor([make_inp(32.0, 16.0, 24.0, 64.0, 0.7, 0.7, 2.0, 0.0, 1.0, 0.0)])
        )[0].tolist()
        narrow_dvy = abs(narrow_out[1]) if (len(narrow_out) < 7 or narrow_out[6] > 0.0) else 0.0
        for x, y, w, h, vx, vy, prog, mov in drift_cases:
            cx, cy, cvx, cvy = x, y, vx, vy
            age = 1.0 if mov < 0.5 else 0.0
            for _ in range(36):
                out = net(torch.tensor([make_inp(cx, cy, w, h, cvx, cvy, prog, 0.0, mov, age)]))[0].tolist()
                if len(out) < 7 or out[6] > 0.0:
                    cvx += out[0]
                    cvy += out[1]
                cx += cvx
                cy += cvy
                if mov < 0.5:
                    age += 1.0
            tx, ty = x + 36.0 * vx, y + 36.0 * vy
            max_36f_drift = max(max_36f_drift, ((cx - tx) ** 2 + (cy - ty) ** 2) ** 0.5)
    return {
        "charge_lethal_steps": float(charge_steps),
        "late_lethal_steps": float(late_steps),
        "turned_off_after_lethal": 1.0 if (turned_off and prog_dropped) else 0.0,
        "narrow_mover_abs_dvy": float(narrow_dvy),
        "max_36f_drift_px": float(max_36f_drift),
    }


def train_player_axis_net(
    p_data: dict[str, np.ndarray], seed: int
) -> tuple[nn.Sequential, dict[str, float]]:
    """Train 1D axis-shared ReLU PlayerDynamicsNet (3 -> 6 -> 2, 38 params) via FP64 IRLS + residual hinges."""
    del seed  # Deterministic closed-form IRLS/lstsq fit + deterministic FP64 Adam polish.
    tr_row, va_row = split_mask(p_data["seed"])
    p_all = np.concatenate([p_data["px"], p_data["py"]])
    v_all = np.concatenate([p_data["pvx"], p_data["pvy"]])
    a_all = np.concatenate([p_data["ax"], p_data["ay"]])
    dp_all = np.concatenate([p_data["px_next"] - p_data["px"], p_data["py_next"] - p_data["py"]])
    dv_all = np.concatenate([p_data["pvx_next"] - p_data["pvx"], p_data["pvy_next"] - p_data["pvy"]])
    tr = np.concatenate([tr_row, tr_row])
    va = np.concatenate([va_row, va_row])

    x_tr = torch.tensor(
        np.stack([(p_all[tr] - 64.0) / 64.0, v_all[tr] / 3.0, a_all[tr]], axis=1),
        dtype=torch.float64,
    )
    y_tr = torch.tensor(np.stack([dp_all[tr], dv_all[tr]], axis=1), dtype=torch.float64)
    x_va = torch.tensor(
        np.stack([(p_all[va] - 64.0) / 64.0, v_all[va] / 3.0, a_all[va]], axis=1),
        dtype=torch.float64,
    )
    y_va = torch.tensor(np.stack([dp_all[va], dv_all[va]], axis=1), dtype=torch.float64)

    # 1. Recover the dominant affine interior transition law via IRLS + inlier OLS.
    x_aug = torch.cat([x_tr, torch.ones(len(x_tr), 1, dtype=torch.float64)], dim=1)
    w_irls = torch.ones(len(x_tr), dtype=torch.float64)
    sol = torch.zeros(4, 2, dtype=torch.float64)
    for _ in range(15):
        sw = w_irls.sqrt().unsqueeze(1)
        sol = torch.linalg.lstsq(x_aug * sw, y_tr * sw).solution
        res = (y_tr - x_aug @ sol).abs().max(dim=1).values
        w_irls = 1.0 / torch.clamp(res, min=1e-4)
    inlier = (y_tr - x_aug @ sol).abs().max(dim=1).values <= 1e-3
    sol = torch.linalg.lstsq(x_aug[inlier], y_tr[inlier]).solution
    w_skip = sol[:3].T
    b_skip = sol[3]
    res_tr = y_tr - (x_tr @ w_skip.T + b_skip)

    # 2. Recover the two ReLU clamping hinges directly from outlier residuals.
    pos_mask = res_tr[:, 0] > 1e-3
    neg_mask = res_tr[:, 0] < -1e-3
    assert int(pos_mask.sum()) > 10 and int(neg_mask.sum()) > 10, "insufficient wall-clamp samples"
    sol_pos = torch.linalg.lstsq(x_aug[pos_mask], res_tr[pos_mask, 0:1]).solution.squeeze(1)
    sol_neg = torch.linalg.lstsq(x_aug[neg_mask], (-res_tr[neg_mask, 0:1])).solution.squeeze(1)

    # 3. Fold affine (+skip / -skip) + 2 boundary hinges into standard 3 -> 6 -> 2 ReLU MLP (38 params).
    net = build_mlp([3, 6, 2], activation="relu").double()
    with torch.no_grad():
        net[0].weight.zero_()
        net[0].bias.zero_()
        net[2].weight.zero_()
        net[2].bias.copy_(b_skip)
        net[0].weight[0:2] = w_skip
        net[2].weight[0, 0] = 1.0
        net[2].weight[1, 1] = 1.0
        net[0].weight[2:4] = -w_skip
        net[2].weight[0, 2] = -1.0
        net[2].weight[1, 3] = -1.0
        net[0].weight[4] = sol_pos[:3]
        net[0].bias[4] = sol_pos[3]
        net[2].weight[0, 4] = 1.0
        net[0].weight[5] = sol_neg[:3]
        net[0].bias[5] = sol_neg[3]
        net[2].weight[0, 5] = -1.0

    # 4. Polish end-to-end with 100 steps of FP64 Adam.
    opt = torch.optim.Adam(net.parameters(), lr=1e-5)
    with torch.no_grad():
        best_rmse = float(((net(x_va) - y_va) ** 2).mean().sqrt().item())
        best_state = {k: v.clone() for k, v in net.state_dict().items()}
    for _step in range(100):
        net.train()
        loss = nn.functional.mse_loss(net(x_tr), y_tr)
        opt.zero_grad()
        loss.backward()
        opt.step()
        net.eval()
        with torch.no_grad():
            rmse = float(((net(x_va) - y_va) ** 2).mean().sqrt().item())
            if rmse < best_rmse:
                best_rmse = rmse
                best_state = {k: v.clone() for k, v in net.state_dict().items()}

    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        mae = float((net(x_va) - y_va).abs().mean().item())
    va_indices = np.flatnonzero(va)
    stride = max(1, len(va_indices) // 100)
    val_states = [
        (float(p_all[idx]), float(v_all[idx]))
        for idx in va_indices[::stride][:100]
    ]
    metrics = {"val_rmse": best_rmse, "val_mae": mae}
    metrics.update(eval_player_rollout36(net, val_states=val_states))
    return net, metrics


def split_mask(seeds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    is_val = np.isin(seeds.astype(int), list(VAL_SEEDS))
    return ~is_val, is_val


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--metrics-out", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=1907)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--only-rect-from",
        type=Path,
        default=None,
        help="Load player/kamikaze/rebound/lifecycle nets and prior metrics, retrain only RectDynamicsNet",
    )
    parser.add_argument(
        "--only-player-from",
        type=Path,
        default=None,
        help="Load kamikaze/rebound/lifecycle/rect nets and prior metrics, retrain only PlayerDynamicsNet",
    )
    args = parser.parse_args()
    if args.only_rect_from is not None and args.only_player_from is not None:
        raise ValueError("--only-rect-from and --only-player-from cannot both be set")

    torch.set_num_threads(max(1, args.threads))
    base = json.loads(args.base_model.read_text())

    prev_path = args.only_rect_from or args.only_player_from
    prev_model = json.loads(prev_path.read_text()) if prev_path is not None else {}
    prev_summary = (
        json.loads(args.metrics_out.read_text())
        if prev_path is not None and args.metrics_out is not None and args.metrics_out.exists()
        else {}
    )
    prev_modules = prev_summary.get("modules", {})
    prev_rows = dict(prev_summary.get("row_counts", {}))

    if args.only_rect_from is not None:
        p_metrics = prev_modules["player_net"]
        p_layers = prev_model["player_net"]
    else:
        # 1. PlayerDynamicsNet (axis-shared 3 -> 6 -> 2 ReLU, 38 params)
        p_data = load_csv(args.data_dir / "player.csv")
        p_net, p_metrics = train_player_axis_net(p_data, args.seed)
        print("PlayerDynamicsNet:", p_metrics)
        p_layers = export_layers(p_net)
        prev_rows["player"] = int(len(p_data["px"]))

    if prev_path is not None:
        k_metrics = prev_modules["kamikaze_rate_net"]
        rb_metrics = prev_modules["rebound_net"]
        lc_metrics = prev_modules["lifecycle_net"]
        k_layers = prev_model["kamikaze_rate_net"]
        rb_layers = prev_model["rebound_net"]
        lc_layers = prev_model["lifecycle_net"]
    else:

        # 2. KamikazeRateNet (5 -> 16 -> 16 -> 1, 385 params)
        k_data = load_csv(args.data_dir / "kamikaze_rate.csv")
        k_rel = k_data["rate"] / np.maximum(k_data["global_rate"], 1e-6)
        k_x = np.stack(
            [
                k_data["dx"] / 64.0,
                k_data["dy"] / 64.0,
                k_data["dist"] / 64.0,
                k_rel,
                np.ones_like(k_rel),
            ],
            axis=1,
        )
        k_y = ((k_data["rate_next"] - k_data["rate"]) / np.maximum(k_data["global_rate"], 1e-6))[
            :, None
        ]
        tr, va = split_mask(k_data["seed"])
        k_bucket = np.where(k_rel < 0.0, 0, np.where(k_data["dist"] <= 25.0, 1, np.where(k_rel < 0.99, 2, 3)))
        k_net, k_metrics = train_regression_mlp(
            [5, 16, 16, 1],
            torch.from_numpy(k_x[tr]),
            torch.from_numpy(k_y[tr]),
            torch.from_numpy(k_x[va]),
            torch.from_numpy(k_y[va]),
            epochs=120,
            batch_size=256,
            lr=3e-3,
            beta=0.002,
            seed=args.seed + 1,
            train_buckets=k_bucket[tr],
        )
        print("KamikazeRateNet:", k_metrics)
        k_layers = export_layers(k_net)
        prev_rows["kamikaze_rate"] = int(len(k_x))

        # 3. ReboundNet (18 -> 48 -> 48 -> 3, 3,411 params with learned bounce gate)
        rb_data = load_csv(args.data_dir / "rebound.csv")
        rb_x = np.stack([rb_data[f"f{i}"] for i in range(18)], axis=1)
        rb_y = np.stack([rb_data["dvx"], rb_data["dvy"]], axis=1)
        tr, va = split_mask(rb_data["seed"])
        rb_has_r = rb_data["f7"] > 0.5
        rb_moving = rb_data["f12"] > 0.5
        rb_prog = rb_data["f17"]
        rb_min_w = np.minimum(
            np.minimum(rb_data["f3"], rb_data["f4"]),
            np.minimum(rb_data["f5"], rb_data["f6"]),
        )
        rb_dv = np.hypot(rb_y[:, 0], rb_y[:, 1])
        rb_cls = (rb_dv >= 0.05).astype(np.float32)[:, None]
        rb_bucket = np.full(len(rb_x), 9, dtype=int)
        rb_bucket[rb_has_r & (rb_dv < 0.05)] = 3
        rb_bucket[rb_has_r & rb_moving & (rb_prog < 0.999)] = 1
        rb_bucket[rb_has_r & rb_moving & (rb_prog >= 0.999) & (rb_dv >= 0.05)] = 0
        rb_bucket[rb_has_r & (~rb_moving) & (rb_dv >= 0.05)] = 2
        rb_bucket[(~rb_has_r) & (rb_dv < 0.05) & (rb_min_w <= 0.08)] = 8
        rb_bucket[(~rb_has_r) & (rb_dv < 0.05) & (rb_min_w > 0.08)] = 9
        toward_wall_nob = (~rb_has_r) & (rb_dv < 0.05) & (
            ((rb_data["f3"] <= 0.25) & (rb_data["f0"] < -0.05))
            | ((rb_data["f4"] <= 0.25) & (rb_data["f0"] > 0.05))
            | ((rb_data["f5"] <= 0.25) & (rb_data["f1"] < -0.05))
            | ((rb_data["f6"] <= 0.25) & (rb_data["f1"] > 0.05))
        )
        rb_bucket[toward_wall_nob] = 10
        rb_bucket[(~rb_has_r) & (rb_data["f3"] <= -0.24) & (rb_y[:, 0] > 0.05)] = 4
        rb_bucket[(~rb_has_r) & (rb_data["f4"] <= -0.12) & (rb_y[:, 0] < -0.05)] = 5
        rb_bucket[(~rb_has_r) & (rb_data["f5"] <= -0.24) & (rb_y[:, 1] > 0.05)] = 6
        rb_bucket[(~rb_has_r) & (rb_data["f6"] <= -0.12) & (rb_y[:, 1] < -0.05)] = 7
        print("  Rebound train bucket counts:", [int(np.sum(rb_bucket[tr] == k)) for k in range(11)])
        rb_net, rb_metrics = train_gated_event_mlp(
            [18, 48, 48, 3],
            2,
            2,
            0,
            torch.from_numpy(rb_x[tr]),
            torch.from_numpy(rb_y[tr]),
            torch.from_numpy(rb_cls[tr]),
            torch.from_numpy(rb_x[va]),
            torch.from_numpy(rb_y[va]),
            torch.from_numpy(rb_cls[va]),
            epochs=240,
            batch_size=512,
            lr=3e-3,
            seed=args.seed + 2,
            train_buckets=rb_bucket[tr],
            sample_cap=110_000,
            transpose_rebound=True,
            pos_weight=5.0,
            neg_weight=0.05,
            cls_val_penalty=0.5,
        )
        with torch.no_grad():
            rb_val_raw = rb_net(torch.from_numpy(rb_x[va])).numpy()
        rb_val_pred = rb_val_raw[:, :2] * (rb_val_raw[:, 2:3] > 0.0)
        rb_val_true = rb_y[va]
        rb_va_has_r = rb_has_r[va]
        rb_va_moving = rb_moving[va]
        rb_va_prog = rb_prog[va]
        rb_va_dv = np.hypot(rb_val_true[:, 0], rb_val_true[:, 1])

        def regime_rmse(mask: np.ndarray) -> float:
            return float(np.sqrt(np.mean((rb_val_pred[mask] - rb_val_true[mask]) ** 2)))

        rb_metrics.update(
            {
                "bounce_cls_acc": rb_metrics["val_cls_acc_min"],
                "rect_mov_prog1_rmse": regime_rmse(rb_va_has_r & rb_va_moving & (rb_va_prog >= 0.999)),
                "rect_mov_prog_lt1_rmse": regime_rmse(rb_va_has_r & rb_va_moving & (rb_va_prog < 0.999)),
                "rect_stat_rmse": regime_rmse(rb_va_has_r & (~rb_va_moving)),
                "wall_bounce_rmse": regime_rmse((~rb_va_has_r) & (rb_va_dv >= 0.05)),
                "wall_nobounce_rmse": regime_rmse((~rb_va_has_r) & (rb_va_dv < 0.05)),
            }
        )
        rb_metrics.update(eval_rebound_audit(rb_net, base))
        print("ReboundNet:", rb_metrics)
        rb_layers = export_layers(rb_net)
        prev_rows["rebound"] = int(len(rb_x))

        # 4. LifecycleNet (8 -> 24 -> 16 -> 6, 718 params)
        lc_data = load_csv(args.data_dir / "lifecycle.csv")
        lc_x = np.stack(
            [
                lc_data["size"] / 30.0,
                lc_data["growing"],
                lc_data["dying"],
                lc_data["delay"],
                lc_data["kind"],
                lc_data["blast"],
                lc_data["pair_collided"],
                lc_data["rect_lethal_ov"],
            ],
            axis=1,
        )
        lc_reg = lc_data["delta_size"][:, None]
        lc_cls = np.stack(
            [
                lc_data["next_growing"],
                lc_data["next_alive"],
                lc_data["next_dying"],
                lc_data["next_delay"],
                lc_data["spawn_blast"],
            ],
            axis=1,
        )
        tr, va = split_mask(lc_data["seed"])
        lc_edge = (
            (lc_data["blast"] > 0.5)
            & ((lc_data["size"] >= 28.5) | (lc_data["size"] <= 1.5))
        ).astype(int)
        lc_bucket = (
            lc_data["blast"].astype(int) * 64
            + lc_edge * 32
            + lc_data["growing"].astype(int) * 16
            + lc_data["dying"].astype(int) * 8
            + lc_data["delay"].astype(int) * 4
            + lc_data["kind"].astype(int) * 2
            + lc_data["pair_collided"].astype(int)
            + lc_data["rect_lethal_ov"].astype(int) * 128
        )
        lc_net, lc_metrics = train_mixed_mlp(
            [8, 24, 16, 6],
            1,
            torch.from_numpy(lc_x[tr]),
            torch.from_numpy(lc_reg[tr]),
            torch.from_numpy(lc_cls[tr]),
            torch.from_numpy(lc_x[va]),
            torch.from_numpy(lc_reg[va]),
            torch.from_numpy(lc_cls[va]),
            epochs=140,
            batch_size=256,
            lr=3e-3,
            beta=0.05,
            seed=args.seed + 3,
            train_buckets=lc_bucket[tr],
        )
        print("LifecycleNet:", lc_metrics)
        lc_layers = export_layers(lc_net)
        prev_rows["lifecycle"] = int(len(lc_x))

    if args.only_player_from is not None:
        rc_metrics = prev_modules["rect_net"]
        rc_layers = prev_model["rect_net"]
    else:
        # 5. RectDynamicsNet (14 -> 32 -> 32 -> 7 ReLU, 1,767 params with learned accel gate)
        rc_data = load_csv(args.data_dir / "rects.csv")
        rc_x = np.stack(
            [
                rc_data["x"] / 128.0,
                rc_data["y"] / 128.0,
                rc_data["w"] / 128.0,
                rc_data["h"] / 128.0,
                rc_data["vx"] / 4.0,
                rc_data["vy"] / 4.0,
                rc_data["vw"] / 4.0,
                rc_data["vh"] / 4.0,
                rc_data["progress"] / 2.0,
                rc_data["trend"],
                rc_data["moving"],
                np.minimum(rc_data["lethal_age"] / 512.0, 1.5),
                rc_data["osc_w"],
                rc_data["osc_h"],
            ],
            axis=1,
        )
        rc_reg = np.stack(
            [
                rc_data["dvx"],
                rc_data["dvy"],
                rc_data["dvw"],
                rc_data["dvh"],
                rc_data["dprogress"],
            ],
            axis=1,
        )
        tr, va = split_mask(rc_data["seed"])
        rc_mov = rc_data["moving"] > 0.5
        rc_prog = rc_data["progress"]
        rc_trend = rc_data["trend"]
        rc_age = rc_data["lethal_age"]
        rc_dprog = rc_data["dprogress"]
        rc_accel = (
            np.abs(rc_data["dvx"]) + np.abs(rc_data["dvy"]) + np.abs(rc_data["dvw"]) + np.abs(rc_data["dvh"])
        ) > 1e-4
        rc_cls = np.stack([rc_data["is_lethal"], rc_accel.astype(np.float32)], axis=1)
        rc_bucket = np.full(len(rc_x), 6, dtype=int)
        rc_st = ~rc_mov
        rc_bucket[rc_st & (rc_prog < 1.95) & (rc_dprog >= -1e-4)] = 0
        rc_bucket[rc_st & (rc_prog >= 1.95) & (rc_age < 480.0) & (rc_dprog >= -1e-4)] = 1
        rc_bucket[rc_st & (rc_prog >= 1.95) & (rc_age >= 480.0) & (rc_age <= 509.0) & (rc_dprog >= -1e-4)] = 2
        rc_bucket[rc_st & (rc_prog >= 1.95) & (rc_dprog < -1e-4)] = 3
        rc_bucket[rc_st & (rc_prog < 1.95) & (rc_dprog < -1e-4)] = 4
        rc_bucket[rc_mov & (~rc_accel)] = 5
        rc_bucket[rc_mov & rc_accel] = 6
        rc_bucket[rc_st & (rc_prog >= 1.90) & (rc_trend > 0.5) & (rc_dprog >= -1e-4)] = 7
        print("  Rect train bucket counts:", [int(np.sum(rc_bucket[tr] == k)) for k in range(8)])
        rc_net, rc_metrics = train_gated_event_mlp(
            [14, 32, 32, 7],
            4,
            5,
            1,
            torch.from_numpy(rc_x[tr]),
            torch.from_numpy(rc_reg[tr]),
            torch.from_numpy(rc_cls[tr]),
            torch.from_numpy(rc_x[va]),
            torch.from_numpy(rc_reg[va]),
            torch.from_numpy(rc_cls[va]),
            epochs=180,
            batch_size=512,
            lr=3e-3,
            seed=args.seed + 4,
            train_buckets=rc_bucket[tr],
            sample_cap=96_000,
            un_gated_weight=20.0,
            pos_weight=5.0,
            neg_weight=0.1,
            cls_val_penalty=2.0,
        )
        rc_metrics.update(eval_rect_audit(rc_net))
        print("RectDynamicsNet:", rc_metrics)
        rc_layers = export_layers(rc_net)
        prev_rows["rects"] = int(len(rc_x))

    # Assemble clean Tier 1.1 model JSON (no legacy hardcoded transition constants).
    tier1 = {
        "layers": base["layers"],
        "gamma": base["gamma"],
        "collision": base["collision"],
        "spawn": base["spawn"],
        "player_net": p_layers,
        "kamikaze_rate_net": k_layers,
        "rebound_net": rb_layers,
        "lifecycle_net": lc_layers,
        "rect_net": rc_layers,
    }

    param_counts = {
        "potential_net": count_json_params(tier1["layers"]),
        "gamma": 1,
        "collision_net": count_json_params(tier1["collision"]["layers"]),
        "player_net": count_json_params(tier1["player_net"]),
        "kamikaze_rate_net": count_json_params(tier1["kamikaze_rate_net"]),
        "rebound_net": count_json_params(tier1["rebound_net"]),
        "lifecycle_net": count_json_params(tier1["lifecycle_net"]),
        "rect_net": count_json_params(tier1["rect_net"]),
    }
    param_counts["total"] = sum(param_counts.values())
    assert param_counts["total"] == 12_498, f"unexpected param total: {param_counts}"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(tier1))
    print(f"wrote {args.out} ({args.out.stat().st_size} bytes, {param_counts['total']} neural params)")

    summary = {
        "train_seeds": list(range(30001, 30011)),
        "internal_val_seeds": sorted(VAL_SEEDS),
        "seed": args.seed,
        "param_counts": param_counts,
        "modules": {
            "player_net": p_metrics,
            "kamikaze_rate_net": k_metrics,
            "rebound_net": rb_metrics,
            "lifecycle_net": lc_metrics,
            "rect_net": rc_metrics,
        },
        "row_counts": {
            "player": prev_rows.get("player"),
            "kamikaze_rate": prev_rows.get("kamikaze_rate"),
            "rebound": prev_rows.get("rebound"),
            "lifecycle": prev_rows.get("lifecycle"),
            "rects": prev_rows.get("rects"),
        },
    }
    if args.metrics_out is not None:
        args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_out.write_text(json.dumps(summary, indent=2))
        print(f"wrote {args.metrics_out}")

    assert p_metrics["rollout36_mean_px"] < 0.005, f"PlayerDynamicsNet rollout36_mean_px failed gate: {p_metrics}"
    assert p_metrics["interior_coast_max_px"] < 0.005, f"PlayerDynamicsNet interior_coast_max_px failed gate: {p_metrics}"
    assert p_metrics["coast_max_px"] < 0.01, f"PlayerDynamicsNet coast_max_px failed gate: {p_metrics}"
    assert p_metrics["val_rollout36_max_px"] < 0.01, f"PlayerDynamicsNet val_rollout36_max_px failed gate: {p_metrics}"
    assert p_metrics["grid_max_px"] < 0.02, f"PlayerDynamicsNet grid_max_px failed gate: {p_metrics}"
    assert rb_metrics["max_wall_err"] < 0.12, f"ReboundNet wall check failed gate: {rb_metrics}"
    assert rb_metrics["max_rect_bounce_err"] < 0.20, f"ReboundNet rect bounce check failed gate: {rb_metrics}"
    assert rb_metrics["max_prewall_err"] < 0.01, f"ReboundNet pre-wall check failed gate: {rb_metrics}"
    assert rb_metrics["bounce_cls_acc"] > 0.985, f"ReboundNet bounce cls acc failed gate: {rb_metrics}"
    assert rc_metrics["turned_off_after_lethal"] > 0.5, f"RectDynamicsNet plateau turn-off failed gate: {rc_metrics}"
    assert 20.0 <= rc_metrics["charge_lethal_steps"] <= 30.0, f"RectDynamicsNet charge lethal failed gate: {rc_metrics}"
    assert 6.0 <= rc_metrics["late_lethal_steps"] <= 20.0, f"RectDynamicsNet late lethal failed gate: {rc_metrics}"
    assert rc_metrics["narrow_mover_abs_dvy"] < 0.01, f"RectDynamicsNet narrow mover failed gate: {rc_metrics}"
    assert rc_metrics["max_36f_drift_px"] < 0.05, f"RectDynamicsNet 36f drift failed gate: {rc_metrics}"


if __name__ == "__main__":
    main()
