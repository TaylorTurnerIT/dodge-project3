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
) -> tuple[nn.Sequential, dict[str, float]]:
    """Train a mixed continuous + binary-logit MLP with stratified batches."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = build_mlp(widths)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    best_score = float("inf")
    best_state = {k: v.clone() for k, v in net.state_dict().items()}
    sample_count = min(max(len(x_train), 12_000), 40_000)

    for _epoch in range(epochs):
        net.train()
        order = torch.from_numpy(balanced_indices(train_buckets, sample_count, rng)).long()
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            out = net(x_train[idx])
            reg_loss = nn.functional.smooth_l1_loss(out[:, :n_reg], y_reg_train[idx], beta=beta)
            cls_loss = nn.functional.binary_cross_entropy_with_logits(
                out[:, n_reg:], y_cls_train[idx]
            )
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


def eval_player_rollout36(net: nn.Sequential) -> dict[str, float]:
    """Check 36-step open-loop rollout error of 1D axis-shared PlayerDynamicsNet."""
    cases = [
        (64.0, 64.0, 0.0, 0.0, 1.0, 0.0),
        (64.0, 64.0, 0.0, 0.0, -1.0, 1.0),
        (5.0, 64.0, -1.5, 0.0, -1.0, 0.0),
        (122.0, 122.0, 1.5, 1.5, 1.0, 1.0),
        (2.0, 2.0, -2.0, -2.0, -1.0, 0.0),
        (2.0, 125.0, -1.0, 1.0, 1.0, -1.0),
        (125.0, 64.0, 2.0, 0.0, -1.0, 0.0),
    ]
    errs = []
    net.eval()
    with torch.no_grad():
        for px0, py0, vx0, vy0, ax, ay in cases:
            px_t, py_t, vx_t, vy_t = px0, py0, vx0, vy0
            px_m, py_m, vx_m, vy_m = px0, py0, vx0, vy0
            for _ in range(36):
                vx_t = 0.8 * vx_t + 0.5 * ax
                vy_t = 0.8 * vy_t + 0.5 * ay
                px_t = min(125.0, max(2.0, px_t + vx_t))
                py_t = min(125.0, max(2.0, py_t + vy_t))

                dx, dvx = net(torch.tensor([[(px_m - 64.0) / 64.0, vx_m / 3.0, ax]]))[0].tolist()
                dy, dvy = net(torch.tensor([[(py_m - 64.0) / 64.0, vy_m / 3.0, ay]]))[0].tolist()
                px_m += dx
                vx_m += dvx
                py_m += dy
                vy_m += dvy
                errs.append(((px_m - px_t) ** 2 + (py_m - py_t) ** 2) ** 0.5)
    return {
        "rollout36_mean_px": float(np.mean(errs)),
        "rollout36_max_px": float(np.max(errs)),
    }


def train_player_axis_net(
    p_data: dict[str, np.ndarray], seed: int
) -> tuple[nn.Sequential, dict[str, float]]:
    """Train 1D axis-shared ReLU PlayerDynamicsNet (3 -> 32 -> 2, 194 params) with MSE."""
    tr_row, va_row = split_mask(p_data["seed"])
    p_all = np.concatenate([p_data["px"], p_data["py"]])
    v_all = np.concatenate([p_data["pvx"], p_data["pvy"]])
    a_all = np.concatenate([p_data["ax"], p_data["ay"]])
    dp_all = np.concatenate([p_data["px_next"] - p_data["px"], p_data["py_next"] - p_data["py"]])
    dv_all = np.concatenate([p_data["pvx_next"] - p_data["pvx"], p_data["pvy_next"] - p_data["pvy"]])
    tr = np.concatenate([tr_row, tr_row])
    va = np.concatenate([va_row, va_row])

    x_all = np.stack([(p_all - 64.0) / 64.0, v_all / 3.0, a_all], axis=1)
    y_all = np.stack([dp_all, dv_all], axis=1)

    bucket = np.zeros(len(p_all), dtype=int)
    bucket[(p_all <= 10.0) | (p_all >= 117.0)] = 1
    bucket[(p_all <= 5.0) & ((v_all < 0.0) | (a_all < 0.0))] = 2
    bucket[(p_all >= 122.0) & ((v_all > 0.0) | (a_all > 0.0))] = 3

    x_tr = torch.from_numpy(x_all[tr])
    y_tr = torch.from_numpy(y_all[tr])
    x_va = torch.from_numpy(x_all[va])
    y_va = torch.from_numpy(y_all[va])
    b_tr = bucket[tr]
    idxs_by_b = [np.flatnonzero(b_tr == k) for k in range(4)]

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = build_mlp([3, 32, 2], activation="relu")
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=250, eta_min=1e-5)

    best_rmse = float("inf")
    best_state = {k: v.clone() for k, v in net.state_dict().items()}
    for _epoch in range(250):
        net.train()
        order_np = np.concatenate(
            [
                rng.choice(idxs_by_b[0], size=min(16_000, len(idxs_by_b[0])), replace=False),
                rng.choice(idxs_by_b[1], size=5333, replace=True),
                rng.choice(idxs_by_b[2], size=5333, replace=True),
                rng.choice(idxs_by_b[3], size=5334, replace=True),
            ]
        )
        rng.shuffle(order_np)
        order = torch.from_numpy(order_np).long()
        for start in range(0, len(order), 512):
            idx = order[start : start + 512]
            loss = nn.functional.mse_loss(net(x_tr[idx]), y_tr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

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
    metrics = {"val_rmse": best_rmse, "val_mae": mae}
    metrics.update(eval_player_rollout36(net))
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
    args = parser.parse_args()

    torch.set_num_threads(max(1, args.threads))
    base = json.loads(args.base_model.read_text())

    # 1. PlayerDynamicsNet (axis-shared 3 -> 32 -> 2, 194 params)
    p_data = load_csv(args.data_dir / "player.csv")
    p_net, p_metrics = train_player_axis_net(p_data, args.seed)
    print("PlayerDynamicsNet:", p_metrics)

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
    k_bucket = np.where(k_data["dist"] <= 25.0, 0, np.where(k_rel < 0.99, 1, 2))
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

    # 3. ReboundNet (18 -> 48 -> 48 -> 2, 3,362 params)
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
    rb_bucket = np.where(
        rb_has_r,
        np.where(
            rb_moving,
            np.where(rb_prog >= 0.999, 0, np.where(rb_prog >= 0.85, 1, 2)),
            3,
        ),
        np.where((rb_min_w >= -0.35) & (rb_min_w <= 0.08), 4, 5),
    )
    rb_net, rb_metrics = train_regression_mlp(
        [18, 48, 48, 2],
        torch.from_numpy(rb_x[tr]),
        torch.from_numpy(rb_y[tr]),
        torch.from_numpy(rb_x[va]),
        torch.from_numpy(rb_y[va]),
        epochs=180,
        batch_size=256,
        lr=3e-3,
        beta=0.01,
        seed=args.seed + 2,
        train_buckets=rb_bucket[tr],
        activation="relu",
        weight_decay=1e-5,
        sample_cap=60_000,
    )
    with torch.no_grad():
        rb_val_pred = rb_net(torch.from_numpy(rb_x[va])).numpy()
    rb_val_true = rb_y[va]
    rb_va_has_r = rb_has_r[va]
    rb_va_moving = rb_moving[va]
    rb_va_prog = rb_prog[va]
    rb_va_dv = np.hypot(rb_val_true[:, 0], rb_val_true[:, 1])

    def regime_rmse(mask: np.ndarray) -> float:
        return float(np.sqrt(np.mean((rb_val_pred[mask] - rb_val_true[mask]) ** 2)))

    rb_metrics.update(
        {
            "rect_mov_prog1_rmse": regime_rmse(rb_va_has_r & rb_va_moving & (rb_va_prog >= 0.999)),
            "rect_mov_prog_lt1_rmse": regime_rmse(rb_va_has_r & rb_va_moving & (rb_va_prog < 0.999)),
            "rect_stat_rmse": regime_rmse(rb_va_has_r & (~rb_va_moving)),
            "wall_bounce_rmse": regime_rmse((~rb_va_has_r) & (rb_va_dv >= 0.05)),
            "wall_nobounce_rmse": regime_rmse((~rb_va_has_r) & (rb_va_dv < 0.05)),
        }
    )
    print("ReboundNet:", rb_metrics)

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

    # 5. RectDynamicsNet (11 -> 24 -> 24 -> 6, 1,038 params)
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
    rc_cls = rc_data["is_lethal"][:, None]
    tr, va = split_mask(rc_data["seed"])
    rc_accel = (
        (np.abs(rc_data["dvx"]) + np.abs(rc_data["dvy"]) + np.abs(rc_data["dvw"]) + np.abs(rc_data["dvh"]))
        > 1e-4
    ).astype(int)
    rc_thresh = ((rc_data["progress"] >= 1.85) | (rc_data["dprogress"] < -1e-4)).astype(int)
    rc_bucket = rc_data["moving"].astype(int) * 4 + rc_accel * 2 + rc_thresh
    rc_net, rc_metrics = train_mixed_mlp(
        [11, 24, 24, 6],
        5,
        torch.from_numpy(rc_x[tr]),
        torch.from_numpy(rc_reg[tr]),
        torch.from_numpy(rc_cls[tr]),
        torch.from_numpy(rc_x[va]),
        torch.from_numpy(rc_reg[va]),
        torch.from_numpy(rc_cls[va]),
        epochs=140,
        batch_size=256,
        lr=3e-3,
        beta=0.01,
        seed=args.seed + 4,
        train_buckets=rc_bucket[tr],
    )
    print("RectDynamicsNet:", rc_metrics)

    # Assemble clean Tier 1 model JSON (no legacy hardcoded transition constants).
    tier1 = {
        "layers": base["layers"],
        "gamma": base["gamma"],
        "collision": base["collision"],
        "spawn": base["spawn"],
        "player_net": export_layers(p_net),
        "kamikaze_rate_net": export_layers(k_net),
        "rebound_net": export_layers(rb_net),
        "lifecycle_net": export_layers(lc_net),
        "rect_net": export_layers(rc_net),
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
    assert param_counts["total"] == 11_876, f"unexpected param total: {param_counts}"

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
            "player": int(len(p_data["px"])),
            "kamikaze_rate": int(len(k_x)),
            "rebound": int(len(rb_x)),
            "lifecycle": int(len(lc_x)),
            "rects": int(len(rc_x)),
        },
    }
    if args.metrics_out is not None:
        args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_out.write_text(json.dumps(summary, indent=2))
        print(f"wrote {args.metrics_out}")


if __name__ == "__main__":
    main()
