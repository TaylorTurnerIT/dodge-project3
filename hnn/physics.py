"""Learn the enemy physics as a port-Hamiltonian system from trajectories alone.

State of one enemy: position q and velocity p (mass 1). The model is

    H(q, p) = 1/2 |p|^2 + U(q_enemy - q_player, kind)
    dq/dt   = rate * dH/dp                     (rate = game speed x freeze x enemy speed)
    dp/dt   = -dH/dq - Gamma * p               (Gamma > 0: dissipation, a learned scalar)

U is a small network and Gamma is a learned number. Nothing here sees a danger value, an
arrival time, or engine code. The only training signal is the next frame of an enemy.
Afterwards the learned force and Gamma are compared with the engine's constants
(friction 0.99, acceleration 0.01 toward the player on each axis).

    python hnn/physics.py \
        --train hnn/data/physics_train.ndjson --val hnn/data/physics_val.ndjson --out models/specialist_hnn.pt --seed 1907
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

KINDS = 5  # normal, kamikaze, (blast is excluded: it does not move), bomb, bonus -> slots below
TRUE_FRICTION = 64880.0 / 65536.0
TRUE_ACCEL = 655.0 / 65536.0

# Exact 2D Dihedral Group D4 orthogonal matrices (rotations by 90 deg and reflections).
D4_MATRICES = torch.tensor(
    [
        [[1.0, 0.0], [0.0, 1.0]],    # identity
        [[-1.0, 0.0], [0.0, 1.0]],   # horizontal reflection
        [[1.0, 0.0], [0.0, -1.0]],   # vertical reflection
        [[-1.0, 0.0], [0.0, -1.0]],  # 180 deg rotation
        [[0.0, 1.0], [1.0, 0.0]],    # main diagonal reflection
        [[0.0, -1.0], [1.0, 0.0]],   # 90 deg CCW rotation
        [[0.0, 1.0], [-1.0, 0.0]],   # 90 deg CW rotation
        [[0.0, -1.0], [-1.0, 0.0]],  # anti-diagonal reflection
    ],
    dtype=torch.float32,
)


def kind_slot(personality: float) -> int:
    return {0: 0, 1: 1, 2: 2, 3: 3, 4: 3}.get(int(personality), 0)


def apply_d4_batch(
    q: torch.Tensor,
    p: torch.Tensor,
    player: torch.Tensor,
    p_next: torch.Tensor,
    transform_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Transform relative position, velocity, and next velocity equivariantly by per-sample D4 matrices."""
    mats = D4_MATRICES.to(device=q.device, dtype=q.dtype)[transform_ids]
    offset_aug = torch.einsum("bij,bj->bi", mats, q - player)
    p_aug = torch.einsum("bij,bj->bi", mats, p)
    p_next_aug = torch.einsum("bij,bj->bi", mats, p_next)
    return player + offset_aug, p_aug, p_next_aug


def transitions(path: Path) -> dict[str, np.ndarray]:
    """Pair each enemy with itself on the next frame. Skips pairs it cannot match cleanly."""
    rows: list[list[float]] = []  # q(2) p(2) player(2) rate size kind | q'(2) p'(2) next_player(2) flags
    games: dict[int, list[dict]] = {}
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            if "ph" not in row:
                continue
            games.setdefault(row["s"], []).append(row)
    dropped = matched = 0
    for frames in games.values():
        for previous, current in zip(frames, frames[1:]):
            if current["f"] != previous["f"] + 1:
                continue
            old = np.array(previous["ph"], dtype=np.float64).reshape(-1, 7)
            new = np.array(current["ph"], dtype=np.float64).reshape(-1, 7)
            if len(old) == 0 or len(new) == 0:
                continue
            taken: set[int] = set()
            for enemy in old:
                if enemy[5] < 0:  # blast enemies do not move
                    continue
                guess = enemy[0:2] + enemy[2:4] * enemy[6]
                distance = np.linalg.norm(new[:, 0:2] - guess, axis=1)
                distance[new[:, 5] != enemy[5]] = np.inf
                for used in taken:
                    distance[used] = np.inf
                best = int(np.argmin(distance))
                if not np.isfinite(distance[best]) or distance[best] > 2.0:
                    dropped += 1
                    continue
                taken.add(best)
                after = new[best]
                matched += 1
                rows.append(
                    [
                        *enemy[0:2], *enemy[2:4], previous["p"][0], previous["p"][1],
                        enemy[6], enemy[4], kind_slot(enemy[5]),
                        *after[0:2], *after[2:4], current["p"][0], current["p"][1],
                    ]
                )
    print(f"  {path.name}: {matched} enemy transitions matched, {dropped} dropped")
    return {"data": np.array(rows, dtype=np.float32)}


class Physics(nn.Module):
    def __init__(self, width: int = 64) -> None:
        super().__init__()
        self.potential = nn.Sequential(
            nn.Linear(2 + KINDS, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 1)
        )
        self.raw_gamma = nn.Parameter(torch.tensor(-3.0))

    @property
    def gamma(self) -> torch.Tensor:
        return nn.functional.softplus(self.raw_gamma)

    def energy(self, offset: torch.Tensor, kind: torch.Tensor) -> torch.Tensor:
        """U(q_enemy - q_player, kind). `offset` is in pixels."""
        onehot = nn.functional.one_hot(kind, KINDS).float()
        return self.potential(torch.cat([offset / 64.0, onehot], dim=1)).squeeze(1)

    def force(self, offset: torch.Tensor, kind: torch.Tensor) -> torch.Tensor:
        """-dU/dq for the enemy (dq_enemy = d offset)."""
        offset = offset.clone().requires_grad_(True)
        (gradient,) = torch.autograd.grad(self.energy(offset, kind).sum(), offset, create_graph=True)
        return -gradient

    def step(self, q, p, player, rate, kind):
        """One frame: p' = p + dp/dt, q' = q + rate * dH/dp(p') (kinetic term is 1/2 |p|^2)."""
        p_next = p + self.force(q - player, kind) - self.gamma * p
        return q + rate[:, None] * p_next, p_next


def unpack(data: torch.Tensor):
    q, p, player = data[:, 0:2], data[:, 2:4], data[:, 4:6]
    rate, size, kind = data[:, 6], data[:, 7], data[:, 8].long()
    q_next, p_next, player_next = data[:, 9:11], data[:, 11:13], data[:, 13:15]
    return q, p, player, rate, size, kind, q_next, p_next, player_next


def clean_mask(data: torch.Tensor) -> torch.Tensor:
    """Drop transitions with a wall reflection or another jump that a smooth force cannot make."""
    q, p, player, rate, size, kind, q_next, p_next, _ = unpack(data)
    jump = (p_next - p).abs().amax(dim=1)
    return jump < 0.05


def evaluate(model: Physics, data: torch.Tensor) -> dict[str, float]:
    q, p, player, rate, size, kind, q_next, p_next, _ = unpack(data)
    clean = clean_mask(data)
    q, p, player, rate, kind, q_next, p_next = (x[clean] for x in (q, p, player, rate, kind, q_next, p_next))
    with torch.enable_grad():
        q_hat, p_hat = model.step(q, p, player, rate, kind)
        val_loss = nn.functional.huber_loss(100.0 * p_hat, 100.0 * p_next, delta=1.0).item()
    # baseline: friction only (no force) with the engine's friction, to show what the force adds
    friction_only = p * TRUE_FRICTION
    return {
        "loss": val_loss,
        "p_rmse": ((p_hat - p_next) ** 2).mean().sqrt().item(),
        "p_rmse_no_force": ((friction_only - p_next) ** 2).mean().sqrt().item(),
        "q_rmse": ((q_hat - q_next) ** 2).mean().sqrt().item(),
        "kept": clean.float().mean().item(),
    }


def report_force(model: Physics) -> None:
    """Force the model applies along the x axis (player fixed at the origin), against +-0.01."""
    print("learned force on a normal enemy, offset (x, 0) from the player; engine: -0.0100 * sign(x)")
    for x in (-60.0, -30.0, -10.0, -3.0, -1.0, 1.0, 3.0, 10.0, 30.0, 60.0):
        offset = torch.tensor([[x, 0.0]])
        kind = torch.tensor([0])
        fx, fy = model.force(offset, kind)[0].tolist()
        print(f"  x={x:6.1f}  fx={fx:+.5f}  fy={fy:+.5f}")
    print(f"learned friction 1-Gamma = {1 - float(model.gamma):.5f}   engine: {TRUE_FRICTION:.5f}")


@torch.no_grad()
def rollout_error(model: Physics, path: Path, horizon: int = 30, limit: int = 3000) -> dict[str, float]:
    """Predict an enemy `horizon` frames ahead using the real player path, no engine."""
    games: dict[int, list[dict]] = {}
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            if "ph" in row:
                games.setdefault(row["s"], []).append(row)
    errors_model, errors_const = [], []
    count = 0
    for frames in games.values():
        for start in range(0, len(frames) - horizon, 25):
            first, last = frames[start], frames[start + horizon]
            if last["f"] != first["f"] + horizon:
                continue
            old = np.array(first["ph"], dtype=np.float32).reshape(-1, 7)
            # track one enemy through the window: only windows with a stable enemy count
            if any(len(frames[start + k]["ph"]) != len(old) for k in range(horizon + 1)):
                continue
            q = torch.tensor(old[:, 0:2]); p = torch.tensor(old[:, 2:4])
            rate = torch.tensor(old[:, 6]); kind = torch.tensor([kind_slot(v) for v in old[:, 5]])
            move = torch.tensor(old[:, 5] >= 0)
            q0 = q.clone(); p0 = p.clone()
            for k in range(horizon):
                player = torch.tensor(frames[start + k]["p"][0:2]).expand_as(q)
                with torch.enable_grad():
                    q, p = model.step(q, p, player, rate, kind)
            truth = torch.tensor(np.array(last["ph"], dtype=np.float32).reshape(-1, 7)[:, 0:2])
            constant = q0 + p0 * rate[:, None] * sum(TRUE_FRICTION ** (k + 1) for k in range(horizon))
            # skip windows where an enemy bounced (the learned smooth force has no wall)
            if (truth - constant).abs().amax() > 40:
                continue
            errors_model.append((q - truth)[move].norm(dim=1))
            errors_const.append((constant - truth)[move].norm(dim=1))
            count += 1
            if count >= limit:
                break
    if not errors_model:
        return {"windows": 0.0, "mean_px_error_model": 0.0, "mean_px_error_coast": 0.0}
    model_error = torch.cat(errors_model)
    const_error = torch.cat(errors_const)
    return {
        "windows": float(count),
        "mean_px_error_model": model_error.mean().item(),
        "mean_px_error_coast": const_error.mean().item(),
    }


def plot_curves(history: list[dict], best_epoch: int, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]
    train_losses = [row["train_loss"] for row in history]
    val_losses = [row["val_loss"] for row in history]
    val_rmses = [row["val_p_rmse"] for row in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(epochs, train_losses, label="Train Huber loss", linewidth=1.8)
    ax1.plot(epochs, val_losses, label="Val Huber loss", linewidth=1.8)
    ax1.axvline(best_epoch, color="tab:green", linestyle="--", linewidth=1.2, label=f"Best epoch ({best_epoch})")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Scaled velocity Huber loss")
    ax1.set_title("HNN Physics Loss")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(epochs, val_rmses, label="Val velocity RMSE", color="tab:orange", linewidth=1.8)
    if history:
        ax2.axhline(
            history[0]["val_p_rmse_no_force"],
            color="tab:gray",
            linestyle=":",
            linewidth=1.2,
            label="Coast baseline (no force)",
        )
    ax2.axvline(best_epoch, color="tab:green", linestyle="--", linewidth=1.2, label=f"Best epoch ({best_epoch})")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Velocity RMSE (px/frame)")
    ax2.set_title("Validation Velocity Error")
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def train_physics(
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    *,
    epochs: int = 40,
    batch_size: int = 2048,
    lr: float = 3e-3,
    seed: int = 1907,
    augment: str = "d4",
    weight_decay: float = 1e-4,
    warmup_epochs: int = 3,
    patience: int = 10,
    data_frac: float = 1.0,
) -> tuple[Physics, dict]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    clean = clean_mask(train_data)
    data = train_data[clean]
    if not (0.0 < data_frac <= 1.0):
        raise ValueError("data_frac must be in (0, 1]")
    if data_frac < 1.0:
        keep_n = max(1, int(round(data.shape[0] * data_frac)))
        sub_gen = torch.Generator().manual_seed(seed)
        sub_idx = torch.randperm(data.shape[0], generator=sub_gen)[:keep_n]
        data = data[sub_idx]

    model = Physics()
    optimiser = torch.optim.AdamW(
        [
            {"params": list(model.potential.parameters()), "weight_decay": weight_decay},
            {"params": [model.raw_gamma], "weight_decay": 0.0},
        ],
        lr=lr,
    )
    if warmup_epochs > 0 and warmup_epochs < epochs:
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimiser, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs
        )
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimiser, T_max=max(1, epochs - warmup_epochs)
        )
        schedule: torch.optim.lr_scheduler.LRScheduler = torch.optim.lr_scheduler.SequentialLR(
            optimiser, schedulers=[warmup, cosine], milestones=[warmup_epochs]
        )
    else:
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=max(1, epochs))

    started = time.time()
    best_val_p_rmse = float("inf")
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_val_metrics: dict[str, float] = {}
    stale_epochs = 0
    history: list[dict] = []

    for epoch in range(epochs):
        model.train()
        order = torch.randperm(data.shape[0])
        total = 0.0
        for start in range(0, data.shape[0], batch_size):
            batch = data[order[start : start + batch_size]]
            q, p, player, rate, size, kind, q_next, p_next, _ = unpack(batch)
            if augment == "d4":
                sym_ids = torch.randint(0, len(D4_MATRICES), (batch.shape[0],))
                q, p, p_next = apply_d4_batch(q, p, player, p_next, sym_ids)
            q_hat, p_hat = model.step(q, p, player, rate, kind)
            # velocities change by ~0.01 per frame, so scale the error up before squaring
            loss = nn.functional.huber_loss(100.0 * p_hat, 100.0 * p_next, delta=1.0)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += loss.item() * batch.shape[0]

        current_lr = optimiser.param_groups[0]["lr"]
        schedule.step()

        model.eval()
        report = evaluate(model, val_data)
        train_loss = total / max(data.shape[0], 1)
        row = {
            "epoch": epoch + 1,
            "lr": float(current_lr),
            "train_loss": float(train_loss),
            "val_loss": float(report["loss"]),
            "val_p_rmse": float(report["p_rmse"]),
            "val_p_rmse_no_force": float(report["p_rmse_no_force"]),
            "val_q_rmse": float(report["q_rmse"]),
            "gamma": float(model.gamma),
        }
        history.append(row)

        if report["p_rmse"] < best_val_p_rmse - 1e-7:
            best_val_p_rmse = report["p_rmse"]
            best_epoch = epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_metrics = dict(report)
            stale_epochs = 0
        elif (epoch + 1) > warmup_epochs:
            stale_epochs += 1

        if epoch % 5 == 4 or epoch == 0 or (patience > 0 and (epoch + 1) > warmup_epochs and stale_epochs >= patience):
            print(
                f"epoch {epoch + 1:2d} lr {current_lr:.5f} train_loss {train_loss:.4f} val_loss {report['loss']:.4f} "
                f"val_p_rmse {report['p_rmse']:.5f} (friction only {report['p_rmse_no_force']:.5f}) "
                f"Gamma {float(model.gamma):.5f} ({time.time() - started:.1f}s)",
                flush=True,
            )

        if patience > 0 and (epoch + 1) > warmup_epochs and stale_epochs >= patience:
            print(f"early stop at epoch {epoch + 1}; restoring best epoch {best_epoch} (val_p_rmse {best_val_p_rmse:.5f})")
            break

    model.load_state_dict(best_state)
    model.eval()
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    summary = {
        "config": {
            "epochs": epochs,
            "batch": batch_size,
            "lr": lr,
            "seed": seed,
            "augment": augment,
            "weight_decay": weight_decay,
            "warmup_epochs": warmup_epochs,
            "patience": patience,
            "data_frac": data_frac,
        },
        "train_clean_transitions": int(data.shape[0]),
        "val_transitions": int(val_data.shape[0]),
        "trainable_params": int(trainable_params),
        "elapsed_sec": round(time.time() - started, 3),
        "epochs_ran": len(history),
        "best_epoch": best_epoch,
        "best_val_p_rmse": float(best_val_p_rmse),
        "best_val_metrics": best_val_metrics,
        "learned_gamma": float(model.gamma),
        "history": history,
    }
    return model, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=1907)
    parser.add_argument("--augment", choices=("none", "d4"), default="d4")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--data-frac", type=float, default=1.0)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--history-out", type=Path, default=None)
    parser.add_argument("--plot-out", type=Path, default=None)
    args = parser.parse_args()

    torch.set_num_threads(max(1, args.threads))

    started = time.time()
    print("matching enemies across frames")
    train = torch.tensor(transitions(args.train)["data"])
    val = torch.tensor(transitions(args.val)["data"])
    clean = clean_mask(train)
    print(f"{train.shape[0]} train transitions, {clean.float().mean():.3f} free-flight; {val.shape[0]} val ({time.time() - started:.0f}s)")

    model, summary = train_physics(
        train,
        val,
        epochs=args.epochs,
        batch_size=args.batch,
        lr=args.lr,
        seed=args.seed,
        augment=args.augment,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        patience=args.patience,
        data_frac=args.data_frac,
    )

    report_force(model)
    rollout = rollout_error(model, args.val)
    print("rollout (30 frames, real player path, no engine):", rollout)
    summary["rollout_30"] = rollout

    out_pt = args.out.with_suffix(".pt")
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_pt)
    print("saved", out_pt)

    if args.history_out is not None:
        args.history_out.parent.mkdir(parents=True, exist_ok=True)
        args.history_out.write_text(json.dumps(summary, indent=2))
        print("wrote", args.history_out)

    if args.plot_out is not None:
        plot_curves(summary["history"], summary["best_epoch"], args.plot_out)
        print("wrote", args.plot_out)


if __name__ == "__main__":
    main()
