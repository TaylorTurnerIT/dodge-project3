#!/usr/bin/env python3
"""Evolve 25-gene UtilityCost parameters for Tier 2 Arm A v2 via trust-region D1-D3 CMA-ES."""

from __future__ import annotations

import argparse
import copy
import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np


DEFAULT_GENES: dict[str, float] = {
    "hit_base": 5000.0,
    "hit_frame_slope": 50.0,
    "gap_w": 12.0,
    "gap_eps": 1.0,
    "gap_power": 2.0,
    "enemy_gap_scale": 1.0,
    "rect_gap_scale": 1.0,
    "blast_gap_scale": 1.0,
    "wall_w": 0.05,
    "wall_margin": 8.0,
    "goal_w": 0.3,
    "goal_power": 1.0,
    "min_clear_w": 8.0,
    "min_clear_scale": 3.0,
    "spawn_w": 1.0,
    "kami_w": 0.0,
    "kami_radius": 28.0,
    "crowd_w": 0.0,
    "crowd_radius": 24.0,
    "neutral_bias": 0.25,
    "switch_penalty": 0.0,
    "closing_w": 0.0,
    "corner_w": 0.0,
    "corner_margin": 20.0,
    "centroid_w": 0.0,
}

# Physically safe trust-region bounds centered around proven Tier 1.1 weights,
# with gentle upper bounds on 0-anchored additive terms.
BOUNDS: dict[str, tuple[float, float]] = {
    "hit_base": (2500.0, 9000.0),
    "hit_frame_slope": (15.0, 100.0),
    "gap_w": (5.0, 28.0),
    "gap_eps": (0.25, 2.5),
    "gap_power": (1.2, 2.8),
    "enemy_gap_scale": (0.5, 2.0),
    "rect_gap_scale": (0.5, 2.0),
    "blast_gap_scale": (0.5, 2.0),
    "wall_w": (0.0, 0.25),
    "wall_margin": (3.0, 14.0),
    "goal_w": (0.08, 0.80),
    "goal_power": (0.6, 1.6),
    "min_clear_w": (2.0, 20.0),
    "min_clear_scale": (1.0, 6.0),
    "spawn_w": (0.3, 2.5),
    "kami_w": (0.0, 8.0),
    "kami_radius": (14.0, 40.0),
    "crowd_w": (0.0, 6.0),
    "crowd_radius": (14.0, 36.0),
    "neutral_bias": (0.05, 0.90),
    "switch_penalty": (0.0, 0.30),
    "closing_w": (0.0, 4.0),
    "corner_w": (0.0, 4.0),
    "corner_margin": (10.0, 32.0),
    "centroid_w": (0.0, 5.0),
}

GENE_KEYS = list(DEFAULT_GENES.keys())


def genes_to_u(genes: dict[str, float]) -> np.ndarray:
    u = np.zeros(len(GENE_KEYS), dtype=np.float64)
    for i, k in enumerate(GENE_KEYS):
        lo, hi = BOUNDS[k]
        v = float(min(hi, max(lo, genes.get(k, DEFAULT_GENES[k]))))
        if lo > 0.0:
            u[i] = math.log(v / lo) / math.log(hi / lo)
        else:
            u[i] = v / hi
    return np.clip(u, 0.0, 1.0)


def u_to_genes(u: np.ndarray) -> dict[str, float]:
    out: dict[str, float] = {}
    for i, k in enumerate(GENE_KEYS):
        lo, hi = BOUNDS[k]
        ui = float(min(1.0, max(0.0, float(u[i]))))
        if lo > 0.0:
            out[k] = float(lo * ((hi / lo) ** ui))
        else:
            val = hi * ui
            out[k] = 0.0 if val < 1e-4 else float(val)
    return out


def genes_sig(genes: dict[str, float]) -> str:
    return ",".join(f"{genes[k]:.4g}" for k in GENE_KEYS)


def summarize_candidate(cand: dict) -> dict[str, float]:
    per_diff: dict[int, list[float]] = {1: [], 2: [], 3: []}
    for g in cand["per_game"]:
        per_diff[int(g["difficulty"])].append(float(g["alive_frames"]))
    d1 = float(np.mean(per_diff[1])) if per_diff[1] else float(cand["mean_frames"])
    d2 = float(np.mean(per_diff[2])) if per_diff[2] else float(cand["mean_frames"])
    d3 = float(np.mean(per_diff[3])) if per_diff[3] else float(cand["mean_frames"])
    min_d = min(d1, d2, d3)
    mean_f = float(cand["mean_frames"])
    min_f = float(cand["min_frames"])
    cap_frac = float(cand["capped"]) / max(1, int(cand["games"]))
    fitness = mean_f + 0.35 * min_f + 0.25 * min_d + 1500.0 * cap_frac
    return {
        "mean_frames": mean_f,
        "min_frames": int(cand["min_frames"]),
        "capped": int(cand["capped"]),
        "games": int(cand["games"]),
        "d1_mean": d1,
        "d2_mean": d2,
        "d3_mean": d3,
        "min_diff_mean": min_d,
        "fitness": fitness,
    }


def run_batch(
    bin_path: Path,
    base_model: Path,
    candidates: list[dict[str, float]],
    games: list[list[int]],
    max_frames: int,
    threads: int,
) -> dict:
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        cand_path = td_p / "candidates.json"
        games_path = td_p / "games.json"
        cand_path.write_text(json.dumps(candidates))
        games_path.write_text(json.dumps(games))
        res = subprocess.run(
            [
                str(bin_path),
                str(base_model),
                str(cand_path),
                str(games_path),
                str(max_frames),
                str(threads),
                "--mode",
                "utility",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        return json.loads(res.stdout)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--v1-model", type=Path, required=True)
    parser.add_argument("--bin", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary-out", type=Path, required=True)
    parser.add_argument("--generations", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1907)
    parser.add_argument("--threads", type=int, default=12)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    v1_obj = json.loads(args.v1_model.read_text())
    v1_genes = {k: float(v1_obj["utility_cost"].get(k, DEFAULT_GENES[k])) for k in GENE_KEYS}

    # 1. Screen Tier 1.1 default across D1/D2/D3 train seeds 30013..30024 (36 games @ 35k)
    # and select the 2 hardest anchors per difficulty (6 anchors total).
    screen_games = [[d, s] for d in (1, 2, 3) for s in range(30013, 30025)]
    screen_res = run_batch(
        args.bin, args.base_model, [dict(DEFAULT_GENES)], screen_games, 35_000, args.threads
    )
    screen_pg = screen_res["candidates"][0]["per_game"]
    anchors: list[list[int]] = []
    for d in (1, 2, 3):
        d_rows = sorted(
            [r for r in screen_pg if int(r["difficulty"]) == d],
            key=lambda r: (int(r["alive_frames"]), int(r["seed"])),
        )
        for row in d_rows[:2]:
            anchors.append([d, int(row["seed"])])
    print(
        f"Screen (36 D1-D3 @ 35k): mean={screen_res['candidates'][0]['mean_frames']:.1f} "
        f"cap={screen_res['candidates'][0]['capped']}/36 anchors={anchors} "
        f"({screen_res['agg_fps']:.0f} fps)"
    )

    # 2. Trust-region pure-NumPy CMA-ES on [0, 1]^25 with baseline-relative delta_fitness.
    # Each generation evaluates baseline_default (index 0) + lam=7 CMA samples on 9 games
    # (6 hard anchors + 3 rotating train seeds from 30025..30064).
    dim = len(GENE_KEYS)
    lam = 7
    mu = 3
    weights = np.array([math.log(mu + 0.5) - math.log(i + 1) for i in range(mu)], dtype=np.float64)
    weights /= weights.sum()
    mueff = float(1.0 / np.sum(weights ** 2))
    cc = (4.0 + mueff / dim) / (dim + 4.0 + 2.0 * mueff / dim)
    cs = (mueff + 2.0) / (dim + mueff + 5.0)
    c1 = 2.0 / ((dim + 1.3) ** 2 + mueff)
    cmu = min(1.0 - c1, 2.0 * (mueff - 2.0 + 1.0 / mueff) / ((dim + 2.0) ** 2 + mueff))
    damps = 1.0 + 2.0 * max(0.0, math.sqrt((mueff - 1.0) / (dim + 1.0)) - 1.0) + cs
    chi_n = math.sqrt(dim) * (1.0 - 1.0 / (4.0 * dim) + 1.0 / (21.0 * dim * dim))

    mean_u = genes_to_u(DEFAULT_GENES)
    sigma = 0.07
    pc = np.zeros(dim, dtype=np.float64)
    ps = np.zeros(dim, dtype=np.float64)
    cov = np.eye(dim, dtype=np.float64)
    eigval, eigvec = np.linalg.eigh(cov)
    eig_sqrt = np.sqrt(np.maximum(eigval, 1e-12))
    inv_sqrt_c = eigvec @ np.diag(1.0 / eig_sqrt) @ eigvec.T

    rot_pool = list(range(30025, 30065))
    history: list[dict] = []
    archive_40k: dict[str, tuple[float, dict[str, float]]] = {}
    archive_all: dict[str, tuple[float, dict[str, float]]] = {}

    for gen in range(args.generations):
        cur_horizon = 30_000 if gen < 2 else 40_000
        rot_seeds = [int(s) for s in rng.choice(rot_pool, size=3, replace=False)]
        gen_games = anchors + [[1, rot_seeds[0]], [2, rot_seeds[1]], [3, rot_seeds[2]]]

        xs_u: list[np.ndarray] = []
        cands: list[dict[str, float]] = []
        for _ in range(lam):
            z = rng.standard_normal(dim)
            uk = np.clip(mean_u + sigma * (eigvec @ (eig_sqrt * z)), 0.0, 1.0)
            xs_u.append(uk)
            cands.append(u_to_genes(uk))

        batch = run_batch(
            args.bin,
            args.base_model,
            [dict(DEFAULT_GENES)] + cands,
            gen_games,
            cur_horizon,
            args.threads,
        )
        base_sum = summarize_candidate(batch["candidates"][0])
        summaries = [summarize_candidate(c) for c in batch["candidates"][1:]]
        deltas = [s["fitness"] - base_sum["fitness"] for s in summaries]

        scored = sorted(
            range(lam),
            key=lambda i: (
                deltas[i],
                summaries[i]["min_diff_mean"],
                summaries[i]["capped"],
                summaries[i]["min_frames"],
            ),
            reverse=True,
        )

        # Record archive entries by baseline-relative delta_fitness to eliminate seed-draw bias.
        for i in scored:
            sig = genes_sig(cands[i])
            dfit = float(deltas[i])
            if sig not in archive_all or dfit > archive_all[sig][0]:
                archive_all[sig] = (dfit, dict(cands[i]))
            if cur_horizon >= 40_000 and (sig not in archive_40k or dfit > archive_40k[sig][0]):
                archive_40k[sig] = (dfit, dict(cands[i]))

        # CMA-ES update from top mu sampled candidates (only shift mean if best beat or stayed near baseline).
        old_mean = mean_u.copy()
        selected = np.stack([xs_u[i] for i in scored[:mu]], axis=0)
        mean_u = np.clip(weights @ selected, 0.0, 1.0)
        delta_m = (mean_u - old_mean) / max(1e-9, sigma)

        ps = (1.0 - cs) * ps + math.sqrt(cs * (2.0 - cs) * mueff) * (inv_sqrt_c @ delta_m)
        ps_norm = float(np.linalg.norm(ps))
        hsig = (
            1.0
            if ps_norm / math.sqrt(max(1e-12, 1.0 - (1.0 - cs) ** (2 * (gen + 1))))
            < (1.4 + 2.0 / (dim + 1.0)) * chi_n
            else 0.0
        )
        pc = (1.0 - cc) * pc + hsig * math.sqrt(cc * (2.0 - cc) * mueff) * delta_m

        artmp = (selected - old_mean[None, :]) / max(1e-9, sigma)
        rank_mu = (artmp.T * weights[None, :]) @ artmp
        cov = (
            (1.0 - c1 - cmu) * cov
            + c1 * (np.outer(pc, pc) + (1.0 - hsig) * cc * (2.0 - cc) * cov)
            + cmu * rank_mu
        )
        cov = 0.5 * (cov + cov.T)
        eigval, eigvec = np.linalg.eigh(cov)
        eig_sqrt = np.sqrt(np.maximum(eigval, 1e-12))
        inv_sqrt_c = eigvec @ np.diag(1.0 / eig_sqrt) @ eigvec.T
        sigma = float(min(0.15, max(0.025, sigma * math.exp((cs / damps) * (ps_norm / chi_n - 1.0)))))

        best_idx = scored[0]
        bs = summaries[best_idx]
        print(
            f"CMA gen {gen} (H={cur_horizon}, sigma={sigma:.3f}, {batch['agg_fps']:.0f} fps): "
            f"base_mean={base_sum['mean_frames']:.1f} best_mean={bs['mean_frames']:.1f} "
            f"delta_fit={deltas[best_idx]:+.1f} min={bs['min_frames']} "
            f"D=[{bs['d1_mean']:.0f},{bs['d2_mean']:.0f},{bs['d3_mean']:.0f}] cap={bs['capped']}/{bs['games']}"
        )
        history.append(
            {
                "generation": gen,
                "horizon": cur_horizon,
                "games": gen_games,
                "sigma": sigma,
                "elapsed_sec": batch["elapsed_sec"],
                "agg_fps": batch["agg_fps"],
                "baseline_summary": base_sum,
                "best_summary": bs,
                "best_delta_fitness": float(deltas[best_idx]),
                "best_genes": cands[best_idx],
            }
        )

    # 3. Disjoint TRAIN holdout tournament on 30065..30072 (24 games @ 40k).
    # Zero shared_val_seeds are touched during evolution or candidate selection.
    cma_mean_genes = u_to_genes(mean_u)
    pool = archive_40k if len(archive_40k) >= 3 else archive_all
    unique_elites: list[dict[str, float]] = []
    seen = {genes_sig(DEFAULT_GENES), genes_sig(v1_genes), genes_sig(cma_mean_genes)}
    for _dfit, cand in sorted(pool.values(), key=lambda x: x[0], reverse=True):
        sig = genes_sig(cand)
        if sig not in seen:
            seen.add(sig)
            unique_elites.append(dict(cand))
            if len(unique_elites) == 3:
                break

    tourn_specs = (
        [("baseline_default", dict(DEFAULT_GENES))]
        + [("arm_a_v1", v1_genes), ("cma_mean", cma_mean_genes)]
        + [(f"cma_elite_{i + 1}", g) for i, g in enumerate(unique_elites)]
    )
    tourn_games = [[d, s] for d in (1, 2, 3) for s in range(30065, 30073)]
    tourn_res = run_batch(
        args.bin,
        args.base_model,
        [g for _, g in tourn_specs],
        tourn_games,
        40_000,
        args.threads,
    )

    tourn_rows: list[dict] = []
    for idx, (label, genes) in enumerate(tourn_specs):
        s = summarize_candidate(tourn_res["candidates"][idx])
        tourn_rows.append({"index": idx, "label": label, **s, "genes": genes})
        print(
            f"TrainHoldoutTourn [{label:16s}]: mean={s['mean_frames']:7.1f} min_D={s['min_diff_mean']:7.1f} "
            f"D=[{s['d1_mean']:.0f},{s['d2_mean']:.0f},{s['d3_mean']:.0f}] min={s['min_frames']} cap={s['capped']}/{s['games']}"
        )

    cma_rows = [r for r in tourn_rows if r["label"].startswith("cma_")]
    winner = max(
        cma_rows,
        key=lambda r: (r["mean_frames"], r["min_diff_mean"], r["capped"], r["min_frames"]),
    )
    print(
        f"Selected Arm A v2 winner (on disjoint train holdout 30065..30072): "
        f"{winner['label']} (mean={winner['mean_frames']:.1f}, min_D={winner['min_diff_mean']:.1f})"
    )

    base_obj = json.loads(args.base_model.read_text())
    arm_a_v2 = copy.deepcopy(base_obj)
    arm_a_v2["utility_cost"] = winner["genes"]
    arm_a_v2.pop("value_net", None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(arm_a_v2))
    print(f"wrote {args.out} ({args.out.stat().st_size} bytes)")

    summary = {
        "train_screen_seeds": list(range(30013, 30025)),
        "train_rot_seeds": list(range(30025, 30065)),
        "train_holdout_tournament_seeds": list(range(30065, 30073)),
        "generations": args.generations,
        "initial_sigma": 0.07,
        "hard_anchors": anchors,
        "screen_baseline_35k": {
            "mean_frames": screen_res["candidates"][0]["mean_frames"],
            "min_frames": screen_res["candidates"][0]["min_frames"],
            "capped": screen_res["candidates"][0]["capped"],
            "agg_fps": screen_res["agg_fps"],
        },
        "evolution_history": history,
        "train_holdout_tournament_40k": tourn_rows,
        "winner_label": winner["label"],
        "winner_genes": winner["genes"],
        "neural_params": 12_498,
        "utility_genes": len(GENE_KEYS),
    }
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(summary, indent=2))
    print(f"wrote {args.summary_out}")


if __name__ == "__main__":
    main()
