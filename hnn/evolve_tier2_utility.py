#!/usr/bin/env python3
"""Evolve 21-gene UtilityCost parameters for Tier 2 Arm A on shared_train_seeds."""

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
}

BOUNDS: dict[str, tuple[float, float]] = {
    "hit_base": (1500.0, 12000.0),
    "hit_frame_slope": (5.0, 150.0),
    "gap_w": (1.0, 60.0),
    "gap_eps": (0.1, 4.0),
    "gap_power": (0.8, 3.5),
    "enemy_gap_scale": (0.3, 3.0),
    "rect_gap_scale": (0.3, 3.0),
    "blast_gap_scale": (0.3, 3.0),
    "wall_w": (0.0, 0.5),
    "wall_margin": (2.0, 20.0),
    "goal_w": (0.02, 1.5),
    "goal_power": (0.5, 2.0),
    "min_clear_w": (0.0, 40.0),
    "min_clear_scale": (0.5, 10.0),
    "spawn_w": (0.0, 4.0),
    "kami_w": (0.0, 30.0),
    "kami_radius": (10.0, 45.0),
    "crowd_w": (0.0, 20.0),
    "crowd_radius": (10.0, 40.0),
    "neutral_bias": (0.0, 2.0),
    "switch_penalty": (0.0, 3.0),
}

GENE_KEYS = list(DEFAULT_GENES.keys())


def clamp_genes(genes: dict[str, float]) -> dict[str, float]:
    return {
        k: float(min(BOUNDS[k][1], max(BOUNDS[k][0], genes[k])))
        for k in GENE_KEYS
    }


def mutate_genes(
    parent: dict[str, float], rng: np.random.Generator, scale: float
) -> dict[str, float]:
    out = dict(parent)
    for k in GENE_KEYS:
        if rng.random() > 0.65:
            continue
        lo, hi = BOUNDS[k]
        val = out[k]
        if lo == 0.0:
            if val <= 0.05 and rng.random() < 0.45:
                # Wake up zero-initialized optional genes (kami_w, crowd_w, switch_penalty).
                step_scale = 2.0 if k in ("kami_w", "crowd_w") else 0.15 * hi
                out[k] = abs(rng.normal(0.0, step_scale * scale))
            elif val > 0.0:
                out[k] = val * math.exp(float(rng.normal(0.0, 0.25 * scale))) + float(
                    rng.normal(0.0, 0.03 * hi * scale)
                )
        else:
            out[k] = val * math.exp(float(rng.normal(0.0, 0.22 * scale)))
    return clamp_genes(out)


def crossover(
    a: dict[str, float], b: dict[str, float], rng: np.random.Generator
) -> dict[str, float]:
    child = {}
    for k in GENE_KEYS:
        alpha = float(rng.uniform(0.25, 0.75)) if rng.random() < 0.4 else (1.0 if rng.random() < 0.5 else 0.0)
        child[k] = alpha * a[k] + (1.0 - alpha) * b[k]
    return clamp_genes(child)


def genes_key(g: dict[str, float]) -> tuple[float, ...]:
    return tuple(round(g[k], 5) for k in GENE_KEYS)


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
        cand_path = td_p / "cands.json"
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


def fitness_score(cand_summary: dict) -> float:
    games = max(1, int(cand_summary["games"]))
    capped_frac = float(cand_summary["capped"]) / float(games)
    return (
        float(cand_summary["mean_frames"])
        + 0.15 * float(cand_summary["min_frames"])
        + 1500.0 * capped_frac
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--bin", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary-out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1907)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--generations", type=int, default=8)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)

    # 1. Screen Tier 1.1 default on shared_train_seeds 30013..30036 (D2, D3) @ 20k to pick 4 hard anchors.
    screen_games = [[d, s] for d in (2, 3) for s in range(30013, 30037)]
    screen_res = run_batch(args.bin, args.base_model, [DEFAULT_GENES], screen_games, 20_000, args.threads)
    screen_rows = screen_res["candidates"][0]["per_game"]
    d2_hard = sorted([r for r in screen_rows if r["difficulty"] == 2], key=lambda r: r["alive_frames"])
    d3_hard = sorted([r for r in screen_rows if r["difficulty"] == 3], key=lambda r: r["alive_frames"])
    anchors: list[list[int]] = []
    for r in d2_hard[:2] + d3_hard[:2]:
        anchors.append([int(r["difficulty"]), int(r["seed"])])
    print(
        f"Screened 48 train games @ 20k (agg_fps={screen_res['agg_fps']:.1f}): "
        f"mean={screen_res['candidates'][0]['mean_frames']:.1f}, anchors={anchors}"
    )

    rotating_pool = [[2 if (i % 2 == 0) else 3, 30037 + i] for i in range(24)]

    # 2. (4+8) elitist GA for 8 generations.
    elites: list[dict[str, float]] = [dict(DEFAULT_GENES)]
    population: list[dict[str, float]] = [dict(DEFAULT_GENES)]
    while len(population) < 12:
        population.append(mutate_genes(DEFAULT_GENES, rng, scale=1.0))

    history = []
    top_archive: dict[tuple[float, ...], tuple[float, dict[str, float], dict]] = {}

    for gen in range(args.generations):
        rot_idx = (gen * 2) % len(rotating_pool)
        gen_games = anchors + [
            rotating_pool[rot_idx],
            rotating_pool[(rot_idx + 1) % len(rotating_pool)],
        ]
        res = run_batch(args.bin, args.base_model, population, gen_games, 18_000, args.threads)
        scored = []
        for idx, cand in enumerate(population):
            cs = res["candidates"][idx]
            fit = fitness_score(cs)
            scored.append((fit, cand, cs))
            k = genes_key(cand)
            if k != genes_key(DEFAULT_GENES):
                prev = top_archive.get(k)
                if prev is None or fit > prev[0]:
                    top_archive[k] = (fit, dict(cand), cs)
        scored.sort(key=lambda item: item[0], reverse=True)
        # Keep top-4 distinct elites (always keep at least 1 if duplicates occur).
        next_elites: list[dict[str, float]] = []
        seen: set[tuple[float, ...]] = set()
        for _, cand, _ in scored:
            k = genes_key(cand)
            if k not in seen:
                seen.add(k)
                next_elites.append(dict(cand))
                if len(next_elites) == 4:
                    break
        while len(next_elites) < 4:
            next_elites.append(dict(scored[0][1]))
        elites = next_elites

        best_fit, best_cand, best_cs = scored[0]
        base_cs = next(
            (cs for _, c, cs in scored if genes_key(c) == genes_key(DEFAULT_GENES)),
            None,
        )
        history.append(
            {
                "generation": gen,
                "games": gen_games,
                "elapsed_sec": res["elapsed_sec"],
                "agg_fps": res["agg_fps"],
                "best_fitness": best_fit,
                "best_mean_frames": best_cs["mean_frames"],
                "best_min_frames": best_cs["min_frames"],
                "best_capped": best_cs["capped"],
                "baseline_mean_frames": base_cs["mean_frames"] if base_cs else None,
                "best_genes": best_cand,
            }
        )
        print(
            f"Gen {gen}: best_fit={best_fit:.1f} mean={best_cs['mean_frames']:.1f} "
            f"min={best_cs['min_frames']} cap={best_cs['capped']}/6 "
            f"(fps={res['agg_fps']:.1f})"
        )

        # Spawn 8 children for next generation alongside the 4 elites.
        decay = max(0.35, 1.0 - 0.08 * gen)
        children: list[dict[str, float]] = []
        for ci in range(8):
            p1 = elites[ci % len(elites)]
            if ci % 3 == 2:
                p2 = elites[(ci + 1) % len(elites)]
                child = mutate_genes(crossover(p1, p2, rng), rng, scale=0.8 * decay)
            else:
                child = mutate_genes(p1, rng, scale=decay)
            children.append(child)
        population = elites + children

    # 3. Validation tournament on 16 val D2/D3 games (31001..31008) @ 40k.
    unique_elites: list[dict[str, float]] = []
    seen_val = {genes_key(DEFAULT_GENES)}
    for c in elites + [item[1] for item in sorted(top_archive.values(), key=lambda x: x[0], reverse=True)]:
        k = genes_key(c)
        if k not in seen_val:
            seen_val.add(k)
            unique_elites.append(dict(c))
            if len(unique_elites) == 3:
                break
    tournament_cands = [dict(DEFAULT_GENES)] + unique_elites
    val_tourn_games = [[d, s] for d in (2, 3) for s in range(31001, 31009)]
    tourn_res = run_batch(args.bin, args.base_model, tournament_cands, val_tourn_games, 40_000, args.threads)

    tourn_rows = []
    for idx, cand in enumerate(tournament_cands):
        cs = tourn_res["candidates"][idx]
        tourn_rows.append(
            {
                "index": idx,
                "label": "baseline_default" if idx == 0 else f"evolved_elite_{idx}",
                "mean_frames": cs["mean_frames"],
                "min_frames": cs["min_frames"],
                "capped": cs["capped"],
                "games": cs["games"],
                "genes": cand,
            }
        )
        print(
            f"Tournament [{tourn_rows[-1]['label']}]: mean={cs['mean_frames']:.1f} "
            f"min={cs['min_frames']} cap={cs['capped']}/{cs['games']}"
        )

    evolved_rows = tourn_rows[1:] if len(tourn_rows) > 1 else tourn_rows
    winner = max(evolved_rows, key=lambda r: (r["mean_frames"], r["min_frames"], r["capped"]))

    # Save specialist_tier2_ga_utility.json
    base_obj = json.loads(args.base_model.read_text())
    arm_a = copy.deepcopy(base_obj)
    arm_a["utility_cost"] = winner["genes"]
    arm_a.pop("value_net", None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(arm_a))
    print(f"wrote {args.out} ({args.out.stat().st_size} bytes)")

    summary = {
        "train_seeds": list(range(30013, 30061)),
        "val_tournament_seeds": list(range(31001, 31009)),
        "generations": args.generations,
        "hard_anchors": anchors,
        "screen_baseline_20k": {
            "mean_frames": screen_res["candidates"][0]["mean_frames"],
            "min_frames": screen_res["candidates"][0]["min_frames"],
            "capped": screen_res["candidates"][0]["capped"],
            "agg_fps": screen_res["agg_fps"],
        },
        "evolution_history": history,
        "val_tournament_40k": tourn_rows,
        "winner_label": winner["label"],
        "winner_genes": winner["genes"],
        "neural_params": 12_498,
        "scalar_genes": len(GENE_KEYS),
    }
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(summary, indent=2))
    print(f"wrote {args.summary_out}")


if __name__ == "__main__":
    main()
