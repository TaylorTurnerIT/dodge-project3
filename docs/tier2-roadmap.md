# Tier 2 Improvement Roadmap (Arm A and Arm B)

This note records next-step engineering ideas for Tier 2 Arm A (`UtilityCost`) and Arm B (`DeepSetsValueNet` + `SpawnDensityNet`). All baselines below come from the frozen held-out runs on `shared_test_seeds` (`32001..32016`, `48` games).

## Frozen v1 Baselines (`Tier 1.1`, Arm A v1, Arm B v1)

| Model | Params | Test `6k` | Test `100k` Mean (`48`) | D1 / D2 / D3 Mean | Evidence |
|---|---:|---:|---:|---|---|
| **Specialist Tier 1.1** | `12,498` neural | `5,996.1` (`47/48`) | `60,250.8` (`12/48` cap) | `72,310.3` / `66,507.6` / `41,934.4` | [specialist_tier1_test_100k.json](evidence/specialist_tier1_test_100k.json) |
| **Tier 2 Arm A v1 (`GA Utility`)** | `12,498` + `21` genes | `6,000.0` (`48/48`) | `55,563.5` (`9/48` cap, `min 7,838`) | `57,073.6` / `62,652.0` / `46,964.9` | [specialist_tier2_ga_test_100k.json](evidence/specialist_tier2_ga_test_100k.json) |
| **Tier 2 Arm B v1 (`DeepSets + SpawnNet`)** | `17,196` + `8` scalars | `5,417.8` (`40/48`) | `34,433.2` (`5/48` cap, `min 612`) | `33,015.4` / `38,897.2` / `31,387.0` | [specialist_tier2_deepsets_test_100k.json](evidence/specialist_tier2_deepsets_test_100k.json) |
| **Tier 2 Arm A v2 (`CMA-ES 25-gene Utility`)** | `12,498` + `25` genes | `6,000.0` (`48/48`) | `46,845.6` (`2/48` cap, `min 9,980`) | `67,563.9` / `36,433.6` / `36,539.2` | [specialist_tier2_ga_v2_test_100k.json](evidence/specialist_tier2_ga_v2_test_100k.json) |
| **Tier 2 Arm B v2 (`Multi-Tap DeepSets + SpawnNet`)** | `14,352` + `11` scalars | `5,823.9` (`45/48`) | `38,113.1` (`5/48` cap, `min 1,921`) | `50,845.7` / `32,546.6` / `30,947.1` | [specialist_tier2_deepsets_v2_test_100k.json](evidence/specialist_tier2_deepsets_v2_test_100k.json) |

- **Arm A v1 vs. v2 takeaway:** Arm A v1 raised `test 6k` to `48/48` and improved D3 endurance (`46,964.9`), but dropped D1 (`57,073.6`) from D2/D3-only training at `18k`. Arm A v2 ([evolve_tier2_arm_a_v2.py](../hnn/evolve_tier2_arm_a_v2.py), 25-gene trust-region CMA-ES on balanced D1–D3, selected on disjoint train holdout `30065..30072` at `34,056.8` vs. `32,707.1` default) restored D1 (`67,563.9`, `+10,490.3`), kept `test 6k` at `48/48`, and raised the `test 100k` minimum survival floor to **`9,980`** (highest across all specialist models), but gave up late-game D2/D3 endurance (`46,845.6` mean, `2/48` capped; [tier2_ga_v2_evolution_summary.json](evidence/tier2_ga_v2_evolution_summary.json)).
- **Arm B v1 vs. v2 takeaway:** Switching to lean multi-tap `DeepSetsValueNet` (`1,757` params at `tap_frames=[12, 24, 36]`, `entity_radius=64.0`, `14,352` total neural params with `SpawnDensityNet` and `"spawn"` removed) and cloning stateless Arm A v2 lifted BC agreement from `55.3%` to **`84.4%`** top-1 (`0.9730` rank corr) and improved every benchmark over Arm B v1: `val 6k` `48/48` (vs. `33/48`), `val 40k` `31,730.8` (`+12,146.0` frames, `29/48` capped, beating Arm A v2 `31,074.6`), `test 6k` `45/48` (`5,823.9`, `min 1,921`), and `test 100k` `38,113.1` (`+3,679.9` mean, `+7,306` Q1, `3.1x` min survival) at lower latency (`0.6084` vs. `0.6333 ms/f`). Offline self-play TD+CF RL (`96` episodes at `40k`, `45` deaths, `270` CF checkpoints) raised hazard AUROC (`0.7123 -> 0.8119`) but trailed `stage1` BC on the disjoint `30037..30042` `40k` holdout (`34,334.2` vs. `29,796.4..32,467.0`) because 6-frame counterfactual rollouts had near-chance pre-RL agreement (`0.5023`) under chaotic late-game spawns; Stage-4 ES calibration then lifted `stage1` from `31,277.8` to `32,367.9` (`14/18` capped at `35k`; [tier2_deepsets_v2_training_summary.json](evidence/tier2_deepsets_v2_training_summary.json)).
- **Next v3 opportunity:** Arm B v2's D2/D3 `100k` scores (`32.5k / 30.9k`) tracked its Arm A v2 teacher (`36.4k / 36.5k`). Distilling the exact same lean multi-tap Arm B v2 architecture from `Tier 1.1` (`60,250.8` mean, D2 `66.5k`, D3 `41.9k`) or `Arm A v1` (`D3 47.0k`), plus direct online ES on the readout head (`~41` params) or longer-horizon CMA-ES (`60k–80k`) for Arm A, is the clearest v3 step.

---

## Arm A v2 Ideas (`UtilityCost`)

1. **Balance training across D1, D2, and D3:** Evaluate candidates equally across all three difficulties on `shared_train_seeds` (`30013..30060`) so center-pull genes (`goal_w`, `goal_power`, `neutral_bias`) do not hurt D1 survival.
2. **Use CMA-ES with an increasing frame cap:** Replace the 12-member `(4+8)` GA with CMA-ES and step the training frame cap `18k -> 40k -> 70k` once candidates saturate the current cap.
3. **Add cheap non-center evasion genes:**
   - **Closing-speed penalty:** Penalize enemies closing along the line between player and enemy.
   - **Corner-trap penalty:** Add explicit corner-proximity cost distinct from flat single-wall distance.
   - **Local centroid / open-space repulsion:** Repel the player from local enemy clusters so Arm A can roam into open space without a 40x40 arrival grid.

---

## Arm B v2 Roadmap (`Optimize Arm A -> BC -> DAgger -> RL`)

### Structural upgrades before retraining

1. **Multi-tap rollout readout (`t = 12, 36` or `t = 12, 24, 36`):** Stop evaluating `DeepSetsValueNet` only at `t = 36` in [hnnplan.rs](../crates/dodge-danger/src/hnnplan.rs). Evaluate a shared slimmer network at 2 or 3 horizons so mid-rollout crowding and rectangle traps are visible directly.
2. **Leaner encoders for lower latency:** Shrink `enemy_enc` to `10 -> 16 -> 12` and `rect_enc` to `9 -> 12 -> 8` (`~1.8k–2k` params instead of `4,601`), or filter out entities beyond `48 px`, to cut the `+55%` overhead over `Tier 1.1` (`0.633` vs. `0.409 ms/frame`).
3. **Hybrid `Arm A + residual DeepSets`:** Keep the learned `hit`, `min_clear`, and `SpawnDensityNet` base inside the planner and let `DeepSetsValueNet` predict only the multi-frame trap residual.

### Data pipeline (`Behavioral Cloning -> DAgger`)

1. **Stateless teacher (Arm A v2):** Clone the optimized `Arm A v2` policy instead of `Lookahead (Heat-Goal)` so the teacher signal has zero hidden grid state and preserves learned weights.
2. **Closed-loop DAgger:** Roll out the cloned Arm B policy on `shared_train_seeds`, collect states visited by Arm B (oversampling trajectories that die early), relabel all 9 actions with `Arm A v2`, and retrain before starting RL.

### Preferred RL fine-tuning methods

1. **Self-play TD(λ) / empirical survival-hazard learning (primary):**
   - Treat the `36`-frame physics rollout as the tactical safety layer and train `V(s_36)` to predict medium-term trap hazard across frames `37..240`.
   - Play live episodes with Arm B, compute empirical survival targets (such as discounted hazard `gamma^(t_death - t)` or `P(death within 180 frames)`), and heavily sample the final `240` frames before each death.
   - Regularize with a small KL anchor to the BC model so safe-play rankings stay intact while open-space trap avoidance improves beyond Arm A.
2. **Death-counterfactual preference RL (targeted trap patching):**
   - For each death at frame `T`, rewind saved trajectories to `T - 90 .. T - 36` and simulate all 9 candidate actions in `NativeGame` for `120–240` frames.
   - Extract pairs `(a_better, a_died)` where another action outlives the chosen action by a clear margin, then update `DeepSetsValueNet` with a pairwise margin or DPO ranking loss.

### Alternative / backup tuning options

- **Softmax-MPC PPO:** Sample actions during training from `pi(a | s) = softmax(-cost(a) / tau)` over the 9 imagined rollouts and update `DeepSetsValueNet` with PPO using truncated survival returns (`~300` frames).
- **ES on the frozen-encoder readout head:** Freeze `enemy_enc` and `rect_enc` after BC/DAgger and evolve only the readout head linear layer and scalar parameters (`~41` numbers) against live `40k` survival using [eval_utility_batch.rs](../crates/dodge-danger/examples/eval_utility_batch.rs).
