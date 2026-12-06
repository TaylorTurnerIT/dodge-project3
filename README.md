# AI-4200/5200 Project 3: A Specialist vs. a Generalist

## Problem

Dodge is a deterministic `128x128` PICO-8 survival game where a player chooses one of 9 discrete movement actions each frame to evade homing enemies, exploding kamikaze enemies, and static or moving pattern rectangles. The task is to predict survival-maximizing actions from game state or sequential visual frames. We pit a physics-structured Hamiltonian Neural Network (HNN) specialist against a low-rank adapted `Qwen/Qwen3.5-0.8B` vision-language generalist on identical held-out game seeds.

## Data

All experiments use disjoint seed sets defined in [`splits.json`](splits.json) and checked against protected-seed exclusions (`0` matches):

- **HNN trajectory datasets (Git LFS):**
  - [`hnn/data/physics_train.ndjson`](hnn/data/physics_train.ndjson) (`134 MB`, SHA-256 `f03bd41c12b95e4da3f9280d53bb21125e7c4b00b210854e0dccc893914b84a0`): seeds `3000..3009`, `439,575` matched consecutive enemy transitions (`439,573` free-flight after jump filtering).
  - [`hnn/data/physics_val.ndjson`](hnn/data/physics_val.ndjson) (`53 MB`, SHA-256 `cbd40e5e886284e00f529e8b6637003671bc3d4fde8f6cf6e0f88731e52c4880`): seeds `9500..9503`, `171,634` matched transitions.
- **Event-layer and VLM splits ([`splits.json`](splits.json)):**
  - **Train (`shared_train_seeds`):** `30001..30080` (`80` seeds across difficulties `1, 2, 3`). The event-layer builder [`hnn/build_full_model.py`](hnn/build_full_model.py) uses `30001..30012` (`88,404` frames, `23,476` close pairs).
  - **Validation (`shared_val_seeds`):** `31001..31016` (`16` seeds x `3` difficulties = `48` games). The `6,000`-frame VLM validation export (`vlm_val_6k`, stride `40`) yields `7,200` 3-frame samples (`79.6%` neutral) across frames `0..5,960`.
  - **Test (`shared_test_seeds`):** `32001..32016` (`16` seeds x `3` difficulties = `48` games), reserved for a single final evaluation. The held-out offline test export (`vlm_test`, `600` frames/game, stride `4`) yields `7,200` 3-frame samples (`86.7%` neutral) shared identically across `Specialist Tier 1.1`, `Qwen/Qwen3.5-0.8B` zero-shot, and `Qwen/Qwen3.5-0.8B` LoRA.
  - **Training VLM export (`vlm_train_6k`):** `shared_train_seeds` (`30001..30080` x `3` difficulties = `240` games, `6,000` frames/game, stride `24`) yields `59,524` 3-frame samples (`79.3%` neutral) covering the full evaluation speed envelope (`0..5,976` frames).
  - **Fidelity development cohort (`dodge083_dev_seeds`):** `1907, 2909, 3911, 4913, 5917, 6919, 7927, 8929, 9931, 10937, 11939, 12941`.
- **Visual stacks and raw pixel shards:** Raw `200,000`-frame pixel shards (`pixel_dump`, `~3.3 GB`) and `3`-frame `128x128` uint8 stacks (`[t-4, t-2, t]`, `vlm_dataset`) are excluded from Git and regenerated deterministically using the commands below.
- **Proven specialist weights:** [`models/specialist_hnn.pt`](models/specialist_hnn.pt) (SHA-256 `d0dfb17e8745ea319b3deb9469b2730a30c6d4a01079f3d7b7c038b808c59a40`), [`models/specialist_hnn_events.json`](models/specialist_hnn_events.json) (`v1`, `6,179` neural parameters + empirical event laws, SHA-256 `3fb59350d0a5732b8ea118da568ae8ee827a91695896c9ca28dd549908d51a2c`), [`models/specialist_tier1_events.json`](models/specialist_tier1_events.json) (`Tier 1.1`, `12,498` neural parameters across 8 learned modules with legacy physics/event laws removed, SHA-256 `36d41fd64bd92a1dfb2d32da0a0aebe2ba5c961832d35a93e7c83343fdd7f12b`), [`models/specialist_tier2_ga_utility.json`](models/specialist_tier2_ga_utility.json) (`Tier 2 Arm A v1`, `12,498` neural params + `21` evolved utility genes, SHA-256 `f2cadf4b3e8ac59899c04a14016531e6c06319e988221acd04fa72e8923e6716`), [`models/specialist_tier2_deepsets.json`](models/specialist_tier2_deepsets.json) (`Tier 2 Arm B v1`, `17,196` neural params + `8` scalars with `SpawnDensityNet` replacing legacy `"spawn"`, SHA-256 `df3d86fcd386de15ebab0dc837fa293a222f48aae280d9532e495c8e73473dd7`), [`models/specialist_tier2_ga_v2.json`](models/specialist_tier2_ga_v2.json) (`Tier 2 Arm A v2`, `12,498` neural params + `25` CMA-ES utility genes, SHA-256 `7fb5e15d859d97e5c9b620d55dc63a069b789d850d6b6292db34ce16fd1417b1`), and [`models/specialist_tier2_deepsets_v2.json`](models/specialist_tier2_deepsets_v2.json) (`Tier 2 Arm B v2`, `14,352` neural params + `8` scalars + `3` tap weights with multi-tap lean `DeepSetsValueNet` and `SpawnDensityNet`, SHA-256 `2607e7e91fa747f8b51274ad0596429e7bfeb80748d2579a3d9f391f6a627a9c`).

## Metric

- **Primary comparison metric (live gameplay survival):** Survival frames (`alive_frames`, capped at `6,000` frames or `100` seconds at `60` FPS) on the `48` held-out games in `shared_test_seeds` (`16` seeds x difficulties `1, 2, 3`, `patterns=true`, `powerups=false`, decision every frame). We report mean, Q1, median, minimum, deaths, capped count, and per-decision latency (with discarded heatmap and extra rollout diagnostics skipped in headless `--survival` mode). Survival directly measures task competence regardless of input modality (structured state vs. 3 raw frames).
- **Offline action metric:** Top-1 accuracy and macro-F1 over the 9 discrete actions against the matched `Exact Lookahead` oracle (`PolicyKind::Exact` in [`crates/dodge-danger/src/lib.rs`](crates/dodge-danger/src/lib.rs)) on identical `shared_test_seeds` 3-frame stacks. `Exact Lookahead` rolls out exact `NativeGame` physics under the same horizon (`36`), cost function, center pull (`0.3`), neutral tie-break (`0.25`), stateless selection (no action-switching hysteresis), and enemy + lethal-rectangle clearance as [`crates/dodge-danger/src/hnnplan.rs`](crates/dodge-danger/src/hnnplan.rs). Offline agreement therefore directly isolates how faithfully the learned HNN world model reproduces exact-physics planning decisions, and the generalist VLM trains on labels from this same matched oracle (`--teacher exact`).
- **Specialist physics metrics:** Validation velocity RMSE (`p_rmse`), 30-frame open-loop trajectory error (`px`), arrival-field correlation and MAE (`hnn/arrival_hnn.py`), and multi-horizon first-hit precision/recall (`fidelity`).

## Work that influenced your approach

- **Hamiltonian Neural Networks (Greydanus, Dzamba, and Yosinski, 2019, https://arxiv.org/abs/1906.01563):** Parameterizing a scalar potential $U(q_{\text{enemy}} - q_{\text{player}}, \text{kind})$ whose negative autograd gradient yields enemy acceleration $-\nabla_q U$, extended with a learned scalar dissipation rate $\Gamma > 0$ (port-Hamiltonian system) and an empirical event layer.
- **Low-Rank Adaptation (Hu et al., 2021, https://arxiv.org/abs/2106.09685):** Adapting a frozen multimodal transformer via rank-16 LoRA adapters on attention and MLP projections so adaptation trains `<1%` of parameters on HPC GPUs.
- **Single-pass decision scoring:** Reading class logits from the final prompt slot in one forward pass instead of calling autoregressive `.generate()`, keeping inference latency constant per decision step.

## The model you built

### Architecture and invariances
[`hnn/physics.py`](hnn/physics.py) models enemy dynamics in canonical relative coordinates with `4,738` trainable parameters:

- **Potential network $U$:** `Linear(7, 64) -> Tanh -> Linear(64, 64) -> Tanh -> Linear(64, 1)` taking normalized relative offset $(q_{\text{enemy}} - q_{\text{player}}) / 64$ and 5-class enemy one-hot kind (`4,737` parameters).
- **Dissipation:** Single learned scalar `raw_gamma` mapped via `softplus` to $\Gamma \approx 0.01017$ (matching engine friction $1 - \Gamma \approx 0.98983$ vs. true $0.98999$).
- **Event layer and Rust planner:** [`hnn/build_full_model.py`](hnn/build_full_model.py) fits the `10 -> 32 -> 32 -> 1` pair-collision MLP ([`hnn/events.py`](hnn/events.py)), explosion growth law (`start=1.0`, `rate=1.0`, `peak=30.0`), static/moving pattern rectangle law (`sh_step=0.01999`, `lethal_at=2.0`), spawn rates ([`hnn/spawns.py`](hnn/spawns.py)), speed-conditioned bounce curves ([`hnn/bounce.py`](hnn/bounce.py), [`hnn/bounce_curve.py`](hnn/bounce_curve.py)), and kamikaze parameters (`accel=0.009994`, `rate_step=0.009995`), consumed by [`crates/dodge-danger/src/hnnplan.rs`](crates/dodge-danger/src/hnnplan.rs). Note: `hnn/features.py` is absent from the source study and unused by `hnn/train.py`.

#### Tier 1.1 learned transition upgrade (`models/specialist_tier1_events.json`)
To eliminate `v1`'s hardcoded physics and event laws (`kamikaze_acceleration`, `kamikaze_rate`, `blast`, `rect`, `bounce_curve`, `crush`), [`hnn/train_tier1.py`](hnn/train_tier1.py) trains five additional tiny MLPs on black-box observations emitted by [`crates/dodge-danger/examples/tier1_probe.rs`](crates/dodge-danger/examples/tier1_probe.rs) (`30001..30010` train, `30011..30012` internal val):

- **`PlayerDynamicsNet` (`3 -> 6 -> 2` ReLU, axis-shared, `38` params):** Fit by IRLS plus two residual wall hinges and Adam polish to match player movement and `[2, 125]` wall clamping (`val_rmse = 4.83e-6`, `36`-step open-loop mean `0.000660 px` / max `0.00584 px`, clean coasting max `0.00165 px`).
- **`KamikazeRateNet` (`5 -> 16 -> 16 -> 1` Tanh, `385` params):** Learns relative kamikaze clock slowdown and recovery (`val_mae = 0.00152`, `val_rmse = 0.00257`).
- **`ReboundNet` (`18 -> 48 -> 48 -> 3` ReLU, `3,411` params):** Learns arena-wall reflections and pattern-rectangle velocity rebounds (`val_rmse = 0.05208`, bounce classification accuracy `0.99399`, clean `wall_nobounce_rmse = 0.01416`).
- **`LifecycleNet` (`8 -> 24 -> 16 -> 6` Tanh, `718` params):** Learns blast size evolution, kamikaze-to-blast spawning, pair-collision delay, and static-rectangle dying transitions (`val_reg_rmse = 0.01796`, `val_cls_acc_min = 0.99973`).
- **`RectDynamicsNet` (`14 -> 32 -> 32 -> 7` ReLU, `1,767` params):** Learns moving and static pattern rectangle motion, warning progress, and lethality (`val_rmse = 0.00585`, `val_cls_acc_min = 0.99934`, `36`-frame drift `9.95e-14 px`).

Combined with `PotentialNet` (`4,737`), `gamma` (`1`), and `PairCollisionNet` (`1,441`), **Tier 1.1** totals **`12,498` neural parameters** across 8 learned modules ([`docs/evidence/tier1_training_summary.json`](docs/evidence/tier1_training_summary.json)). In [`crates/dodge-danger/src/hnnplan.rs`](crates/dodge-danger/src/hnnplan.rs), inference stays bit-identical while avoiding redundant work via flattened weights, a `16`-entry adult-enemy `lifecycle_net` cache, and single-pass `rect_net` preroll across the 9 candidate actions. Non-transition inputs outside Tier 1 stay explicit: Tier 2 cost and spawn weights (`spawn` and rollout objective) plus **Tier 3** exact state inputs (`read_exact_bodies`, `rect_snapshot`, `privileged_view().speed`, and `difficulty`).

#### Tier 2 learned cost and spawn shootout (`shared_train_seeds` `30013..30060`)
Built directly on top of frozen `Tier 1.1`, two Tier 2 arms compare black-box evolutionary cost tuning against neural set-value + spawn-density learning:

- **Arm A v1 — Evolved GA Utility (`models/specialist_tier2_ga_utility.json`, `12,498` neural params + `21` evolved scalar genes):** [`hnn/evolve_tier2_utility.py`](hnn/evolve_tier2_utility.py) evolves 21 `UtilityCost` weights over 8 generations using an elitist `(4+8)` GA on D2/D3 `shared_train_seeds` (`30013..30060`) via [`crates/dodge-danger/examples/eval_utility_batch.rs`](crates/dodge-danger/examples/eval_utility_batch.rs), followed by a 16-game `40k` `shared_val_seeds` tournament selecting `evolved_elite_2` ([`docs/evidence/tier2_ga_evolution_summary.json`](docs/evidence/tier2_ga_evolution_summary.json)).
- **Arm B v1 — Permutation-Invariant DeepSets + SpawnDensityNet (`models/specialist_tier2_deepsets.json`, `17,196` neural params + `8` scalars):** Eliminates the legacy `"spawn"` table by training `SpawnDensityNet` (`4 -> 16 -> 1` ReLU, `97` params, `val_auroc = 0.9933`, `0.0000` interior rate) via teacher-student Bayes density-ratio distillation on `860,682` spawn samples from [`crates/dodge-danger/examples/tier2_probe.rs`](crates/dodge-danger/examples/tier2_probe.rs). `DeepSetsValueNet` (`enemy_enc 10 -> 32 -> 24` [`1,144`p], `rect_enc 9 -> 24 -> 16` [`640`p], `head 86 -> 32 -> 1` [`2,817`p] = `4,601` params) trains on `8,987` train / `1,800` val action-cost decisions from the `Lookahead (Heat-Goal)` oracle (`0.5533` val top-1 agreement, `0.7661` top-2, `0.8364` rank correlation), then calibrates `8` rollout scalars with a 16-candidate Stage-2 ES on `30013..30018` D2/D3 at `18k` (`12/12` capped, [`docs/evidence/tier2_deepsets_training_summary.json`](docs/evidence/tier2_deepsets_training_summary.json)).
- **Arm A v2 — Trust-Region CMA-ES 25-Gene Utility (`models/specialist_tier2_ga_v2.json`, `12,498` neural params + `25` evolved genes):** Extends `UtilityCost` with four evasion genes (`closing_w`, `corner_w`, `corner_margin`, `centroid_w`) and runs trust-region pure-NumPy CMA-ES ([`hnn/evolve_tier2_arm_a_v2.py`](hnn/evolve_tier2_arm_a_v2.py), `sigma=0.07`, baseline-relative `delta_fitness`, balanced D1/D2/D3 `30k -> 40k` on `30013..30064`), selecting `cma_elite_3` on a disjoint 24-game `40k` train holdout (`30065..30072`: `34,056.8` mean, `min 9,479` vs. `32,707.1` default and `31,236.0` Arm A v1; [`docs/evidence/tier2_ga_v2_evolution_summary.json`](docs/evidence/tier2_ga_v2_evolution_summary.json)).
- **Arm B v2 — Multi-Tap Lean DeepSets + SpawnDensityNet (`models/specialist_tier2_deepsets_v2.json`, `14,352` neural params + `8` scalars + `3` tap weights):** Shrinks `DeepSetsValueNet` to `1,757` params (`enemy_enc 10 -> 16 -> 12` [`380`p], `rect_enc 9 -> 12 -> 8` [`224`p], `head 46 -> 24 -> 1` [`1,153`p]), adds `entity_radius = 64.0`, and evaluates at three rollout taps (`[12, 24, 36]`) alongside `SpawnDensityNet` (`97`p, legacy `"spawn"` removed). [`hnn/train_tier2_arm_b_v2.py`](hnn/train_tier2_arm_b_v2.py) and [`crates/dodge-danger/examples/tier2_b_v2_probe.rs`](crates/dodge-danger/examples/tier2_b_v2_probe.rs) run Stage-1 BC from frozen Arm A v2 (`val_top1 = 0.8438`, `val_top2 = 0.9578`, `rank_corr = 0.9730`), Stage-2 closed-loop DAgger (`33,215` train / `6,684` val states, `val_top1 = 0.8055`, `rank_corr = 0.9739`), two rounds of self-play TD + death-counterfactual RL (`96` episodes at `40k`, `45` deaths, `270` CF checkpoints), and Stage-4 scalar + `tap_weights` calibration ES (`35k` cap on `30037..30042`: `31,277.8 -> 32,367.9`, `14/18` capped; [`docs/evidence/tier2_deepsets_v2_training_summary.json`](docs/evidence/tier2_deepsets_v2_training_summary.json)). On the disjoint 18-game `40k` train holdout (`30037..30042`), `stage1` (`34,334.2`) led `bc_dagger` (`33,527.1`) and all RL checkpoints (`29,796.4..32,467.0`), so the holdout gate carried `stage1` into Stage-4 ES.

#### Architecture diagrams (overview, full v2 schematic, and v1 comparison)
- **High-level IEEE paper overview:** [`hnn/render_torch_canvas_arch_overview.py`](hnn/render_torch_canvas_arch_overview.py) renders the simplified Tier 3 / Tier 1 / Tier 2 architecture overview (`docs/figures/arch_specialist_hnn_overview.{svg,png}`, `paper/figures/arch_specialist_hnn_overview.pdf`).
- **Full Tier 1.1 + Tier 2 v2 schematic:** [`hnn/render_torch_canvas_arch_v2.py`](hnn/render_torch_canvas_arch_v2.py) renders every module, width, and parameter count (`docs/figures/arch_specialist_hnn_v2.{svg,png}`).
- **Original v1 Torch Canvas diagrams:** Generated by [`hnn/render_torch_canvas_arch.py`](hnn/render_torch_canvas_arch.py) in the visual style of Jesse Roberts' [Torch Canvas](https://github.com/JesseTNRoberts/torch-canvas). You can open the standalone `4,738`-parameter PyTorch `Physics` module interactively in Torch Canvas using [this `#zip=` diagram link](https://jessetnroberts.github.io/torch-canvas/#zip=xVPLbtswELzrKxY-UY2s2onzQABdgxzaIEDSUxAQrLWKiUqkTFJOnK_vUtTDcppeeigPhsWdmX3MUla1Ng6cNutNJA8-UqVAWFDq-DYtGrV2UitResBNFEXrUlgL99qhclKUd-gY4b7rvCkxvo6Azmw2uyeV-a2oZOm0kkJB3RPgB9tyVFjtYQ5bXpdijyaBX1Ll8TWsksuzS6iFEZVNSSdqBXMsgHOppOOcWSyLgLfZeQKvMneb7GLV5fbHNjUaFqcDJR5DRE5bLmRBYxpS6ChADT3gtgkFswHhD4W-SYXCsFM4CQpdDXFyDHwUasM-Xnf8lvRv3OUBIB5HVWjzKkzeTertYDIGXWPU0Cp7i1NLfeI7svkyHt3d7K1c2z8Z-1DjmoYirYPbuzsIRtYBD8zbdwXOCKnEzxI7I-P_4eS4cNl0W0O-Q-ey4MGUb8QrfxFVJcI-3PtO0FE14W0UTVkytkziBOZn6SL-dPy6KCy60CbXCjeaPnYJGOHwoNMAo1zhT2po_6RBy1-MyDl7NA2OBRYoyEf0nYdq1sKxp07iK1ys0sUk4XMCuawyb3EvQcaZlz0JTIfFeukRyXwFSTzkEo3T_ir1PyzopLapaFuHZteGZNDXXm-yo9pJBEls7unDbT_pm9TqwtVlY9nUhVFgxxW--Unt6AEGtXnH_wK7AbbtYd1YTtqJe0gbOH4SAZ700SiSflEVec45ZBnMOK9oqzmfBc8qnWO7Wt1TCfUNLoZRGaFyxa4SOA3hA0sGzDsabT3m_APm6TqBxTMhl-mije0-VW5764PEbhU7u6etEaqtnf11MaPf).

![High-level Specialist Architecture Overview](docs/figures/arch_specialist_hnn_overview.png)

![Specialist HNN architecture (Torch Canvas style)](docs/figures/arch_specialist_hnn.png)

![Exact Lookahead architecture (Torch Canvas style)](docs/figures/arch_exact_lookahead.png)

### Intentional training
- **Symmetry augmentation (`--augment d4`):** Exact 2D Dihedral Group $D_4$ orthogonal signed-permutation transforms (`D4_MATRICES`) applied per training batch to relative position, velocity, and target next velocity, preserving Dodge's isotropic friction and axis-wise homing force.
- **Regularization (`--weight-decay 1e-4`):** `AdamW` weight decay on `model.potential` weights only, leaving `raw_gamma` unpenalized so friction estimation stays unbiased.
- **Schedule and early stopping (`--warmup-epochs 3 --patience 10`):** Linear warmup (`0.1 * lr` to `3e-3`) followed by cosine decay, restoring the lowest validation `p_rmse` checkpoint.

![Specialist training and validation curves](docs/figures/hnn_training_curves.png)

![Specialist ablation and data-scaling curves](docs/figures/hnn_ablation.png)

#### Specialist ablation and data scaling (`seed 1907`, `40` epochs, `physics_val.ndjson`)

| Variant / Fraction | Clean Train Samples | Best Epoch | Val `p_rmse` | Coast `p_rmse` | 30-Frame Rollout Error |
|---|---:|---:|---:|---:|---:|
| Baseline (`none`, no WD, no warmup) | 439,573 | 35 | 0.00151 | 0.00999 | 0.340 px (coast 5.667 px) |
| + D4 Symmetry Augmentation | 439,573 | 38 | 0.00151 | 0.00999 | 0.325 px (coast 5.667 px) |
| **Full Upgraded** (`d4` + WD `1e-4` + warmup + ES) | **439,573** | **40** | **0.00151** | **0.00999** | **0.326 px (coast 5.667 px)** |
| Full Upgraded — 10% data | 43,957 | 39 | 0.00456 | 0.00999 | 1.485 px |
| Full Upgraded — 25% data | 109,893 | 40 | 0.00211 | 0.00999 | 0.694 px |
| Full Upgraded — 50% data | 219,786 | 40 | 0.00154 | 0.00999 | 0.374 px |

#### Arrival-field, field-validator, and fidelity checks
- **Arrival field ([`hnn/arrival_hnn.py`](hnn/arrival_hnn.py)):** Correlation `0.954` (coasting `0.930`), MAE all cells `0.34` frames (coasting `0.48`), MAE on hit cells `3.33` frames (coasting `4.74`), `hit<=12` precision `0.79` / recall `0.99`, `hit<=24` precision `0.93` / recall `0.93`.
- **Exact neutral field (`validate_field`):** `840/840` exact across difficulties 1, 2, and 3 (`0.00` mean abs error, `0` worst error).
- **First-hit fidelity (`models/specialist_hnn_events.json` `v1`):**
  - On `dodge083_dev_seeds` (`5,220` cases): horizon 24 precision `1.000` / recall `1.000` / MAE `0.000`; horizon 36 precision `1.000` / recall `0.997` / MAE `0.008` (`284/284` exact on enemy contact). Matches [`models/physics_events.json`](models/physics_events.json).
  - On `shared_val_seeds` (`6,960` cases): horizon 24 precision `0.991` / recall `1.000` / MAE `0.000`; horizon 36 precision `1.000` / recall `0.992` / MAE `0.004`.
- **First-hit fidelity (`models/specialist_tier1_events.json` `Tier 1.1`):**
  - On `dodge083_dev_seeds` (`5,220` cases): horizon 24 precision `1.000` / recall `1.000` / MAE `0.000`; horizon 36 precision `1.000` / recall `0.997` / MAE `0.008` (`284/284` exact on enemy contact, [`docs/evidence/specialist_tier1_fidelity_dodge083.json`](docs/evidence/specialist_tier1_fidelity_dodge083.json)).
  - On `shared_val_seeds` (`6,960` cases): horizon 24 precision `0.991` / recall `1.000` / MAE `0.000`; horizon 36 precision `1.000` / recall `0.992` / MAE `0.004` ([`docs/evidence/specialist_tier1_fidelity_val.json`](docs/evidence/specialist_tier1_fidelity_val.json)).

## The generalist

- **Foundation model:** `Qwen/Qwen3.5-0.8B` (`852,985,920` frozen base parameters, Apache 2.0), a natively multimodal vision-language transformer designed for multi-image sequential inputs.
- **Adaptation ([`generalist/model.py`](generalist/model.py), [`generalist/train_lora.py`](generalist/train_lora.py)):** All base vision and language weights stay frozen while rank-16 PEFT LoRA adapters (`lora_alpha=32`, `lora_dropout=0.05`, **`6,389,760` trainable parameters = `0.74%`** of `859,375,680` total) attach to `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` across the language layers. Three sequential `128x128` PICO-8 RGB frames (`[t-4, t-2, t]`, upscaled 2x) and an `A..I` action prompt run through **one forward pass** (`use_cache=False`, no `.generate()`). Invoking the inner multimodal backbone directly skips the unused `[B, 302, 248320]` full-vocabulary `lm_head` GEMM and projects only the final non-padding hidden state onto the 9 action rows (`0.00` logit difference). Live evaluation caches frozen vision-encoder frame embeddings in a 5-frame ring buffer so each rendered frame encodes once instead of three times (`0.00` logit difference).
- **Two-stage pixels-only LoRA ([`docs/evidence/generalist_lora_training_history.json`](docs/evidence/generalist_lora_training_history.json)):** Trained locally on an Apple M4 Pro (MPS `bf16`, effective batch size `32` = `8 x 4`, AdamW `weight_decay=0.01`, `5%` linear warmup + cosine decay, exact $D_4$ frame+action augmentation, `sqrt_inv` class weights) against `Exact Lookahead` labels from `vlm_train_6k` (`0..5,976` frames):
  - **Stage 1 (`3` epochs, `seed 1907`, `lr=2e-4`, `25%` stratified subset with `30%` neutral retention -> `6,592` samples):** `train_loss` `1.874 -> 1.585`, `val_loss` `1.499 -> 1.165`, `val_macro_f1` `0.1007 -> 0.2103`.
  - **Stage 2 (`3` resumed epochs, `seed 1908`, `lr=1.5e-4`, `35%` subset with `15%` neutral retention -> `6,666` samples):** `train_loss` `1.671 -> 1.464`, `val_loss` `1.067 -> 1.037 -> 1.057`, `val_macro_f1` `0.2007 -> 0.2470`.
- **Equal-information Tier 3 input ablation (`--input-mode state` and `--input-mode pixels_state`):** To separate visual perception limits from reactive behavioral cloning, we also exported the exact Tier 3 engine state read by the HNN (`vlm_dataset --include-state`, `vlm_bridge`, verified bit-for-bit identical across `550` frames and `100%` identical to `vlm_test` across all `7,200` labels and `frames.bin` SHA-256) and trained matching rank-16 LoRA adapters (`B=4 x grad_accum=8 = 32`, `lr=2e-4`, `neutral_keep_ratio=0.18`, exact joint $D_4$ augmentation across frames and coordinates):
  - **Tier 3 State Only ([`docs/evidence/generalist_state_lora_training_history.json`](docs/evidence/generalist_state_lora_training_history.json)):** `7,242` balanced samples, `4` epochs, best epoch `3` (`val_loss = 0.8151`, `val_acc = 0.7750`, `val_macro_f1 = 0.3373`).
  - **Pixels + Tier 3 State ([`docs/evidence/generalist_pixels_state_lora_training_history.json`](docs/evidence/generalist_pixels_state_lora_training_history.json)):** `6,207` balanced samples, best epoch `3` (`val_loss = 0.8390`, `val_acc = 0.7658`, `val_macro_f1 = 0.3870`).

![Qwen3.5-0.8B Rank-16 LoRA training curves](docs/figures/qwen_lora_training_curves.png)

## Results

Held-out test comparison on `shared_test_seeds` (`32001..32016` x difficulties `1, 2, 3` = `48` games, cap `6,000` frames, and the identical `7,200`-sample offline test set `vlm_test`). Single-stream decision latency is measured on the **same Apple M4 Pro host** (`1T` CPU for native planners over 9 validation games in [`docs/evidence/same_host_latency_m4pro.json`](docs/evidence/same_host_latency_m4pro.json); `B=1` MPS for Qwen over the 48 test games):

| Model | Input | Neural Params (Trainable) | Offline Top-1 Acc | Offline Macro-F1 | Test Mean Frames | Test Q1 | Test Median | Test Min | Capped (`48`) | M4 Pro Latency (`1T / B=1`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exact Lookahead (Reference) | Exact simulator state | 0 | 1.0000 (ref) | 1.0000 (ref) | 6000.0 | 6000 | 6000.0 | 6000 | 48 / 48 | 0.093 ms/f (`10,797 fps`) |
| **Specialist HNN (`v1`)** | Privileged state (HNN + rules) | **6,179** (`6,179`) | **0.9704** | **0.8655** | **5964.4** | **6000** | **6000.0** | **4290** | **47 / 48** | **0.207 ms/f** (`4,838 fps`) |
| **Specialist HNN (`Tier 1.1`)** | Privileged state (8 learned nets) | **12,498** (`12,498`) | **0.9669** | **0.8696** | **5996.1** | **6000** | **6000.0** | **5813** | **47 / 48** | **0.379 ms/f** (`2,638 fps`) |
| **Tier 2 Arm A v2 (`CMA-ES Utility`)** | Privileged state (`Tier 1.1` + 25 genes) | **12,498** (+`25` genes) | — | — | **6000.0** | **6000** | **6000.0** | **6000** | **48 / 48** | **0.553 ms/f** (`1,807 fps`) |
| **Tier 2 Arm B v2 (`Multi-Tap DeepSets`)** | Privileged state (11 nets + 11 scalars) | **14,352** (`14,352`) | — | — | **5823.9** | **6000** | **6000.0** | **1921** | **45 / 48** | **0.455 ms/f** (`2,200 fps`) |
| **Qwen/Qwen3.5-0.8B (Pixels LoRA, r=16)** | 3 RGB frames (`128x128`) | **859.38M** (`6.39M`, `0.74%`) | **0.7963** | **0.2756** | **258.8** | **209** | **242.0** | **153** | **0 / 48** | **152.8 ms/f** (`6.5 fps`, MPS cached) |
| Random Baseline | None | 0 | 0.1111 (exp) | 0.1111 (exp) | 252.8 | 195 | 249.0 | 126 | 0 / 48 | 0.0003 ms/f |
| Qwen/Qwen3.5-0.8B (Pixels+State Zero-shot) | 3 RGB frames + Tier 3 state | 852.99M (`0`) | 0.0308 | 0.0066 | 195.0 | 148 | 196.0 | 146 | 0 / 48 | 158.8 ms/f (`6.3 fps`, MPS cached) |
| **Qwen/Qwen3.5-0.8B (State-Only LoRA, r=16)** | Tier 3 state text only | **859.38M** (`6.39M`, `0.74%`) | **0.8292** | **0.3354** | **183.2** | **153** | **187.0** | **153** | **0 / 48** | **105.4 ms/f** (`9.5 fps`, MPS) |
| **Qwen/Qwen3.5-0.8B (Pixels+State LoRA, r=16)** | 3 RGB frames + Tier 3 state | **859.38M** (`6.39M`, `0.74%`) | **0.8175** | **0.3107** | **183.2** | **153** | **187.0** | **153** | **0 / 48** | **213.1 ms/f** (`4.7 fps`, MPS cached) |
| Qwen/Qwen3.5-0.8B (Pixels Zero-shot) | 3 RGB frames (`128x128`) | 852.99M (`0`) | 0.8604 | 0.1041 | 183.2 | 153 | 187.0 | 153 | 0 / 48 | 203.3 ms/f (`4.9 fps`, MPS) |
| Qwen/Qwen3.5-0.8B (State-Only Zero-shot) | Tier 3 state text only | 852.99M (`0`) | 0.0318 | 0.0125 | 182.0 | 138 | 179.5 | 135 | 0 / 48 | 71.2 ms/f (`14.0 fps`, MPS) |

Additional Tier 2 v1 checkpoints (`Arm A v1` and `Arm B v1`) are recorded in [`VERIFICATION.md`](VERIFICATION.md) and the endurance table below. Single-stream `B=1` latencies for the four Tier 3 state modes are measured in [`docs/evidence/same_host_latency_qwen_modes_m4pro.json`](docs/evidence/same_host_latency_qwen_modes_m4pro.json) (`3` validation games each), while the 48-game survival benchmarks used bit-exact lockstep batching (`--eval-batch-size 4`, `0.0000e+00` logit parity with `B=1`).

On held-out `shared_test_seeds` (`6,000`-frame cap), zero-shot `Qwen/Qwen3.5-0.8B` on pixels ([`docs/evidence/generalist_zeroshot_offline.json`](docs/evidence/generalist_zeroshot_offline.json), [`docs/evidence/generalist_zeroshot_gameplay.json`](docs/evidence/generalist_zeroshot_gameplay.json)) predicts `neutral` on `99.2%` of frames (`0.8604` acc, `0.1041` macro-F1, `183.2` live frames), while zero-shot `State-Only` and `Pixels+State` collapse onto `up` (`98.6%` / `100%` recall, `182.0` / `195.0` live frames). Rank-16 LoRA on pixels ([`docs/evidence/generalist_lora_offline.json`](docs/evidence/generalist_lora_offline.json), [`docs/evidence/generalist_lora_gameplay.json`](docs/evidence/generalist_lora_gameplay.json)) breaks neutral collapse (`0.2756` macro-F1, `258.8` live survival, D3 **`273.9`** vs. Random `205.2`).

**Equal-information Tier 3 ablation and causal confusion ([`docs/evidence/generalist_causal_confusion_probe.json`](docs/evidence/generalist_causal_confusion_probe.json)):** Supplying the exact Tier 3 engine state raises offline macro-F1 monotonically (`0.2756` pixels -> `0.3107` pixels+state -> `0.3354` state-only), yet **inverts** closed-loop live survival back down to `183.2` frames (`48/48` stationary `normal_enemy` deaths) for both state-conditioned LoRA models. Direct counterfactual intervention on live frame `205` (`D1 seed=32001`, enemy `3.1 px` away, identical enemies and RGB frames) isolates the exact mechanism (de Haan et al., NeurIPS 2019): at rest (`v=(0,0)`), both models predict `neutral` (`0.842` / `0.863`) even when shifted off-center (`0.820` / `0.875`), whereas intervening only on player velocity `v=(+1.2,0)` drops `P(neutral)` to `0.090` / `0.036` and flips predictions to `right` (`0.708` / `0.830`), and `v=(-1.2,0)` flips both to `left` (`0.578` / `0.647`). Behavioral cloning learns the spurious velocity-copy shortcut (`a_t ≈ sign(v_t)`), inflating offline F1 on moving teacher trajectories while paralyzing the agent at rest in live play.

![Generalist input modality ablation and causal confusion intervention](docs/figures/generalist_input_modality_ablation.png)

On `shared_val_seeds` at `6,000` frames, `Specialist HNN (v1)`, `Specialist HNN (Tier 1.1)`, and `Tier 2 Arm B v2` all cap **`48/48`** games, Arm A v2 caps `46/48` (`5,873.2` mean, `min 965`), and Arm A v1 caps `45/48` (`5,868.1` mean, `min 2,066`). At `40,000` frames on `shared_val_seeds` (`48` games, `--threads 12` Xeon), `v1` reaches `35,825.7` mean (`34/48` capped), `Tier 1.1` reaches `34,055.7` (`31/48` capped), Arm A v1 reaches `32,897.7` (`30/48` capped), Arm B v2 reaches **`31,730.8`** (`29/48` capped, `min 6,380`), Arm A v2 reaches `31,074.6` (`25/48` capped), and Arm B v1 reaches `19,584.8` (`8/48` capped).

![Held-out test survival comparison](docs/figures/comparison_test_survival.png)

### 100,000-Frame Endurance and Max-Speed Comparison (`shared_test_seeds`, `48` games)

Running headless `--survival` out to `100,000` frames with diagnostic path allocations disabled exposes survival and latency differences across all planners ([`docs/evidence/lookahead_heatgoal_test_100k.json`](docs/evidence/lookahead_heatgoal_test_100k.json), [`docs/evidence/exact_lookahead_test_100k.json`](docs/evidence/exact_lookahead_test_100k.json), [`docs/evidence/specialist_test_100k.json`](docs/evidence/specialist_test_100k.json), [`docs/evidence/specialist_tier1_test_100k.json`](docs/evidence/specialist_tier1_test_100k.json), [`docs/evidence/specialist_tier2_ga_test_100k.json`](docs/evidence/specialist_tier2_ga_test_100k.json), [`docs/evidence/specialist_tier2_deepsets_test_100k.json`](docs/evidence/specialist_tier2_deepsets_test_100k.json), [`docs/evidence/specialist_tier2_ga_v2_test_100k.json`](docs/evidence/specialist_tier2_ga_v2_test_100k.json), [`docs/evidence/specialist_tier2_deepsets_v2_test_100k.json`](docs/evidence/specialist_tier2_deepsets_v2_test_100k.json)):

| Planner | Mean Frames | Q1 | Median | Min | Deaths | Capped (`48`) | D1 Mean (`16`) | D2 Mean (`16`) | D3 Mean (`16`) | Latency & Host |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Lookahead (Heat-Goal) | 88009.4 | 100000 | 100000.0 | 6921 | 10 | 38 / 48 | 95572.4 | 89970.0 | 78485.6 | 0.1512 ms/f (`6,613 fps`, M-series 2T) |
| Exact Lookahead (HNN Cost) | 81290.9 | 59687 | 100000.0 | 11638 | 22 | 26 / 48 | 81055.7 | 72766.3 | 90050.6 | 0.0613 ms/f (`16,325 fps`, M-series 2T) |
| **Specialist HNN (`v1`, `25k` probe)** | **65184.0** | **37634** | **72431.0** | **4290** | **35** | **13 / 48** | **78515.6** | **71257.2** | **45779.2** | **0.0953 ms/f** (`10,488 fps`, M-series 2T) |
| **Specialist HNN (`Tier 1.1`, 8 nets)** | **60250.8** | **31716** | **52393.0** | **5813** | **36** | **12 / 48** | **72310.3** | **66507.6** | **41934.4** | **0.4091 ms/f** (`2,445 fps`, Xeon 12T) |
| **Tier 2 Arm A v1 (`GA Utility`)** | **55563.5** | **32033** | **53749.5** | **7838** | **39** | **9 / 48** | **57073.6** | **62652.0** | **46964.9** | **0.4279 ms/f** (`2,337 fps`, Xeon 12T) |
| **Tier 2 Arm A v2 (`CMA-ES Utility`)** | **46845.6** | **26598** | **43878.5** | **9980** | **46** | **2 / 48** | **67563.9** | **36433.6** | **36539.2** | **0.5062 ms/f** (`1,975 fps`, Xeon 12T) |
| **Tier 2 Arm B v2 (`Multi-Tap DeepSets`)** | **38113.1** | **17551** | **32271.5** | **1921** | **43** | **5 / 48** | **50845.7** | **32546.6** | **30947.1** | **0.6084 ms/f** (`1,644 fps`, Xeon 12T) |
| **Tier 2 Arm B v1 (`DeepSets + SpawnNet`)** | **34433.2** | **10245** | **28795.5** | **612** | **43** | **5 / 48** | **33015.4** | **38897.2** | **31387.0** | **0.6333 ms/f** (`1,579 fps`, Xeon 12T) |
| Specialist HNN (`v1`, `2.5k` probe) | 55057.5 | 29767 | 49966.0 | 9732 | 41 | 7 / 48 | 72246.2 | 40444.6 | 52481.6 | 0.0918 ms/f (`10,888 fps`, M-series 2T) |

**Controlled `bounce_curve` probe comparison:** Rebuilding `models/specialist_hnn_events.json` with `--bounce-frames 25000` (default) kept all 8 non-`bounce_curve` keys (`blast`, `collision`, `gamma`, `kamikaze_acceleration`, `kamikaze_rate`, `layers`, `rect`, `spawn`) byte-for-byte identical to the preserved `2,500`-frame baseline ([`docs/evidence/specialist_test_100k_probe2500.json`](docs/evidence/specialist_test_100k_probe2500.json)). Extending the high-speed rebound curve from game speed `1.3125` out to `2.9375` raised Difficulty 2 mean survival by `+76.2%` (`40,444.6` to `71,257.2`, capping `6/16` games to tie `Exact Lookahead`) and overall mean survival by `+18.4%` (`55,057.5` to `65,184.0`, `7/48` to `13/48` capped).

![100,000-frame endurance comparison](docs/figures/comparison_test_100k.png)

## Interpretation

The completed specialist, generalist, and exact-physics benchmarks separate four effects cleanly (detailed in the accompanying IEEE TAI paper [`paper/main.pdf`](paper/main.pdf)):

- **Privileged world-model planning vs. pixel-input VLM control:** On identical held-out seeds and the same Apple M4 Pro host, `Specialist HNN (Tier 1.1)` (`12,498` neural params) survives **`23.2x` longer** (`5,996.1` vs. `258.8` frames at the `6,000`-frame cap), runs **`403x` faster** per decision (`0.379 ms` vs. `152.8 ms`, clearing the `16.67 ms` `60` Hz real-time budget by `44x` while Qwen exceeds it by `9.2x`), and uses **`68,761x` fewer total parameters** (`511x` fewer trained parameters) than `Qwen/Qwen3.5-0.8B` LoRA. This is a system-level contrast rather than an equal-information contest: the specialist reads exact current coordinates (Tier 3) and searches 36 frames ahead, whereas the generalist must infer positions, velocities, and evasion from three `128x128` RGB images in a single reactive pass.
- **Equal-information Tier 3 ablation and causal confusion:** Supplying `Qwen/Qwen3.5-0.8B` with the exact Tier 3 engine state read by the HNN (`State-Only` and `Pixels + State`) proves that the specialist-generalist gap is not merely a perception disadvantage. Adding Tier 3 state raises offline teacher agreement (`macro_f1`: `0.2756 -> 0.3107 -> 0.3354`) yet degrades live survival from `258.8` back to `183.2` frames because offline behavioral cloning latches onto the player's own velocity `v` as a causal-confusion shortcut (`a_t ≈ sign(v_t)`), verified by counterfactual velocity intervention (`P(neutral)` drops `24x` from `0.863` to `0.036` when flipping `v=(0,0)` to `v=(+1.2,0)` on identical enemies and pixels). The HNN specialist avoids this failure mode structurally because it learns forward physics transitions and evaluates counterfactual 36-frame rollouts rather than imitating actions from `v`.
- **Zero-shot collapse vs. rank-16 LoRA adaptation:** Zero-shot `Qwen/Qwen3.5-0.8B` collapses onto a single constant action across all three modalities (`neutral` on pixels, `up` on state/multimodal). Adapting `0.74%` of parameters with LoRA breaks neutral collapse on pixels (`0.2756` macro-F1 across `8/9` classes, `+41.3%` live survival to `258.8`, and `+33.5%` over `Random` on D3: `273.9` vs. `205.2`), while `State-Only` still runs `278x` slower than `Tier 1.1` on the same M4 Pro host (`105.4 ms` vs. `0.379 ms`).
- **Cost function and planning heuristic:** `Lookahead (Heat-Goal)` avoids safe-zone center camping via its 40x40 arrival heat field (`GOAL_MIN_DISTANCE` pacing), which increases survival on D1 (`95,572.4` vs. `81,055.7`) and D2 (`89,970.0` vs. `72,766.3`). However, `Exact Lookahead (HNN Cost)` outperforms `Lookahead (Heat-Goal)` on the hardest Difficulty 3 games (`90,050.6` mean and `13/16` capped vs. `78,485.6` and `11/16` capped) while running `2.47x` faster (`0.0613` vs. `0.1512 ms/frame`).
- **Learned physics (`v1` vs. `Tier 1.1`) and Tier 2 scoring (`Arm A` vs. `Arm B`):** Replacing `v1`'s empirical laws with 8 learned transition networks (`Tier 1.1`, `12,498` params) preserves short-horizon accuracy (`0.9669` top-1, `0.8696` macro-F1, `47/48` test `6k` capped) and retains `92.4%` of `v1`'s `100k` endurance (`60,250.8` vs. `65,184.0`). Neither learned Tier 2 scoring arm beats default clearance scoring in mean `100k` endurance (`Arm A v2`: `46,845.6`, highest specialist minimum `9,980`; `Arm B v2`: `38,113.1`, removing the empirical spawn table and improving on Arm B v1 across every metric).

## Install and reproduce

Prerequisites: Rust (`rust-toolchain.toml` pins `1.97.1`), `uv` with Python `3.12`, and Git LFS (`git lfs pull` if cloning fresh).

```sh
# 0. Populate Git LFS datasets after cloning (if git-lfs hooks are not global)
git lfs install --local
git lfs pull

# 1. Python environment (core specialist + plotting + tests)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
# On HPC GPU nodes, also install: uv pip install --python .venv/bin/python -r requirements-generalist.txt

# 2. Rust workspace tests, release binaries, and formatting/clippy checks
cargo test --workspace -j 2
cargo build --release -p dodge-danger --bin dodge-danger --examples -j 2
cargo fmt -p dodge-core -p dodge-rl-env -p dodge-native-runner -p dodge-viewer -- --check
rustfmt --edition 2024 --check crates/dodge-danger/examples/vlm_dataset.rs crates/dodge-danger/examples/vlm_bridge.rs
cargo clippy -p dodge-rl-env -p dodge-native-runner --no-deps -j 2
.venv/bin/pytest tests/ -v
```

Note: Upstream `dodge-native` (`c3996205`) files inside `crates/dodge-core`, `crates/dodge-danger`, and `crates/dodge-viewer` contain pre-existing `clippy` (`indexing_slicing`, `manual_range_contains`, `collapsible_if`) and `rustfmt` findings. Inside `crates/dodge-danger`, `src/hnnplan.rs`, `src/lib.rs`, and `src/main.rs` received surgical edits to add `PolicyKind::Exact` and remove discarded `--survival` heatmap/rollout work while preserving unmodified upstream code elsewhere. All tests and release builds pass with `-Dwarnings`, and all new Rust examples pass `rustfmt --edition 2024 --check` and `clippy` with zero warnings.

```sh
# 3. Generate pixel shards (200,000 frames, seed 1907)
target/release/examples/pixel_dump models/specialist_hnn_events.json generated/pixels --frames 200000 --seed 1907

# 4. Train specialist HNN, export JSON, build event layer, and evaluate
.venv/bin/python hnn/physics.py --train hnn/data/physics_train.ndjson --val hnn/data/physics_val.ndjson \
  --out generated/specialist_hnn.pt --seed 1907 --epochs 40 --augment d4 --weight-decay 1e-4 \
  --warmup-epochs 3 --patience 10 --threads 2 --history-out generated/hnn_history.json \
  --plot-out generated/hnn_training_curves.png
.venv/bin/python hnn/export_physics.py generated/specialist_hnn.pt generated/specialist_hnn.json
.venv/bin/python hnn/build_full_model.py --physics-pt generated/specialist_hnn.pt --out generated/specialist_hnn_events.json --bounce-frames 25000 --seed 1907 --threads 2

.venv/bin/python hnn/arrival_hnn.py --val hnn/data/physics_val.ndjson --model generated/specialist_hnn.pt --threads 2
target/release/examples/validate_field
for seed in 1907 2909 3911 4913 5917 6919 7927 8929 9931 10937 11939 12941; do
  target/release/examples/fidelity models/specialist_hnn_events.json 1 120 "$seed"
done > generated/fidelity_083.jsonl
.venv/bin/python hnn/fidelity.py generated/fidelity_083.jsonl

# 5. Play headlessly with the specialist world model (v1 or Tier 1)
target/release/dodge-danger --physics-model models/specialist_hnn_events.json --policy hnn --patterns --seed 1907 --frames 600 --out generated/smoke_trace.json

# 6. Collect black-box traces and train Tier 1.1 models (30001..30010 train, 30011..30012 internal val)
target/release/examples/tier1_probe models/specialist_hnn_events.json generated/tier1_build 30001 12 2500 25000
.venv/bin/python hnn/train_tier1.py --base-model models/specialist_hnn_events.json --data-dir generated/tier1_build --out generated/specialist_tier1_events.json --metrics-out generated/tier1_training_summary.json --seed 1907 --threads 6

# 7. Evolve Tier 2 Arm A (21-gene GA utility weights on 30013..30060)
.venv/bin/python hnn/evolve_tier2_utility.py --base-model models/specialist_tier1_events.json --bin target/release/examples/eval_utility_batch --out generated/specialist_tier2_ga_utility.json --summary-out generated/tier2_ga_evolution_summary.json --seed 1907 --threads 12

# 8. Collect Tier 2 probes (30013..30036) and train Tier 2 Arm B v1 (SpawnDensityNet + DeepSetsValueNet)
target/release/examples/tier2_probe models/specialist_tier1_events.json generated/tier2_b_data 30013 24 2500 12
.venv/bin/python hnn/train_tier2_deepsets.py --base-model models/specialist_tier1_events.json --data-dir generated/tier2_b_data --eval-bin target/release/examples/eval_utility_batch --out generated/specialist_tier2_deepsets.json --summary-out generated/tier2_deepsets_training_summary.json --seed 1907 --threads 4 --es-threads 12

# 9. Tier 2 v2: 25-gene CMA-ES Arm A v2 and multi-tap BC/DAgger/RL/ES Arm B v2
.venv/bin/python hnn/evolve_tier2_arm_a_v2.py --base-model models/specialist_tier1_events.json --v1-model models/specialist_tier2_ga_utility.json --bin target/release/examples/eval_utility_batch --out generated/specialist_tier2_ga_v2.json --summary-out generated/tier2_ga_v2_evolution_summary.json --generations 5 --seed 1907 --threads 12
target/release/examples/tier2_b_v2_probe collect-bc generated/specialist_tier2_ga_v2.json generated/tier2_b_v2_spawn_base.json generated/tier2_b_v2_bc.jsonl 30013 24 4000 12
.venv/bin/python hnn/train_tier2_arm_b_v2.py train-bc --arm-a-model generated/specialist_tier2_ga_v2.json --spawn-base generated/tier2_b_v2_spawn_base.json --bc-jsonl generated/tier2_b_v2_bc.jsonl --out generated/arm_b_v2_stage1.json --epochs 60 --lr 3e-3 --seed 1907 --threads 4
.venv/bin/python hnn/train_tier2_arm_b_v2.py calibrate-es --model generated/arm_b_v2_stage1.json --eval-bin target/release/examples/eval_utility_batch --out generated/specialist_tier2_deepsets_v2.json --max-frames 35000 --pop-size 6 --seed 1907 --threads 12
```

## HPC jobs and local generalist reproduction

All `Qwen/Qwen3.5-0.8B` zero-shot and 2-stage LoRA results in `docs/evidence/` were executed locally on an Apple M4 Pro (MPS `bf16` under PyTorch `2.15.0` + `requirements-generalist.txt`). The matching Slurm scripts in `scripts/` reproduce the same pipeline on a CUDA HPC cluster when submitted from the repository root with `-A <account>`:

```sh
sbatch -A <account> scripts/data.sbatch 1907
sbatch -A <account> scripts/train.sbatch 1907
sbatch -A <account> scripts/train_generalist.sbatch 1907
sbatch -A <account> scripts/evaluate.sbatch 1907
sbatch -A <account> scripts/eval_compare.sbatch 1907 generated/qwen35_lora_v2
```

Slurm cluster submission of these `.sbatch` files has not been run directly; every underlying dataset, training, evaluation, and plotting command was verified locally.

## Manuscript

The complete IEEE Transactions on Artificial Intelligence manuscript is in [`paper/main.tex`](paper/main.tex) and [`paper/main.pdf`](paper/main.pdf) (compiled with `tectonic`).

## Attribution and Background

- **Game cartridge:** Artridge's *Dodge* (`assets/dodge.p8`), licensed under **CC BY-NC-SA 4.0** (see [`LICENSE`](LICENSE)).
- **Environment crate conventions:** [`crates/dodge-rl-env`](crates/dodge-rl-env) retains Lucas Starkey's (`LaunchSpark/DodgeAI`) `VelocityFlow` layout and `death_cause` codes with attribution; all LaunchSpark PPO training, policy, and dashboard code was removed from this submission repository.
- **Generalist foundation model:** `Qwen/Qwen3.5-0.8B` by the Qwen Team (Alibaba Cloud), licensed under **Apache 2.0**.
- **Methods:** Greydanus et al. (2019) for Hamiltonian Neural Networks; Hu et al. (2021) for LoRA.
- **External baselines:** Historical PPO checkpoints and the marimo research studio remain outside this repository.
