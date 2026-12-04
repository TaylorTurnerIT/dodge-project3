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
  - **Validation (`shared_val_seeds`):** `31001..31016` (`16` seeds x `3` difficulties = `48` games). Local validation export (`600` frames/game, stride `4`) yields `7,200` 3-frame samples.
  - **Test (`shared_test_seeds`):** `32001..32016` (`16` seeds x `3` difficulties = `48` games), reserved for a single final evaluation. Local test export (`600` frames/game, stride `4`) yields `7,200` 3-frame samples.
  - **Fidelity development cohort (`dodge083_dev_seeds`):** `1907, 2909, 3911, 4913, 5917, 6919, 7927, 8929, 9931, 10937, 11939, 12941`.
- **Visual stacks and raw pixel shards:** Raw `200,000`-frame pixel shards (`pixel_dump`, `~3.3 GB`) and `3`-frame `128x128` uint8 stacks (`[t-4, t-2, t]`, `vlm_dataset`) are excluded from Git and regenerated deterministically using the commands below.
- **Proven specialist weights:** [`models/specialist_hnn.pt`](models/specialist_hnn.pt) (SHA-256 `d0dfb17e8745ea319b3deb9469b2730a30c6d4a01079f3d7b7c038b808c59a40`), [`models/specialist_hnn_events.json`](models/specialist_hnn_events.json) (`v1`, `6,179` neural parameters + empirical event laws, SHA-256 `3fb59350d0a5732b8ea118da568ae8ee827a91695896c9ca28dd549908d51a2c`), and [`models/specialist_tier1_events.json`](models/specialist_tier1_events.json) (`Tier 1`, `11,876` neural parameters across 8 learned modules with legacy physics/event laws removed, SHA-256 `11d5eea6a55740916e7a76c261d13c6d56bb28696eab712f6a8f4771aab93137`).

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

#### Tier 1 learned transition upgrade (`models/specialist_tier1_events.json`)
To eliminate `v1`'s hardcoded physics and event laws (`kamikaze_acceleration`, `kamikaze_rate`, `blast`, `rect`, `bounce_curve`, `crush`), [`hnn/train_tier1.py`](hnn/train_tier1.py) trains five additional tiny MLPs on black-box observations emitted by [`crates/dodge-danger/examples/tier1_probe.rs`](crates/dodge-danger/examples/tier1_probe.rs) (`30001..30010` train, `30011..30012` internal val):

- **`PlayerDynamicsNet` (`3 -> 32 -> 2` ReLU, axis-shared, `194` params):** Learns player position/velocity step and `[2, 125]` wall clamping (`val_rmse = 0.00323`, `36`-step open-loop mean `0.0420 px` / max `0.1405 px`).
- **`KamikazeRateNet` (`5 -> 16 -> 16 -> 1` Tanh, `385` params):** Learns relative kamikaze clock slowdown and recovery (`val_mae = 0.00171`).
- **`ReboundNet` (`18 -> 48 -> 48 -> 2` ReLU, `3,362` params):** Learns arena-wall reflections and pattern-rectangle velocity rebounds (`val_rmse = 0.06542`, clean `wall_nobounce_rmse = 0.01976`).
- **`LifecycleNet` (`8 -> 24 -> 16 -> 6` Tanh, `718` params):** Learns blast size evolution, kamikaze-to-blast spawning, pair-collision delay, and static-rectangle dying transitions (`val_reg_rmse = 0.02015`, `val_cls_acc_min = 0.99969`).
- **`RectDynamicsNet` (`11 -> 24 -> 24 -> 6` Tanh, `1,038` params):** Learns moving and static pattern rectangle motion, warning progress, and lethality (`val_reg_rmse = 0.04247`, `val_cls_acc_min = 0.99892`).

Combined with `PotentialNet` (`4,737`), `gamma` (`1`), and `PairCollisionNet` (`1,441`), **Tier 1** totals **`11,876` neural parameters** across 8 learned modules ([`docs/evidence/tier1_training_summary.json`](docs/evidence/tier1_training_summary.json)). In [`crates/dodge-danger/src/hnnplan.rs`](crates/dodge-danger/src/hnnplan.rs), inference stays bit-identical while avoiding redundant work via flattened weights, a `16`-entry adult-enemy `lifecycle_net` cache, and single-pass `rect_net` preroll across the 9 candidate actions. Remaining non-learned pieces stay explicitly outside Tier 1 scope: **Tier 2** handcrafted rollout cost weights and the empirical `spawn` risk table, plus **Tier 3** exact state inputs (`read_exact_bodies`, `rect_snapshot`, `privileged_view().speed`, and `difficulty`).

#### Torch Canvas architecture diagrams (specialist vs. exact physics)
Generated by [`hnn/render_torch_canvas_arch.py`](hnn/render_torch_canvas_arch.py) in the visual style of Jesse Roberts' [Torch Canvas](https://github.com/JesseTNRoberts/torch-canvas). You can open the standalone `4,738`-parameter PyTorch `Physics` module interactively in Torch Canvas using [this `#zip=` diagram link](https://jessetnroberts.github.io/torch-canvas/#zip=xVPLbtswELzrKxY-UY2s2onzQABdgxzaIEDSUxAQrLWKiUqkTFJOnK_vUtTDcppeeigPhsWdmX3MUla1Ng6cNutNJA8-UqVAWFDq-DYtGrV2UitResBNFEXrUlgL99qhclKUd-gY4b7rvCkxvo6Azmw2uyeV-a2oZOm0kkJB3RPgB9tyVFjtYQ5bXpdijyaBX1Ll8TWsksuzS6iFEZVNSSdqBXMsgHOppOOcWSyLgLfZeQKvMneb7GLV5fbHNjUaFqcDJR5DRE5bLmRBYxpS6ChADT3gtgkFswHhD4W-SYXCsFM4CQpdDXFyDHwUasM-Xnf8lvRv3OUBIB5HVWjzKkzeTertYDIGXWPU0Cp7i1NLfeI7svkyHt3d7K1c2z8Z-1DjmoYirYPbuzsIRtYBD8zbdwXOCKnEzxI7I-P_4eS4cNl0W0O-Q-ey4MGUb8QrfxFVJcI-3PtO0FE14W0UTVkytkziBOZn6SL-dPy6KCy60CbXCjeaPnYJGOHwoNMAo1zhT2po_6RBy1-MyDl7NA2OBRYoyEf0nYdq1sKxp07iK1ys0sUk4XMCuawyb3EvQcaZlz0JTIfFeukRyXwFSTzkEo3T_ir1PyzopLapaFuHZteGZNDXXm-yo9pJBEls7unDbT_pm9TqwtVlY9nUhVFgxxW--Unt6AEGtXnH_wK7AbbtYd1YTtqJe0gbOH4SAZ700SiSflEVec45ZBnMOK9oqzmfBc8qnWO7Wt1TCfUNLoZRGaFyxa4SOA3hA0sGzDsabT3m_APm6TqBxTMhl-mije0-VW5764PEbhU7u6etEaqtnf11MaPf).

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
- **First-hit fidelity (`models/specialist_tier1_events.json` `Tier 1`):**
  - On `dodge083_dev_seeds` (`5,220` cases): horizon 24 precision `0.837` / recall `1.000` / MAE `0.000`; horizon 36 precision `0.973` / recall `0.994` / MAE `0.090` ([`docs/evidence/specialist_tier1_fidelity_dodge083.json`](docs/evidence/specialist_tier1_fidelity_dodge083.json)).
  - On `shared_val_seeds` (`6,960` cases): horizon 24 precision `0.845` / recall `1.000` / MAE `0.009`; horizon 36 precision `0.973` / recall `0.996` / MAE `0.110` ([`docs/evidence/specialist_tier1_fidelity_val.json`](docs/evidence/specialist_tier1_fidelity_val.json)).

## The generalist

- **Foundation model:** `Qwen/Qwen3.5-0.8B` (Apache 2.0), a natively multimodal vision-language transformer suitable for multi-image sequential inputs at low latency.
- **Adaptation ([`generalist/model.py`](generalist/model.py), [`generalist/train_lora.py`](generalist/train_lora.py)):** We freeze all base vision and language weights and attach rank-16 PEFT LoRA adapters (`lora_alpha=32`, `lora_dropout=0.05`) on `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`. Three sequential `128x128` PICO-8 RGB frames (`[t-4, t-2, t]`, upscaled 2x) and an `A..I` action prompt pass through **one forward pass** (`use_cache=False`, no `.generate()`), projecting the final non-padding hidden state onto the 9 vocabulary rows for `A..I`.
- **Training setup:** Exact D4 frame+action equivariant augmentation (`D4_ACTION_MAPS`), `sqrt_inv` class weighting, cosine LR with 5% linear warmup, and validation macro-F1 early stopping (`patience=2`).
- **Status:** Implemented and verified on synthetic weights and live Rust `vlm_bridge` integration tests (`tests/`). Full training and test evaluation on `Qwen/Qwen3.5-0.8B` remain **TBD — pending HPC GPU run** (`scripts/train_generalist.sbatch` and `scripts/eval_compare.sbatch`).

## Results

Held-out test comparison on `shared_test_seeds` (`32001..32016` x difficulties `1, 2, 3` = `48` games, cap `6,000` frames, and `7,200` offline test samples):

| Model | Input | Neural Params | Offline Top-1 Acc | Offline Macro-F1 | Test Mean Frames | Test Q1 | Test Median | Test Min | Capped (`48`) | Decision Latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exact Lookahead (HNN Cost) | Privileged state (real physics) | — | 1.0000 (ref) | 1.0000 (ref) | 6000.0 | 6000 | 6000.0 | 6000 | 48 / 48 | 0.053 ms/f (M-series) |
| **Specialist HNN (`v1`)** | Privileged state (HNN + event rules) | **6,179** (`4,738` + `1,441`) | **0.9704** | **0.8655** | **5964.4** | **6000** | **6000.0** | **4290** | **47 / 48** | **0.065 ms/f** (M-series) / **0.223 ms/f** (Xeon, 4T) |
| **Specialist HNN (`Tier 1`)** | Privileged state (8 learned nets) | **11,876** (`6,179` + `5,697`) | **0.9021** | **0.5698** | **5855.8** | **6000** | **6000.0** | **2750** | **45 / 48** | **0.617 ms/f** (Xeon, 4T) |
| Random Baseline | None | 0 | 0.1111 (exp) | 0.1111 (exp) | 252.8 | 195 | 249.0 | 126 | 0 / 48 | 0.0003 ms/f (M-series) |
| Qwen/Qwen3.5-0.8B (Zero-shot) | 3 RGB frames | 0 | TBD (HPC) | TBD (HPC) | TBD (HPC) | TBD | TBD | TBD | TBD | TBD |
| Qwen/Qwen3.5-0.8B (LoRA) | 3 RGB frames | TBD (HPC) | TBD (HPC) | TBD (HPC) | TBD (HPC) | TBD | TBD | TBD | TBD | TBD |

On `shared_val_seeds`, both `Specialist HNN (v1)` and `Specialist HNN (Tier 1)` cap **`48/48`** games at `6,000` frames (`0.065 ms/frame` on Apple Silicon for `v1`; `0.609 ms/frame` on `homelab` Intel Xeon X5675 at `--threads 4` for `Tier 1`). On `shared_test_seeds`, `v1` caps `47/48` (`seed 32005` D2 died at frame `4,290`), and `Tier 1` caps `45/48` (`5,855.8` mean, `0.617 ms/frame` vs `0.223 ms/frame` for `v1` on the same Xeon host, [`docs/evidence/specialist_tier1_test_gameplay.json`](docs/evidence/specialist_tier1_test_gameplay.json)). Offline test evaluation on `Tier 1` ([`docs/evidence/specialist_tier1_offline_agreement.json`](docs/evidence/specialist_tier1_offline_agreement.json)) gives `0.9021` top-1 accuracy and `0.5698` macro-F1 (note `generalist/eval_offline.py` logs legacy `4738` param metadata for `hnn_recorded`).

![Held-out test survival comparison](docs/figures/comparison_test_survival.png)

### 100,000-Frame Endurance and Max-Speed Comparison (`shared_test_seeds`, `48` games)

Running headless `--survival` out to `100,000` frames with diagnostic path allocations disabled exposes survival and latency differences across all four planners ([`docs/evidence/lookahead_heatgoal_test_100k.json`](docs/evidence/lookahead_heatgoal_test_100k.json), [`docs/evidence/exact_lookahead_test_100k.json`](docs/evidence/exact_lookahead_test_100k.json), [`docs/evidence/specialist_test_100k.json`](docs/evidence/specialist_test_100k.json), [`docs/evidence/specialist_tier1_test_100k.json`](docs/evidence/specialist_tier1_test_100k.json)):

| Planner | Mean Frames | Q1 | Median | Min | Deaths | Capped (`48`) | D1 Mean (`16`) | D2 Mean (`16`) | D3 Mean (`16`) | Latency & Host |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Lookahead (Heat-Goal) | 88009.4 | 100000 | 100000.0 | 6921 | 10 | 38 / 48 | 95572.4 | 89970.0 | 78485.6 | 0.1512 ms/f (`6,613 fps`, M-series 2T) |
| Exact Lookahead (HNN Cost) | 81290.9 | 59687 | 100000.0 | 11638 | 22 | 26 / 48 | 81055.7 | 72766.3 | 90050.6 | 0.0613 ms/f (`16,325 fps`, M-series 2T) |
| **Specialist HNN (`v1`, `25k` probe)** | **65184.0** | **37634** | **72431.0** | **4290** | **35** | **13 / 48** | **78515.6** | **71257.2** | **45779.2** | **0.0953 ms/f** (`10,488 fps`, M-series 2T) |
| **Specialist HNN (`Tier 1`, 8 nets)** | **35601.0** | **15582** | **32489.5** | **2750** | **46** | **2 / 48** | **48446.6** | **27498.2** | **30858.2** | **0.7163 ms/f** (`1,396 fps`, Xeon 10T) |
| Specialist HNN (`v1`, `2.5k` probe) | 55057.5 | 29767 | 49966.0 | 9732 | 41 | 7 / 48 | 72246.2 | 40444.6 | 52481.6 | 0.0918 ms/f (`10,888 fps`, M-series 2T) |

**Controlled `bounce_curve` probe comparison:** Rebuilding `models/specialist_hnn_events.json` with `--bounce-frames 25000` (default) kept all 8 non-`bounce_curve` keys (`blast`, `collision`, `gamma`, `kamikaze_acceleration`, `kamikaze_rate`, `layers`, `rect`, `spawn`) byte-for-byte identical to the preserved `2,500`-frame baseline ([`docs/evidence/specialist_test_100k_probe2500.json`](docs/evidence/specialist_test_100k_probe2500.json)). Extending the high-speed rebound curve from game speed `1.3125` out to `2.9375` raised Difficulty 2 mean survival by `+76.2%` (`40,444.6` to `71,257.2`, capping `6/16` games to tie `Exact Lookahead`) and overall mean survival by `+18.4%` (`55,057.5` to `65,184.0`, `7/48` to `13/48` capped).

![100,000-frame endurance comparison](docs/figures/comparison_test_100k.png)

## Interpretation

**Generalist comparison remains TBD until the HPC `Qwen/Qwen3.5-0.8B` run finishes.** Across the specialist and exact-physics oracles, the `6,000`-frame and `100,000`-frame benchmarks separate two effects cleanly:

- **Cost function and planning heuristic:** `Lookahead (Heat-Goal)` avoids safe-zone center camping via its 40x40 arrival heat field (`GOAL_MIN_DISTANCE` pacing), which increases survival on D1 (`95,572.4` vs. `81,055.7`) and D2 (`89,970.0` vs. `72,766.3`). However, `Exact Lookahead (HNN Cost)` outperforms `Lookahead (Heat-Goal)` on the hardest Difficulty 3 games (`90,050.6` mean and `13/16` capped vs. `78,485.6` and `11/16` capped) while running `2.47x` faster (`0.0613` vs. `0.1512 ms/frame`).
- **Learned physics vs. exact PRNG simulation (`v1` vs. `Tier 1`):** Under the identical HNN cost function, `Specialist HNN (v1)` achieves `97.04%` offline top-1 agreement (`0.8655` macro-F1) across all 9 actions and survives `47/48` test games (`48/48` validation) at `6,000` frames. Over `100,000` dense high-speed frames without access to future `PicoRng` enemy spawns or pattern schedules, `v1` retains `80.2%` of `Exact Lookahead`'s overall mean survival (`65,184.0` vs. `81,290.9`), `96.9%` on D1 (`78,515.6` vs. `81,055.7`), and `97.9%` on D2 (`71,257.2` vs. `72,766.3`) using `6,179` neural weights plus empirical event laws. Replacing every physics and event transition law with neural networks (`Specialist HNN Tier 1`, `11,876` neural params) maintains `48/48` validation and `45/48` held-out test `6,000`-frame survival (`5,855.8` mean), while compounding open-loop errors across rebounds, rectangles, and lifecycle transitions reduce offline agreement (`90.21%` top-1, `0.5698` macro-F1), horizon-24 fidelity precision (`0.837–0.845`), and `100,000`-frame endurance (`35,601.0` mean, `2/48` capped). Same-CPU timing on `homelab` Intel Xeon X5675 (`--threads 4`) puts `Tier 1` at `2.76x` `v1`'s latency (`0.617` vs. `0.223 ms/frame`).
- **Why offline and live metrics both matter:** Because `neutral` dominates safe center-holding frames (`6,242/7,200` test samples), `--class-weight sqrt_inv`, macro-F1, and live gameplay survival remain essential for evaluating `Qwen/Qwen3.5-0.8B` once HPC runs complete.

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

# 6. Collect black-box traces and train Tier 1 models (30001..30010 train, 30011..30012 internal val)
target/release/examples/tier1_probe models/specialist_hnn_events.json generated/tier1_build 30001 12 2500 25000
.venv/bin/python hnn/train_tier1.py --base-model models/specialist_hnn_events.json --data-dir generated/tier1_build --out generated/specialist_tier1_events.json --metrics-out generated/tier1_training_summary.json --seed 1907 --threads 6
```

## HPC jobs

Submit Slurm jobs from the repository root and pass your allocation account with `-A`:

```sh
sbatch -A <account> scripts/data.sbatch 1907
sbatch -A <account> scripts/train.sbatch 1907
sbatch -A <account> scripts/train_generalist.sbatch 1907 1.0
sbatch -A <account> scripts/evaluate.sbatch 1907
sbatch -A <account> scripts/eval_compare.sbatch 1907 generated/qwen35_lora_f1.0
```

Cluster execution of these `.sbatch` scripts has not been run yet (HPC execution and `Qwen/Qwen3.5-0.8B` weights remain pending).

## Attribution and Background

- **Game cartridge:** Artridge's *Dodge* (`assets/dodge.p8`), licensed under **CC BY-NC-SA 4.0** (see [`LICENSE`](LICENSE)).
- **Environment crate conventions:** [`crates/dodge-rl-env`](crates/dodge-rl-env) retains Lucas Starkey's (`LaunchSpark/DodgeAI`) `VelocityFlow` layout and `death_cause` codes with attribution; all LaunchSpark PPO training, policy, and dashboard code was removed from this submission repository.
- **Generalist foundation model:** `Qwen/Qwen3.5-0.8B` by the Qwen Team (Alibaba Cloud), licensed under **Apache 2.0**.
- **Methods:** Greydanus et al. (2019) for Hamiltonian Neural Networks; Hu et al. (2021) for LoRA.
- **External baselines:** Historical PPO checkpoints and the marimo research studio remain outside this repository.
