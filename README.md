<div align="center">

# Privileged World-Model Planning vs. Vision-Language Control

### AI-4200/5200 Project 3: A Specialist vs. a Generalist on *Dodge*

**Taylor Turner** and **Lucas Starkey**

[10-Page Manuscript (PDF)](paper/main.pdf) · [48×36 Research Poster (PDF)](poster/dodge_poster_48x36.pdf) · [Poster Source](poster/README.md) · [Verification Ledger](VERIFICATION.md)

<a href="poster/dodge_poster_48x36.pdf">
  <img src="poster/dodge_poster_preview.png" alt="Tiny World Model vs. Giant Vision-Language Model — Research Poster" width="100%" />
</a>

</div>

## Problem

Dodge is a deterministic `128x128` PICO-8 survival game running at `60` frames per second, where a player selects one of 9 discrete movement actions each frame to evade homing enemies, exploding kamikaze enemies, and timed static or moving pattern rectangles. A single contact ends the episode and game speed rises over time, making real-time control (`16.67 ms` per frame) both latency-critical and sensitive to multi-step physics such as bounces, blasts, and sweeping hazards. We pit a physics-structured modular Hamiltonian Neural Network (HNN) world-model specialist against low-rank adapted `Qwen/Qwen3.5-0.8B` and `Qwen/Qwen3.5-9B` vision-language generalists on identical held-out game seeds.

## Data

All data is generated deterministically by the Rust port of Artridge's *Dodge* ([`assets/dodge.p8`](assets/dodge.p8), licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)); no external dataset is required. Every experiment uses disjoint seed splits defined in [`splits.json`](splits.json) and checked against protected-seed exclusions (`0` matches):

- **HNN trajectory datasets (Git LFS):**
  - [`hnn/data/physics_train.ndjson`](hnn/data/physics_train.ndjson) (`134 MB`, SHA-256 `f03bd41c12b95e4da3f9280d53bb21125e7c4b00b210854e0dccc893914b84a0`): seeds `3000..3009`, `439,575` matched consecutive enemy transitions (`439,573` free-flight after jump filtering).
  - [`hnn/data/physics_val.ndjson`](hnn/data/physics_val.ndjson) (`53 MB`, SHA-256 `cbd40e5e886284e00f529e8b6637003671bc3d4fde8f6cf6e0f88731e52c4880`): seeds `9500..9503`, `171,634` matched transitions.
- **Event-layer and VLM splits ([`splits.json`](splits.json)):**
  - **Train (`shared_train_seeds`):** `30001..30080` (`80` seeds across difficulties `1, 2, 3`). Tier 1.1 event modules train on `30001..30010` and validate on `30011..30012` ([`hnn/train_tier1.py`](hnn/train_tier1.py)); pair-collision training uses `30001..30012` (`88,404` frames, `23,476` close pairs).
  - **Validation (`shared_val_seeds`):** `31001..31016` (`16` seeds x `3` difficulties = `48` games). The `6,000`-frame VLM validation export (`vlm_val_6k`, stride `40`) yields `7,200` 3-frame samples (`79.6%` neutral) across frames `0..5,960`.
  - **Test (`shared_test_seeds`):** `32001..32016` (`16` seeds x `3` difficulties = `48` games). The held-out offline test export (`vlm_test`, `600` frames/game, stride `4`) yields `7,200` 3-frame samples (`86.7%` neutral) shared identically across `Specialist Tier 1.1`, `Qwen/Qwen3.5-0.8B`, and `Qwen/Qwen3.5-9B`.
  - **Training VLM export (`vlm_train_6k`):** `shared_train_seeds` (`30001..30080` x `3` difficulties = `240` games, `6,000` frames/game, stride `24`) yields `59,524` 3-frame samples (`79.3%` neutral) covering the full evaluation speed envelope (`0..5,976` frames).
  - **Fidelity development cohort (`dodge083_dev_seeds`):** `1907, 2909, 3911, 4913, 5917, 6919, 7927, 8929, 9931, 10937, 11939, 12941`.
- **Visual stacks and raw pixel shards:** Raw `200,000`-frame pixel shards (`pixel_dump`, `~3.3 GB`) and `3`-frame `128x128` uint8 stacks (`[t-4, t-2, t]`, `vlm_dataset`) are excluded from Git and regenerated deterministically using the commands below.
- **Committed specialist weights ([`models/README.md`](models/README.md)):**
  - [`models/specialist_hnn.pt`](models/specialist_hnn.pt) (`4,738` params, SHA-256 `d0dfb17e8745ea319b3deb9469b2730a30c6d4a01079f3d7b7c038b808c59a40`)
  - [`models/specialist_hnn_events.json`](models/specialist_hnn_events.json) (`v1`, `6,179` neural params + empirical event laws, SHA-256 `3fb59350d0a5732b8ea118da568ae8ee827a91695896c9ca28dd549908d51a2c`)
  - [`models/specialist_tier1_events.json`](models/specialist_tier1_events.json) (**Primary specialist `Tier 1.1`**, `12,498` neural params across 7 networks + learned friction scalar, SHA-256 `36d41fd64bd92a1dfb2d32da0a0aebe2ba5c961832d35a93e7c83343fdd7f12b`)
  - [`models/specialist_tier2_ga_utility.json`](models/specialist_tier2_ga_utility.json) (`Tier 2 Arm A v1`, `12,498` neural params + `21` evolved utility genes, SHA-256 `f2cadf4b3e8ac59899c04a14016531e6c06319e988221acd04fa72e8923e6716`)
  - [`models/specialist_tier2_deepsets.json`](models/specialist_tier2_deepsets.json) (`Tier 2 Arm B v1`, `17,196` neural params + `8` scalars with `SpawnDensityNet`, SHA-256 `df3d86fcd386de15ebab0dc837fa293a222f48aae280d9532e495c8e73473dd7`)
  - [`models/specialist_tier2_ga_v2.json`](models/specialist_tier2_ga_v2.json) (`Tier 2 Arm A v2`, `12,498` neural params + `25` CMA-ES utility genes, SHA-256 `7fb5e15d859d97e5c9b620d55dc63a069b789d850d6b6292db34ce16fd1417b1`)
  - [`models/specialist_tier2_deepsets_v2.json`](models/specialist_tier2_deepsets_v2.json) (`Tier 2 Arm B v2`, `14,352` neural params + `8` scalars + `3` tap weights, SHA-256 `2607e7e91fa747f8b51274ad0596429e7bfeb80748d2579a3d9f391f6a627a9c`)
- **Committed PEFT LoRA adapter weights (Git LFS under [`models/adapters/`](models/README.md)):**
  - [`models/adapters/qwen35_0.8b_lora_pixels/`](models/adapters/qwen35_0.8b_lora_pixels/README.md) (`24.4 MiB`, SHA-256 `f4addae9b53e10e0a26602912090f9d83114353b8958257d73d94ea3683444da`)
  - [`models/adapters/qwen35_0.8b_lora_state/`](models/adapters/qwen35_0.8b_lora_state/README.md) (`24.4 MiB`, SHA-256 `c87c95c21c98d9bf60ca6ea11889f8b4b6da533bc43e2e8c03a068fa77da121f`)
  - [`models/adapters/qwen35_0.8b_lora_pixels_state/`](models/adapters/qwen35_0.8b_lora_pixels_state/README.md) (`24.4 MiB`, SHA-256 `e01c1cdad6b6a8c4071b59a96453ad126318b3b33da263d85a16a78ec6e0b926`)
  - [`models/adapters/qwen35_9b_lora_pixels/`](models/adapters/qwen35_9b_lora_pixels/README.md) (`111 MiB`, SHA-256 `7ab8087e693dd92bfc8e1a580bc2426747373f6b795e93737cdb7b9720221967`)
  - [`models/adapters/qwen35_9b_lora_state_no_vel/`](models/adapters/qwen35_9b_lora_state_no_vel/README.md) (`111 MiB`, SHA-256 `ac211514e94d7cc99eb36afc43f4da14dd042a95d9bc029b3314725a106237e7`)

## Metric

- **Primary comparison metric (uncapped live gameplay survival):** Uncapped survival frames (`alive_frames`, play until death, `0/48` capped) on the `48` held-out games in `shared_test_seeds` (`16` seeds x difficulties `1, 2, 3`, `patterns=true`, `powerups=false`, decision every frame). Under `powerups=false`, the engine's fixed-point difficulty scaling saturates around `~12.2k` frames on D3, `~35.3k` on D2, and `~155k` on D1, so uncapped runs traverse full difficulty scaling without artificial ceiling ties. We report mean, Q1, median, minimum, maximum, games reaching full fixed-point difficulty saturation, death causes, and single-stream latency. Survival directly measures closed-loop control competence regardless of input modality.
- **Offline action metric:** Top-1 accuracy and unweighted 9-class macro-F1 against the matched `Exact Lookahead` teacher (`PolicyKind::Exact` in [`crates/dodge-danger/src/lib.rs`](crates/dodge-danger/src/lib.rs)) on identical `shared_test_seeds` 3-frame stacks. Because `86.7%` of test frames are `neutral`, macro-F1 is far more informative than top-1 accuracy.
- **Specialist physics and rollout-fidelity metrics:** Validation velocity RMSE (`p_rmse`), 30-frame open-loop trajectory error (`px`), arrival-field correlation and MAE (`hnn/arrival_hnn.py`), full-game multi-horizon first-hit precision/recall/MAE (`10.5M` rollouts), and exact 10-factor Shapley 36-frame error attribution (`error_attribution`).

## Work that influenced your approach

- **World Models (Ha and Schmidhuber, 2018, [arXiv:1803.10122](https://arxiv.org/abs/1803.10122)):** Learning a compact internal environment simulator that a controller queries across imagined futures instead of relying on reactive state-to-action mapping alone.
- **Hamiltonian Neural Networks (Greydanus, Dzamba, and Yosinski, NeurIPS 2019, [arXiv:1906.01563](https://arxiv.org/abs/1906.01563)):** Parameterizing a scalar potential $U(q_{\text{enemy}} - q_{\text{player}}, \kappa)$ whose negative gradient yields conservative enemy acceleration $-\nabla_q U$, guaranteeing translation invariance and a conservative force field.
- **Port-Hamiltonian Neural Networks (Desai et al., Phys. Rev. E 2021):** Extending Hamiltonian dynamics with an explicit nonnegative dissipation rate $\Gamma = \mathrm{softplus}(\gamma)$ and semi-implicit updates to capture Dodge's momentum damping.
- **Deep Sets (Zaheer et al., NeurIPS 2017):** Using permutation-invariant max and scaled-sum pooling over variable numbers of nearby enemies and hazard rectangles in Tier 2 Arm B (`DeepSetsValueNet`).
- **CMA-ES (Hansen, 2016, [arXiv:1604.00772](https://arxiv.org/abs/1604.00772)):** Gradient-free trust-region evolutionary optimization for tuning continuous rollout utility weights in Tier 2 Arm A.
- **DAgger (Ross, Gordon, and Bagnell, AISTATS 2011) and Causal Confusion in Imitation Learning (de Haan, Jayaraman, and Levine, NeurIPS 2019, [arXiv:1905.11979](https://arxiv.org/abs/1905.11979)):** DAgger guided Arm B's closed-loop imitation stage, while de Haan et al. directly motivated our equal-information Tier 3 ablation, counterfactual player-velocity probe, and 9B velocity-masking intervention showing why extra state features can raise offline agreement while lowering live survival.
- **RT-2 (Brohan et al., 2023, [arXiv:2307.15818](https://arxiv.org/abs/2307.15818)) and LoRA (Hu et al., ICLR 2022, [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)):** Adapting a frozen web-scale vision-language backbone to emit discrete control actions via low-rank updates (`<1%` trainable parameters).
- **Decoupled Weight Decay / AdamW (Loshchilov and Hutter, ICLR 2019):** Applied to network weights while explicitly excluding the scalar dissipation parameter $\gamma$ so regularization cannot bias physical friction toward zero.
- **Lucas Starkey's *Dodge* work (`LaunchSpark/DodgeAI`) and collaboration:** Lucas Starkey originally introduced Taylor Turner to *Dodge* and inspired this project. Lucas developed his own separate models for *Dodge* (including `LaunchSpark/DodgeAI` PPO baselines, not present in this repository) and provided ongoing feedback and ideas for Taylor's focus on the Hamiltonian Neural Network (HNN) and hyper-specialist planner. Observing that model-free RL baselines on *Dodge* require millions of frames and still struggle with rare long-horizon pattern traps motivated building a compact physics-structured world model with explicit 36-frame lookahead.
- **Single-pass action logit scoring (original implementation choice):** Bypassing autoregressive `.generate()` and the full 248,320-token vocabulary projection in [`generalist/model.py`](generalist/model.py) so one forward pass yields exact 9-action probabilities with constant latency per frame.

## The model you built

**Primary specialist:** `Tier 1.1` ([`models/specialist_tier1_events.json`](models/specialist_tier1_events.json), **`12,498` neural parameters** across **7 neural networks + 1 learned friction scalar** $\Gamma$) coupled to a 36-frame receding-horizon planner (`9` candidate actions). `v1` (`6,179` neural params + empirical laws) and `Tier 2` (`Arm A` evolved utility and `Arm B` neural spawn/set-value) are controlled ablations on the same Tier 1.1 dynamics.

### Architecture and invariances
Smooth attraction/damping and discontinuous contact events have distinct mathematical character, so we factor the world model by physical process rather than forcing one generic MLP to fit everything:

- **Port-Hamiltonian enemy motion ([`hnn/physics.py`](hnn/physics.py), `4,738` params):** Potential $U_\theta$ (`7 -> 64 -> 64 -> 1` Tanh, `4,737` params) takes normalized relative offset $(q_{\text{enemy}} - q_{\text{player}}) / 64$ and 5-class one-hot kind so forces are translation invariant and derive from a scalar gradient field. Smooth `Tanh` activations yield continuously differentiable forces $-\nabla_q U_\theta$ (tabulated at `0.5 px` bilinear spacing at inference). A single learned scalar `raw_gamma` mapped via `softplus` learns nonnegative friction $\Gamma = 0.010173$ ($1 - \Gamma = 0.98983$ vs. engine `64880/65536 = 0.98999`).
- **Pair collision ([`hnn/events.py`](hnn/events.py), `1,441` params):** Candidate pairs within `14.0 px` pass 10 translation-invariant overlap, size, and kind features (now and 1 frame ahead) to a `10 -> 32 -> 32 -> 1` Tanh classifier (`0.980` held-out accuracy; collision when $\sigma(z) > 0.3$).

#### Tier 1.1 learned transition upgrade (`models/specialist_tier1_events.json`)
To eliminate `v1`'s empirical event formulas (`kamikaze_acceleration`, `kamikaze_rate`, `blast`, `rect`, `bounce_curve`, `crush`), [`hnn/train_tier1.py`](hnn/train_tier1.py) trains five compact specialized networks on black-box observations from [`crates/dodge-danger/examples/tier1_probe.rs`](crates/dodge-danger/examples/tier1_probe.rs) (`30001..30010` train, `30011..30012` internal val):

- **`PlayerDynamicsNet` (`3 -> 6 -> 2` ReLU, axis-shared, `38` params):** Weight sharing enforces exact $x$--$y$ axis-exchange symmetry, and piecewise-linear ReLU naturally represents affine drag plus two `[2, 125]` wall hinges. Fit by IRLS + two wall hinges + 100 double-precision Adam steps (`val_rmse = 4.83e-6`, `36`-step mean `0.000660 px` / max `0.00584 px`).
- **`KamikazeRateNet` (`5 -> 16 -> 16 -> 1` Tanh, `385` params):** Uses absolute offsets $|d_x|, |d_y|, \|d\|$ for reflection invariance and divides by global rate $\rho_g$ to make targets invariant to game speed (`val_mae = 0.00152`, `val_rmse = 0.00257`).
- **`ReboundNet` (`18 -> 48 -> 48 -> 3` ReLU, `3,411` params):** Explicit gate $\mathbb{1}[g>0]$ separates discrete bounce detection from impulse magnitude, with $x$--$y$ transpose augmentation (`val_rmse = 0.05208`, bounce classification accuracy `0.99399`, near-wall non-bounce RMSE `0.01416`).
- **`LifecycleNet` (`8 -> 24 -> 16 -> 6` Tanh, `718` params):** Uses only position-free state and contact flags so blast growth/decay cannot overfit arena coordinates (`val_reg_rmse = 0.01796`, `val_cls_acc_min = 0.99973`).
- **`RectDynamicsNet` (`14 -> 32 -> 32 -> 7` ReLU, `1,767` params):** Gated-residual structure makes zero-acceleration coasting the default (`val_rmse = 0.00585`, `val_cls_acc_min = 0.99934`, `36`-frame coasting drift `9.95e-14 px`).

**Tier 1.1 intentional training ([`hnn/train_tier1.py`](hnn/train_tier1.py)):** Rare switching events (bounces, collisions, pattern transitions) vanish under uniform sampling, so all discrete modules train with **stratified bucket sampling** (`8`–`11` strata), **gated multitask losses** (upweighting active bounce/acceleration transitions), **AdamW** (`weight_decay=1e-5`), **CosineAnnealingLR**, and **best-validation checkpoint selection** on disjoint validation seeds `30011..30012` (`ReboundNet` adds exact $x$--$y$ transpose augmentation). Total Tier 1.1 count is **`12,498` neural parameters** ([`docs/evidence/tier1_training_summary.json`](docs/evidence/tier1_training_summary.json)). In [`crates/dodge-danger/src/hnnplan.rs`](crates/dodge-danger/src/hnnplan.rs), flattened weights, a `16`-entry adult-enemy lifecycle cache, and single-pass rectangle pre-rollout across all 9 actions keep decisions at `0.379 ms` on one CPU thread. Non-transition boundaries stay explicit: Tier 2 rollout scoring (`spawn` table + clearance weights) and **Tier 3** exact state perception (`read_exact_bodies`, `rect_snapshot`, speed, and difficulty).

#### Tier 2 learned cost and spawn ablations (`shared_train_seeds` `30013..30072`)
Built on top of frozen `Tier 1.1`, two Tier 2 arms compare evolutionary cost tuning against neural set-value + spawn-density learning:

- **Arm A v2 — Trust-Region CMA-ES 25-Gene Utility ([`models/specialist_tier2_ga_v2.json`](models/specialist_tier2_ga_v2.json), `12,498` neural params + `25` evolved genes):** [`hnn/evolve_tier2_arm_a_v2.py`](hnn/evolve_tier2_arm_a_v2.py) optimizes 25 `UtilityCost` weights via trust-region CMA-ES (`sigma=0.07`, balanced D1/D2/D3 `30k -> 40k` on `30013..30064`), winning the disjoint 24-game `40k` train holdout (`30065..30072`: `34,056.8` mean, `min 9,479` vs. `32,707.1` default; [`docs/evidence/tier2_ga_v2_evolution_summary.json`](docs/evidence/tier2_ga_v2_evolution_summary.json)).
- **Arm B v2 — Multi-Tap Lean DeepSets + SpawnDensityNet ([`models/specialist_tier2_deepsets_v2.json`](models/specialist_tier2_deepsets_v2.json), `14,352` neural params + `8` scalars + `3` tap weights):** Eliminates the empirical spawn table using `SpawnDensityNet` (`4 -> 16 -> 1` ReLU, `97` params, Bayes density-ratio distillation on `860,682` samples, `val_auroc = 0.9933`, `0.0000` interior rate) and `DeepSetsValueNet` (`1,757` params at taps `[12, 24, 36]`, `entity_radius = 64.0`). Stage-1 BC from frozen Arm A v2 reaches `val_top1 = 0.8438`, `val_top2 = 0.9578`, `rank_corr = 0.9730`; Stage-2 DAgger (`33,215` train / `6,684` val) and self-play TD/counterfactual RL trailed `stage1` on the disjoint `30037..30042` holdout gate, so Stage-4 ES calibrated the 11 scalars on `stage1` ([`docs/evidence/tier2_deepsets_v2_training_summary.json`](docs/evidence/tier2_deepsets_v2_training_summary.json)). Earlier v1 checkpoints (`Arm A v1`, `Arm B v1`) are also preserved in `models/` and `VERIFICATION.md`.

#### Architecture diagrams
- **High-level paper overview:** [`hnn/render_torch_canvas_arch_overview.py`](hnn/render_torch_canvas_arch_overview.py) renders the Tier 3 / Tier 1 / Tier 2 overview (`docs/figures/arch_specialist_hnn_overview.{svg,png}`, `paper/figures/arch_specialist_hnn_overview.pdf`).
- **Full Tier 1.1 + Tier 2 v2 schematic:** [`hnn/render_torch_canvas_arch_v2.py`](hnn/render_torch_canvas_arch_v2.py) renders every module, width, and parameter count (`docs/figures/arch_specialist_hnn_v2.{svg,png}`).
- **Original v1 Torch Canvas diagrams:** [`hnn/render_torch_canvas_arch.py`](hnn/render_torch_canvas_arch.py) renders `arch_specialist_hnn.{svg,png}` and `arch_exact_lookahead.{svg,png}` in the visual style of Jesse Roberts' [Torch Canvas](https://github.com/JesseTNRoberts/torch-canvas) (interactive `4,738`-param `Physics` link: [open in Torch Canvas](https://jessetnroberts.github.io/torch-canvas/#zip=xVPLbtswELzrKxY-UY2s2onzQABdgxzaIEDSUxAQrLWKiUqkTFJOnK_vUtTDcppeeigPhsWdmX3MUla1Ng6cNutNJA8-UqVAWFDq-DYtGrV2UitResBNFEXrUlgL99qhclKUd-gY4b7rvCkxvo6Azmw2uyeV-a2oZOm0kkJB3RPgB9tyVFjtYQ5bXpdijyaBX1Ll8TWsksuzS6iFEZVNSSdqBXMsgHOppOOcWSyLgLfZeQKvMneb7GLV5fbHNjUaFqcDJR5DRE5bLmRBYxpS6ChADT3gtgkFswHhD4W-SYXCsFM4CQpdDXFyDHwUasM-Xnf8lvRv3OUBIB5HVWjzKkzeTertYDIGXWPU0Cp7i1NLfeI7svkyHt3d7K1c2z8Z-1DjmoYirYPbuzsIRtYBD8zbdwXOCKnEzxI7I-P_4eS4cNl0W0O-Q-ey4MGUb8QrfxFVJcI-3PtO0FE14W0UTVkytkziBOZn6SL-dPy6KCy60CbXCjeaPnYJGOHwoNMAo1zhT2po_6RBy1-MyDl7NA2OBRYoyEf0nYdq1sKxp07iK1ys0sUk4XMCuawyb3EvQcaZlz0JTIfFeukRyXwFSTzkEo3T_ir1PyzopLapaFuHZteGZNDXXm-yo9pJBEls7unDbT_pm9TqwtVlY9nUhVFgxxW--Unt6AEGtXnH_wK7AbbtYd1YTtqJe0gbOH4SAZ700SiSflEVec45ZBnMOK9oqzmfBc8qnWO7Wt1TCfUNLoZRGaFyxa4SOA3hA0sGzDsabT3m_APm6TqBxTMhl-mije0-VW5764PEbhU7u6etEaqtnf11MaPf)).

![High-level Specialist Architecture Overview](docs/figures/arch_specialist_hnn_overview.png)

### Intentional training
Each training decision in [`hnn/physics.py`](hnn/physics.py) and [`generalist/train_lora.py`](generalist/train_lora.py) was selected for the task's symmetries and inspected directly on the training and validation curves:

- **Exact symmetry augmentation (`--augment d4`):** Random 2D Dihedral Group $D_4$ orthogonal signed-permutation transforms (`D4_MATRICES`) apply jointly to relative positions, velocities, images, and discrete actions without ever altering label validity, matching Dodge's isotropic square geometry.
- **Curve-driven regularization (`--weight-decay 1e-4` on HNN, `0.01` on LoRA):** The HNN training and validation curves below track together with zero overfitting gap because `4,738` parameters on `439,573` transitions is heavily under-parameterized (`~93` samples/param). Weight decay therefore stays mild (`1e-4`) and is applied **only to `model.potential`**, excluding `raw_gamma` so regularization cannot bias the physical damping estimate toward zero.
- **Learning-rate schedule (`--warmup-epochs 3` + cosine decay):** Linear warmup stabilizes early gradient steps before smooth cosine annealing; the curves drop below the coasting baseline by epoch 2 and flatten after ~epoch 15.
- **Early stopping & best-validation checkpointing (`--patience 10` on HNN; `(val_macro_f1, -val_loss)` on LoRA):** On the under-parameterized HNN, validation error improves monotonically through epoch `38–40` (no overfitting, so patience does not trigger early). By contrast, on the over-parameterized generalist LoRA runs, validation loss bottoms out before the final epoch (`1.037` at epoch 5 -> `1.057` at epoch 6 on 0.8B Stage 2; `0.9587` at epoch 2 -> `0.9905` at epoch 3 on 9B Pixels), making validation checkpoint selection essential.

![Specialist training and validation curves](docs/figures/hnn_training_curves.png)

![Specialist ablation and data-scaling curves](docs/figures/hnn_ablation.png)

#### Specialist ablation, 3-seed low-data check, and data scaling (`40` epochs, `physics_val.ndjson`)

| Variant / Data Fraction | Seeds | Clean Train Samples | Best Epoch | Val `p_rmse` | Coast `p_rmse` | 30-Frame Rollout Error |
|---|---|---:|---|---:|---:|---:|
| Baseline (`none`, no WD, no warmup) — 100% | `1907` | 439,573 | 35 | 0.00151 | 0.00999 | 0.340 px (coast 5.667 px) |
| + D4 Symmetry Augmentation — 100% | `1907` | 439,573 | 38 | 0.00151 | 0.00999 | 0.325 px (coast 5.667 px) |
| **Full Upgraded** (`d4` + WD `1e-4` + warmup + ES) — **100%** | `1907` | **439,573** | **40** | **0.00151** | **0.00999** | **0.326 px (coast 5.667 px)** |
| Full Upgraded — 50% data | `1907` | 219,786 | 40 | 0.00154 | 0.00999 | 0.374 px |
| Full Upgraded — 25% data | `1907` | 109,893 | 40 | 0.00211 | 0.00999 | 0.694 px |
| Full Upgraded — 10% data | `1907` | 43,957 | 39 | 0.00456 | 0.00999 | 1.485 px |
| 3-seed check @ 10% data: Baseline (`none`) | `1907..1909` | 43,957 | 40, 40, 40 | `0.00407 ± 0.00001` | 0.00999 | `1.334 ± 0.008 px` |
| 3-seed check @ 10% data: `+ D4` only | `1907..1909` | 43,957 | 39, 40, 40 | `0.00406 ± 0.00002` | 0.00999 | `1.334 ± 0.009 px` |
| 3-seed check @ 10% data: Full Upgraded (`d4`+WD+warmup) | `1907..1909` | 43,957 | 39, 40, 40 | `0.00456 ± 0.00002` | 0.00999 | `1.493 ± 0.007 px` |

**Honest reading of the ablation:** On `PotentialNet`, `10%–100%` of Dodge's isotropic trajectories already cover all eight octants densely, so exact $D_4$ augmentation gives a modest `0.340 -> 0.325 px` gain at `100%` data and matches baseline at `10%` data ([`docs/evidence/hnn_low_data_d4_ablation.json`](docs/evidence/hnn_low_data_d4_ablation.json)). At `10%` data with fixed batch `2048` (`22` steps/epoch), 3-epoch warmup spends `7.5%` of the step budget (`1.493` vs. `1.334 px`, leaving $\Gamma$ less converged at `0.0229` vs. `0.0213`), whereas at `100%` data (`215` steps/epoch) full recipe reaches `0.326 px` and $\Gamma = 0.01017$. Scaling training data `10% -> 100%` cuts 30-frame drift by `4.5×` (`1.485 -> 0.326 px`). We keep exact $D_4$ and mild potential-only weight decay because they encode exact task symmetry with zero degradation at full scale.

#### Arrival-field, field-validator, full-game fidelity, and 36-frame error attribution
- **Arrival field ([`hnn/arrival_hnn.py`](hnn/arrival_hnn.py)):** Correlation `0.954` (coasting `0.930`), MAE all cells `0.34` frames (coasting `0.48`), MAE on hit cells `3.33` frames (coasting `4.74`), `hit<=12` precision `0.79` / recall `0.99`, `hit<=24` precision `0.93` / recall `0.93`.
- **Exact neutral field (`validate_field`):** `840/840` exact across D1–D3 (`0.00` MAE, `0` worst error).
- **Full-game uncapped first-hit fidelity (`models/specialist_tier1_events.json`, `10.5M` total cases, every `25` frames $\times$ `29` action sequences):**
  - Early-game `0..100` frames (`5,220–6,960` cases, zero near-wall/rectangle/kamikaze cases) overstated fidelity (`H24 P=0.991..1.000`, `H36 R=0.992..0.997`).
  - `shared_val_seeds` (`48` games, `3,117,326` cases): H24 P `0.976` / R `0.984` / MAE `0.093`; H36 P `0.971` / R `0.954` / MAE `0.239` (`4.64%` error rate; [`docs/evidence/specialist_tier1_fidelity_full_val.json`](docs/evidence/specialist_tier1_fidelity_full_val.json)).
  - `dodge083_dev_seeds` (`36` games, `3,360,259` cases): H24 P `0.974` / R `0.984` / MAE `0.100`; H36 P `0.970` / R `0.950` / MAE `0.254` (`5.04%` error rate; [`docs/evidence/specialist_tier1_fidelity_full_dodge083.json`](docs/evidence/specialist_tier1_fidelity_full_dodge083.json)).
  - `shared_test_seeds` (`48` games, `4,037,293` cases): H24 P `0.975` / R `0.984` / MAE `0.097`; H36 P `0.971` / R `0.951` / MAE `0.250` (`4.93%` error rate; [`docs/evidence/specialist_tier1_fidelity_full_test.json`](docs/evidence/specialist_tier1_fidelity_full_test.json)).
- **Exact 10-factor Shapley 36-frame error attribution & $2\times2$ uncapped survival ablation ([`hnn/render_error_attribution.py`](hnn/render_error_attribution.py)):**
  - Across `101,500` held-out test rollouts (`23.93M` coalition evaluations, efficiency diff `3.64e-12`; [`docs/evidence/specialist_tier1_error_attribution_test.json`](docs/evidence/specialist_tier1_error_attribution_test.json)), only **`46.2%`** of 36-frame first-hit errors arise from the 7 neural modules (free flight `14.3%`, pair collision `10.4%`, rebound `9.6%`, kamikaze clock `7.0%`, rectangles `4.4%`, lifecycle `0.6%`, player `0.0%`), while **`28.0%`** come from unsimulated processes (new enemy spawns `27.5%`, speed escalation `0.3%`, new patterns `0.2%`) and **`25.8%`** come from fixed geometry and bookkeeping (dying-enemy 1-frame lag, synchronous vs. sequential pair order, omitted moving-rect wall crush, and Q16.16 rounding). Validation replicates closely (`48.2%` / `24.7%` / `27.1%`; [`docs/evidence/specialist_tier1_error_attribution_val.json`](docs/evidence/specialist_tier1_error_attribution_val.json)).
  - Crossing exact vs. `Tier 1.1` dynamics with 36-frame spawn and pattern foresight under one identical clearance cost and no spawn table (`48` uncapped held-out test games, `0/48` capped; [`docs/evidence/survival_2x2_spawn_ablation_test.json`](docs/evidence/survival_2x2_spawn_ablation_test.json)) yields `157,468.1` (`exact + foresight`), `106,897.5` (`exact, no foresight`), `70,395.8` (`Tier 1.1 + foresight`), and `61,329.1` (`Tier 1.1, no foresight`), splitting the `96.1k`-frame gap into **`69.0%` dynamics and bookkeeping** vs. **`31.0%` spawn and pattern foresight** (`74.6% / 25.4%` validation; [`docs/evidence/survival_2x2_spawn_ablation_val.json`](docs/evidence/survival_2x2_spawn_ablation_val.json)).

![36-frame rollout error attribution and 2x2 uncapped survival ablation](docs/figures/specialist_36f_error_attribution.png)

## The generalist

- **Why `Qwen/Qwen3.5-0.8B` (and `Qwen/Qwen3.5-9B`) with rank-16 LoRA:** Dodging requires inferring enemy velocities and closing directions, which a single-image classifier (such as ViT, CLIP, or DINOv2) cannot observe from one static frame without custom temporal heads. Video-only encoders lack a unified text interface for our equal-information Tier 3 state ablation, whereas `Qwen3.5` is natively multimodal with multi-image support (`[t-4, t-2, t]`), open Apache 2.0 weights, and matched model scales (`0.8B` for fast local Apple Silicon iteration and `9B` for an `11x` A100 scaling test). Adapting with rank-16 PEFT LoRA (`0.74%` trainable at `0.8B`, `0.31%` at `9B`) prevents catastrophic forgetting, fits single-GPU `40–48 GiB` memory, and yields portable committed adapters (`models/adapters/`), whereas full fine-tuning of a `9.4B` VLM requires multi-GPU sharding and multi-gigabyte checkpoints.
- **Adaptation and single-pass scoring ([`generalist/model.py`](generalist/model.py), [`generalist/train_lora.py`](generalist/train_lora.py)):** All base vision and language weights stay frozen while rank-16 PEFT LoRA adapters (`lora_alpha=32`, `lora_dropout=0.05`, **`6,389,760` trainable = `0.74%`** of `859.38M` at `0.8B`; **`29,097,984` trainable = `0.31%`** of `9.44B` at `9B`) attach to `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` across the language layers. Three sequential `128x128` RGB frames (`[t-4, t-2, t]`, upscaled `2x`) and an `A..I` prompt run in one forward pass, bypassing the full 248,320-token `lm_head` GEMM (`0.00` logit diff) and caching frozen ViT frame embeddings in a 5-frame ring buffer during live play (`0.00` logit diff). All LoRA runs select checkpoints by `(val_macro_f1, -val_loss)`.
- **Two-stage `0.8B` pixels LoRA ([`docs/evidence/generalist_lora_training_history.json`](docs/evidence/generalist_lora_training_history.json)):** Trained on Apple M4 Pro (MPS `bf16`, effective batch `32 = 8 x 4`, AdamW `wd=0.01`, `5%` linear warmup + cosine decay, exact $D_4$ augmentation, `sqrt_inv` class weights) against `Exact Lookahead` labels from `vlm_train_6k`:
  - **Stage 1 (`3` epochs, `seed 1907`, `lr=2e-4`, `25%` subset with `30%` neutral retention -> `6,592` samples, `2,400` val samples):** `train_loss` `1.874 -> 1.585`, `val_loss` `1.499 -> 1.165`, `val_macro_f1` `0.1007 -> 0.2103`.
  - **Stage 2 (`3` resumed epochs, `seed 1908`, `lr=1.5e-4`, `35%` subset with `15%` neutral retention -> `6,666` samples, `1,200` val samples):** `train_loss` `1.671 -> 1.464`, `val_loss` `1.067 -> 1.037 (ep 5) -> 1.057 (ep 6)`, `val_macro_f1` `0.2007 -> 0.2470` (epoch 6 selected by highest `val_macro_f1`).
- **Equal-information `0.8B` Tier 3 ablation (`state` and `pixels_state`):** Serializes exact Tier 3 engine state (`vlm_dataset --include-state`, verified bit-identical to `vlm_bridge` across `550` frames) with matching rank-16 LoRA (`B=4 x GA=8`, `lr=2e-4`, `neutral_keep_ratio=0.18`, exact joint $D_4$ augmentation, `1,200` val samples):
  - **State Only ([`docs/evidence/generalist_state_lora_training_history.json`](docs/evidence/generalist_state_lora_training_history.json)):** `7,242` balanced samples, `4` epochs, best epoch `3` (`val_loss = 0.8151`, `val_macro_f1 = 0.3373`).
  - **Pixels + State ([`docs/evidence/generalist_pixels_state_lora_training_history.json`](docs/evidence/generalist_pixels_state_lora_training_history.json)):** `6,207` balanced samples, interrupted early in epoch `4` by a host restart; evaluated best epoch `3` (`val_loss = 0.8390`, `val_macro_f1 = 0.3870`), matching `State Only`'s epoch.
- **`11x` scaling and velocity-masked Tier 3 intervention (`Qwen/Qwen3.5-9B` on NVIDIA A100-PCIE-40GB):** Trained `3` epochs on `100%` of `vlm_train_6k` (`20,829` balanced samples/epoch at `neutral_keep_ratio=0.18`, `lr=1.5e-4`, `D4`, `sqrt_inv`, `bf16`, `flash-linear-attention`, validated on all `7,200` validation samples):
  - **`9B` Pixels LoRA ([`docs/evidence/generalist_qwen9b_pixels_lora_training_history.json`](docs/evidence/generalist_qwen9b_pixels_lora_training_history.json)):** Best epoch `2` (`val_loss = 0.9587 -> 0.9905` at ep 3, `val_macro_f1 = 0.3083`).
  - **`9B` State No-Vel LoRA ([`docs/evidence/generalist_qwen9b_state_no_vel_lora_training_history.json`](docs/evidence/generalist_qwen9b_state_no_vel_lora_training_history.json)):** Removes `v=(pvx,pvy)`; best epoch `3` (`val_loss = 1.3959`, still declining, `val_macro_f1 = 0.1506`).

![Qwen3.5-0.8B Rank-16 LoRA training curves](docs/figures/qwen_lora_training_curves.png)

## Results

**Test-set discipline:** Every model architecture, training recipe, and checkpoint was selected strictly on `shared_val_seeds` (`31001..31016`) or disjoint training holdouts (`30011..30072`). After finalizing each frozen model, we evaluated `shared_test_seeds` (`48` games); later test runs re-evaluated the same frozen weights when removing early `6,000`-frame and `100,000`-frame caps (uncapped play) or running diagnostic 36-frame attribution probes. (One legacy `v1` diagnostic—extending the empirical `bounce_curve` probe from `2.5k` to `25k` frames—is noted below as a test-reported ablation and did not alter `Tier 1.1`.)

Held-out **uncapped** comparison on `shared_test_seeds` (`32001..32016` x D1–D3 = `48` games, play until death, **`0/48` capped**, and the identical `7,200`-sample offline test set `vlm_test`). Single-stream decision latency is measured on the **same Apple M4 Pro host** (`1T` CPU for native planners in [`docs/evidence/same_host_latency_m4pro.json`](docs/evidence/same_host_latency_m4pro.json); `B=1` MPS for 0.8B Qwen; `B=1` A100 for 9B Qwen):

| Model | Input | Neural Params (Trainable) | Offline Top-1 Acc | Offline Macro-F1 | Uncapped Mean | Q1 | Median | Min | Max | Reached Max Diff | Single-Stream Latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Lookahead (Heat-Goal)* | Exact simulator state | 0 | — | — | 475,638.9 | 118,304 | 272,454.0 | 6,921 | 2,231,242 | 36 / 48 | — |
| Exact Lookahead (Reference) | Exact simulator state | 0 | 1.0000 (ref) | 1.0000 (ref) | 157,468.1 | 59,687 | 102,205.0 | 11,638 | 566,271 | 33 / 48 | 0.093 ms/f (M4 `1T`) |
| Specialist HNN (`v1` ablation) | Privileged state (2 nets + rules) | 6,179 (6,179) | 0.9704 | 0.8655 | 79,518.7 | 37,634 | 72,431.0 | 4,290 | 231,798 | 30 / 48 | 0.207 ms/f (M4 `1T`) |
| **Specialist HNN (`Tier 1.1`, primary)** | Privileged state (7 nets + $\Gamma$) | **12,498** (`12,498`) | **0.9669** | **0.8696** | **72,496.5** | **31,716** | **52,393.0** | **5,813** | **300,677** | **26 / 48** | **0.379 ms/f** (M4 `1T`) |
| Tier 2 Arm A v2 (`CMA-ES Utility`) | Privileged state (`Tier 1.1` + 25 genes) | 12,498 (+25 genes) | — | — | 49,873.5 | 26,598 | 43,878.5 | 9,980 | 221,171 | 21 / 48 | 0.553 ms/f (M4 `1T`) |
| Tier 2 Arm B v2 (`Multi-Tap DeepSets`) | Privileged state (9 nets + $\Gamma$ + 11 scalars) | 14,352 (14,352) | — | — | 40,119.7 | 17,551 | 32,271.5 | 1,921 | 130,086 | 16 / 48 | 0.455 ms/f (M4 `1T`) |
| **Qwen/Qwen3.5-0.8B (Pixels LoRA, r=16)** | 3 RGB frames (`128x128`) | **859.38M** (`6.39M`, `0.74%`) | **0.7963** | **0.2756** | **258.8** | **209** | **242.0** | **153** | **407** | **0 / 48** | **152.8 ms/f** (M4 MPS cached) |
| Random Baseline | None | 0 | 0.1111 (exp) | 0.1111 (exp) | 252.8 | 195 | 249.0 | 126 | 513 | 0 / 48 | 0.0003 ms/f |
| **Qwen/Qwen3.5-9B (Pixels LoRA, r=16)** | 3 RGB frames (`128x128`) | **9.44B** (`29.10M`, `0.31%`) | **0.8314** | **0.3325** | **200.0** | **187** | **190.5** | **152** | **499** | **0 / 48** | **125.7 ms/f** (A100 `B=1`) |
| Qwen/Qwen3.5-0.8B (Pixels+State Zero-shot) | 3 RGB frames + Tier 3 state | 852.99M (`0`) | 0.0308 | 0.0066 | 195.0 | 148 | 196.0 | 146 | 246 | 0 / 48 | 158.8 ms/f (M4 MPS cached) |
| **Qwen/Qwen3.5-0.8B (State-Only LoRA, r=16)** | Tier 3 state text only | **859.38M** (`6.39M`, `0.74%`) | **0.8292** | **0.3354** | **183.2** | **153** | **187.0** | **153** | **209** | **0 / 48** | **105.4 ms/f** (M4 MPS) |
| **Qwen/Qwen3.5-0.8B (Pixels+State LoRA, r=16)** | 3 RGB frames + Tier 3 state | **859.38M** (`6.39M`, `0.74%`) | **0.8175** | **0.3107** | **183.2** | **153** | **187.0** | **153** | **209** | **0 / 48** | **213.1 ms/f** (M4 MPS cached) |
| **Qwen/Qwen3.5-9B (State No-Vel LoRA, r=16)** | Tier 3 state (`v` masked) | **9.44B** (`29.10M`, `0.31%`) | **0.8339** | **0.1686** | **183.2** | **153** | **187.0** | **153** | **209** | **0 / 48** | **116.2 ms/f** (A100 `B=1`) |
| Qwen/Qwen3.5-9B (Pixels Zero-shot) | 3 RGB frames (`128x128`) | 9.41B (`0`) | 0.8669 | 0.1032 | 183.2 | 153 | 187.0 | 153 | 209 | 0 / 48 | — (`39.9 ms/f` A100 `B=16`) |
| Qwen/Qwen3.5-0.8B (Pixels Zero-shot) | 3 RGB frames (`128x128`) | 852.99M (`0`) | 0.8604 | 0.1041 | 183.2 | 153 | 187.0 | 153 | 209 | 0 / 48 | 203.3 ms/f (M4 MPS) |
| Qwen/Qwen3.5-0.8B (State-Only Zero-shot) | Tier 3 state text only | 852.99M (`0`) | 0.0318 | 0.0125 | 182.0 | 138 | 179.5 | 135 | 243 | 0 / 48 | 71.2 ms/f (M4 MPS) |
| Qwen/Qwen3.5-9B (State No-Vel Zero-shot) | Tier 3 state (`v` masked) | 9.41B (`0`) | 0.0010 | 0.0002 | 105.6 | 77 | 101.0 | 77 | 160 | 0 / 48 | — (`17.6 ms/f` A100 `B=16`) |

\* Four of `48` `Lookahead (Heat-Goal)` games survived past PICO-8's signed Q16.16 score ceiling (`32,767`, near `~890k` frames), where `score` wraps negative and suppresses score-gated patterns until it recovers past `0`. Its median (`272,454.0`) is unaffected, and every other policy had `0/48` score wraps (`max_score <= 20,204.0`).

### Training Compute Comparison

While the physics-structured specialist trains in seconds to minutes on CPU because of its `12,498`-parameter modular design, real HPC GPU compute is required for adapting and evaluating the `Qwen/Qwen3.5-9B` generalist (and multi-core CPU compute for multi-million-rollout uncapped evaluation and Shapley attribution):

| Model / Stage | Trainable Params | Hardware | Wall-Clock / Compute | Source |
|---|---:|---|---|---|
| Specialist `PotentialNet` + $\Gamma$ (40 ep) | `4,738` | Apple M4 Pro CPU (`2T`) | `10.4 s` | `hnn_ablation_and_scaling.json` |
| Specialist `Tier 1.1` (5 discrete modules) | `6,319` | `12`-vCPU Xeon CPU | Several min CPU (not logged individually) | `tier1_training_summary.json` |
| `Qwen/Qwen3.5-0.8B` Pixels LoRA (Stage 1 + 2) | `6,389,760` | Apple M4 Pro MPS (`bf16`) | `7,097 s + 6,483 s = 3.77 h` | `generalist_lora_training_history.json` |
| `Qwen/Qwen3.5-0.8B` State-Only LoRA (4 ep) | `6,389,760` | Apple M4 Pro MPS (`bf16`) | `10,915 s = 3.03 h` | `generalist_state_lora_training_history.json` |
| `Qwen/Qwen3.5-0.8B` Pixels+State LoRA (ep 1–3) | `6,389,760` | Apple M4 Pro MPS (`bf16`) | `12,345 s = 3.43 h` | `generalist_pixels_state_lora_training_history.json` |
| `Qwen/Qwen3.5-9B` Pixels LoRA (3 ep + eval, 3 chunks) | `29,097,984` | `1x` NVIDIA A100-PCIE-40GB | `3.089` A100 GPU-hours (`03:05:17`) | Slurm accounting (`VERIFICATION.md`) |
| `Qwen/Qwen3.5-9B` State No-Vel LoRA (3 ep + eval, 3 chunks) | `29,097,984` | `1x` NVIDIA A100-PCIE-40GB | `3.828` A100 GPU-hours (`03:49:39`) | Slurm accounting (`VERIFICATION.md`) |
| Total `Qwen/Qwen3.5-9B` HPC campaign (incl. calibration + zero-shot) | `29,097,984` | `1x` NVIDIA A100-PCIE-40GB | **`7.585` A100 GPU-hours** (`07:35:06`) | `VERIFICATION.md` |
| Full-game fidelity (`10.5M`) + Shapley (`43.6M`) + `2x2` uncapped | — | Apple M4 Pro CPU (`12T`) | `~55 min` total wall-clock (`12T`) | `docs/evidence/*_{full,attribution,2x2}*.json` |

**Equal-information Tier 3 ablation, causal confusion, and `11x` scaling ([`docs/evidence/generalist_causal_confusion_probe.json`](docs/evidence/generalist_causal_confusion_probe.json)):** Supplying exact Tier 3 state text to `Qwen/Qwen3.5-0.8B` raises offline macro-F1 monotonically (`0.2756 -> 0.3107 -> 0.3354`) yet drops live survival back to `183.2` frames (`48/48` stationary `normal_enemy` deaths). Direct counterfactual intervention on live frame `205` (`D1 seed=32001`, enemy `3.1 px` away, identical enemies and RGB frames) isolates velocity causal confusion (de Haan et al., NeurIPS 2019): at rest (`v=(0,0)`), both models predict `neutral` (`0.842` / `0.863`) even off-center (`0.820` / `0.875`), whereas setting `v=(+1.2,0)` drops `P(neutral)` to `0.090` / `0.036` (`24x` drop) and flips predictions to `right` (`0.708` / `0.830`), and `v=(-1.2,0)` flips both to `left` (`0.578` / `0.647`). At `11x` scale (`Qwen/Qwen3.5-9B`), `Pixels` LoRA raises offline macro-F1 to **`0.3325`** across all `9/9` classes but survives only `200.0` frames (`37/48` games match zero-shot lengths; longest `499` on D3 seed `32006`), while `State No-Vel` LoRA drops macro-F1 to `0.1686` and stays stationary at `183.2` frames (`48/48` `normal_enemy`), showing velocity removal alone does not prevent stationary collapse.

![Generalist input modality ablation and causal confusion intervention](docs/figures/generalist_input_modality_ablation.png)

On uncapped `shared_val_seeds` (`48` games, `0/48` capped), `Exact Lookahead` averages `112,056.4` (`33/48` sat), `Specialist v1` `74,320.9` (`31/48`), **`Specialist Tier 1.1`** **`55,974.4`** (`22/48`, median `48,042.0`, min `8,981`), `Arm A v1` `50,640.4`, `Arm B v2` `49,125.0`, `Arm A v2` `45,497.4`, and `Arm B v1` `27,546.5`.

![Held-out uncapped test survival comparison](docs/figures/comparison_test_survival.png)

### Uncapped Per-Difficulty Breakdown and Death Causes (`shared_test_seeds`, `48` games, `0/48` capped)

| Planner | Mean Frames | Q1 | Median | Min | Max | Sat (`D1/D2/D3`) | D1 Mean (`16`) | D2 Mean (`16`) | D3 Mean (`16`) | Deaths (`N/K/B/MR/SR`) | M4 Pro `12T` Amortized |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---|---:|
| Lookahead (Heat-Goal)* | 475,638.9 | 118,304 | 272,454.0 | 6,921 | 2,231,242 | 8 / 14 / 14 | 497,227.0 | 474,601.0 | 455,088.6 | 6 / 2 / 11 / 29 / 0 | 0.0508 ms/f |
| Exact Lookahead (HNN Cost) | 157,468.1 | 59,687 | 102,205.0 | 11,638 | 566,271 | 4 / 14 / 15 | 111,530.9 | 148,335.2 | 212,538.0 | 13 / 0 / 18 / 17 / 0 | 0.0196 ms/f |
| Specialist HNN (`v1`, `25k` probe) | 79,518.7 | 37,634 | 72,431.0 | 4,290 | 231,798 | 2 / 13 / 15 | 93,315.6 | 93,510.7 | 51,729.8 | 19 / 5 / 6 / 18 / 0 | 0.0285 ms/f |
| **Specialist HNN (`Tier 1.1`, 7 nets + $\Gamma$)** | **72,496.5** | **31,716** | **52,393.0** | **5,813** | **300,677** | **0 / 13 / 13** | **79,889.2** | **89,420.1** | **48,180.1** | **12 / 4 / 13 / 18 / 1** | **0.0600 ms/f** |
| Tier 2 Arm A v1 (`GA Utility`) | 59,657.5 | 32,033 | 53,749.5 | 7,838 | 154,198 | 0 / 12 / 15 | 60,385.1 | 65,993.4 | 52,594.1 | 8 / 4 / 20 / 16 / 0 | 0.0679 ms/f |
| Tier 2 Arm A v2 (`CMA-ES Utility`) | 49,873.5 | 26,598 | 43,878.5 | 9,980 | 221,171 | 0 / 6 / 15 | 69,074.6 | 36,433.6 | 44,112.4 | 11 / 2 / 11 / 23 / 1 | 0.0846 ms/f |
| Tier 2 Arm B v2 (`Multi-Tap DeepSets`) | 40,119.7 | 17,551 | 32,271.5 | 1,921 | 130,086 | 0 / 3 / 13 | 54,110.1 | 34,947.2 | 31,301.7 | 11 / 2 / 5 / 28 / 2 | 0.0817 ms/f |
| Tier 2 Arm B v1 (`DeepSets + SpawnNet`) | 36,376.8 | 10,245 | 28,795.5 | 612 | 148,242 | 0 / 9 / 12 | 34,059.0 | 42,925.0 | 32,146.5 | 12 / 1 / 6 / 20 / 9 | 0.0921 ms/f |

Death causes: `N` normal enemy, `K` kamikaze enemy, `B` kamikaze explosion, `MR` moving pattern rectangle, `SR` static pattern rectangle.

**Legacy `v1` `bounce_curve` ablation:** Extending `v1`'s empirical `bounce_curve` probe from `2,500` to `25,000` frames (out to speed `2.9375`) raised D2 100k-cap survival from `40,444.6` to `71,257.2` and uncapped overall to `79,518.7`.

## Interpretation

The specialist, generalist, and exact-physics benchmarks separate five effects (detailed in the accompanying IEEE TAI manuscript [`paper/main.pdf`](paper/main.pdf)):

- **Privileged world-model planning vs. pixel-input VLM control:** On identical held-out seeds and the same Apple M4 Pro host, `Specialist HNN (Tier 1.1)` (`12,498` neural params) survives **`280.1x` longer** uncapped (`72,496.5` vs. `258.8` frames; `216.5x` median), runs **`403x` faster** per decision (`0.379 ms` vs. `152.8 ms`, using `2.3%` of the `16.67 ms` 60 Hz budget while Qwen exceeds it by `9.2x`), and uses **`68,761x` fewer total parameters** (`511x` fewer trained parameters) than `Qwen/Qwen3.5-0.8B` LoRA. This is a system-level paradigm contrast: the specialist reads exact current coordinates (Tier 3) and searches 36 frames ahead, whereas the baseline generalist infers motion from three RGB images in one reactive pass.
- **Equal-information Tier 3 ablation and causal confusion:** Supplying `Qwen/Qwen3.5-0.8B` with the exact Tier 3 engine state (`State-Only` and `Pixels + State`) indicates that the gap is not merely a perception disadvantage. Adding Tier 3 state raises offline macro-F1 (`0.2756 -> 0.3107 -> 0.3354`) yet drops live survival back to `183.2` frames because offline behavioral cloning latches onto player velocity `v` as a causal-confusion shortcut (`a_t ≈ sign(v_t)`), verified by counterfactual velocity intervention (`P(neutral)` drops `24x` from `0.863` to `0.036`). The HNN specialist avoids this failure structurally because Tier 1 predicts physical transitions rather than imitating actions from `v`.
- **Zero-shot collapse, rank-16 LoRA, and `11x` scaling:** Zero-shot `Qwen3.5-0.8B` and `9B` collapse onto a single constant action. LoRA breaks neutral collapse on pixels (`0.2756` macro-F1 at `0.8B`, `0.3325` across all `9/9` classes at `9B`), yet `9B` live survival falls to `200.0` frames (`125.7 ms/f` even on an A100) and velocity-masked `9B` state stays stationary at `183.2` frames—showing offline agreement is not a reliable proxy for closed-loop control.
- **Ceiling distortion and cost-function gap:** Removing `6,000`-frame and `100,000`-frame caps exposes separations that short caps hid (at `100k`, `Exact Lookahead` appeared ahead of `Heat-Goal` on D3, whereas uncapped `Heat-Goal` leads on every difficulty).
- **36-frame error attribution and Tier 2 scoring:** Exact 10-factor Shapley attribution reveals that less than half (`46.2%`) of `Tier 1.1` 36-frame hit errors come from the 7 neural modules, while `28.0%` stem from unsimulated enemy spawns and patterns and `25.8%` from fixed rollout bookkeeping; an unconfounded $2\times2$ uncapped ablation confirms a matching `69.0% / 31.0%` dynamics-versus-foresight split of the survival gap to `Exact Lookahead`. Neither learned Tier 2 scoring arm beats default clearance scoring uncapped (`Arm A v2`: `49,873.5`, highest specialist min `9,980`; `Arm B v2`: `40,119.7`, removing the empirical spawn table).

## Install and reproduce

Prerequisites: Rust (`rust-toolchain.toml` pins `1.97.1`), `uv` with Python `3.12`, Git LFS (`git lfs pull`), and optionally `rsvg-convert` (`librsvg`) + `nix` (`ibm-plex`) for re-rendering vector SVG/PDF figures.

```sh
# 0. Populate Git LFS datasets and PEFT LoRA adapters after cloning
git lfs install --local
git lfs pull

# 1. Python environments
# Core specialist + plotting + tests (torch==2.6.0):
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
# Standalone generalist VLM environment (torch==2.15.0 on MPS, or torch==2.14.1+cu126 + flash-linear-attention==0.6.1 on A100):
uv venv --python 3.12 .venv-generalist
uv pip install --python .venv-generalist/bin/python -r requirements-generalist.txt

# 2. Rust workspace tests, release binaries, and formatting/clippy checks
cargo test --workspace -j 2
cargo build --release -p dodge-danger --bin dodge-danger --examples -j 2
cargo fmt -p dodge-core -p dodge-rl-env -p dodge-native-runner -p dodge-viewer -- --check
rustfmt --edition 2024 --check crates/dodge-danger/examples/vlm_dataset.rs crates/dodge-danger/examples/vlm_bridge.rs crates/dodge-danger/examples/error_attribution.rs
cargo clippy -p dodge-rl-env -p dodge-native-runner --no-deps -j 2
.venv/bin/pytest tests/ -v
```

Note: Upstream `dodge-native` (`c3996205`) files inside `crates/dodge-core`, `crates/dodge-danger`, and `crates/dodge-viewer` contain pre-existing `clippy` findings (`indexing_slicing`, `manual_range_contains`, `collapsible_if`). All tests, release builds (`-Dwarnings`), and new Rust examples pass cleanly with zero warnings.

```sh
# 3. Generate pixel shards (200,000 frames, seed 1907)
target/release/examples/pixel_dump models/specialist_hnn_events.json generated/pixels --frames 200000 --seed 1907

# 4. Train specialist HNN, export JSON, build v1 event layer, and evaluate
.venv/bin/python hnn/physics.py --train hnn/data/physics_train.ndjson --val hnn/data/physics_val.ndjson \
  --out generated/specialist_hnn.pt --seed 1907 --epochs 40 --augment d4 --weight-decay 1e-4 \
  --warmup-epochs 3 --patience 10 --threads 2 --history-out generated/hnn_history.json \
  --plot-out generated/hnn_training_curves.png
.venv/bin/python hnn/export_physics.py generated/specialist_hnn.pt generated/specialist_hnn.json
.venv/bin/python hnn/build_full_model.py --physics-pt generated/specialist_hnn.pt --out generated/specialist_hnn_events.json --bounce-frames 25000 --seed 1907 --threads 2
.venv/bin/python hnn/arrival_hnn.py --val hnn/data/physics_val.ndjson --model generated/specialist_hnn.pt --threads 2
target/release/examples/validate_field

# 5. Play headlessly with the primary Tier 1.1 specialist
target/release/dodge-danger --physics-model models/specialist_tier1_events.json --policy hnn --patterns --seed 1907 --frames 600 --out generated/smoke_trace.json

# 6. Collect black-box traces and train primary Tier 1.1 world model (30001..30010 train, 30011..30012 val)
target/release/examples/tier1_probe models/specialist_hnn_events.json generated/tier1_build 30001 12 2500 25000
.venv/bin/python hnn/train_tier1.py --base-model models/specialist_hnn_events.json --data-dir generated/tier1_build --out generated/specialist_tier1_events.json --metrics-out generated/tier1_training_summary.json --seed 1907 --threads 6

# 7. Tier 2 Arm A (21-gene GA v1 and 25-gene CMA-ES v2)
.venv/bin/python hnn/evolve_tier2_utility.py --base-model models/specialist_tier1_events.json --bin target/release/examples/eval_utility_batch --out generated/specialist_tier2_ga_utility.json --summary-out generated/tier2_ga_evolution_summary.json --seed 1907 --threads 12
.venv/bin/python hnn/evolve_tier2_arm_a_v2.py --base-model models/specialist_tier1_events.json --v1-model models/specialist_tier2_ga_utility.json --bin target/release/examples/eval_utility_batch --out generated/specialist_tier2_ga_v2.json --summary-out generated/tier2_ga_v2_evolution_summary.json --generations 5 --seed 1907 --threads 12

# 8. Tier 2 Arm B (SpawnDensityNet + DeepSets v1 and multi-tap v2)
target/release/examples/tier2_probe models/specialist_tier1_events.json generated/tier2_b_data 30013 24 2500 12
.venv/bin/python -m hnn.train_tier2_deepsets --base-model models/specialist_tier1_events.json --data-dir generated/tier2_b_data --eval-bin target/release/examples/eval_utility_batch --out generated/specialist_tier2_deepsets.json --summary-out generated/tier2_deepsets_training_summary.json --seed 1907 --threads 4 --es-threads 12
target/release/examples/tier2_b_v2_probe collect-bc models/specialist_tier2_ga_v2.json models/specialist_tier2_deepsets.json generated/tier2_b_v2_bc.jsonl 30013 24 4000 12
.venv/bin/python -m hnn.train_tier2_arm_b_v2 train-bc --arm-a-model models/specialist_tier2_ga_v2.json --spawn-base models/specialist_tier2_deepsets.json --bc-jsonl generated/tier2_b_v2_bc.jsonl --out generated/arm_b_v2_stage1.json --epochs 60 --lr 3e-3 --seed 1907 --threads 4
.venv/bin/python -m hnn.train_tier2_arm_b_v2 calibrate-es --model generated/arm_b_v2_stage1.json --eval-bin target/release/examples/eval_utility_batch --out generated/specialist_tier2_deepsets_v2.json --max-frames 35000 --pop-size 6 --seed 1907 --threads 12

# 9. Full-game fidelity, exact 10-factor Shapley attribution, 2x2 uncapped ablation, and figure
target/release/examples/error_attribution fidelity-full --model models/specialist_tier1_events.json --first-seed 32001 --seeds 16 --threads 12 --out generated/fidelity_full_test.json
target/release/examples/error_attribution shapley --model models/specialist_tier1_events.json --first-seed 32001 --seeds 16 --stride 1000 --threads 12 --out generated/error_attribution_test.json
target/release/examples/error_attribution survival-2x2 --model models/specialist_tier1_events.json --first-seed 32001 --seeds 16 --include-extra --threads 12 --out generated/survival_2x2_test.json
.venv/bin/python hnn/render_error_attribution.py --split test
.venv/bin/python hnn/render_torch_canvas_arch_overview.py

# 10. Generalist datasets (RGB frames + Tier 3 state), LoRA training, and evaluation (0.8B & 9B)
TRAIN_SEEDS="$(.venv/bin/python -c 'import json; print(",".join(map(str, json.load(open("splits.json"))["shared_train_seeds"])))')"
VAL_SEEDS="$(.venv/bin/python -c 'import json; print(",".join(map(str, json.load(open("splits.json"))["shared_val_seeds"])))')"
TEST_SEEDS="$(.venv/bin/python -c 'import json; print(",".join(map(str, json.load(open("splits.json"))["shared_test_seeds"])))')"

target/release/examples/vlm_dataset generated/vlm_train_state_6k --seeds "$TRAIN_SEEDS" --difficulties 1,2,3 --frames-per-game 6000 --sample-stride 24 --frame-gap 2 --teacher exact --include-state --patterns
target/release/examples/vlm_dataset generated/vlm_val_state_6k   --seeds "$VAL_SEEDS"   --difficulties 1,2,3 --frames-per-game 6000 --sample-stride 40 --frame-gap 2 --teacher exact --include-state --patterns
target/release/examples/vlm_dataset generated/vlm_test_state     --seeds "$TEST_SEEDS"  --difficulties 1,2,3 --frames-per-game 600  --sample-stride 4  --frame-gap 2 --teacher exact --physics-model models/specialist_tier1_events.json --include-state --patterns

# Train 0.8B Pixels (two-stage), State-Only, and Pixels+State LoRA:
.venv-generalist/bin/python -m generalist.train_lora --model-id Qwen/Qwen3.5-0.8B --input-mode pixels --train-dir generated/vlm_train_state_6k --val-dir generated/vlm_val_state_6k --max-val-samples 2400 --out-dir generated/qwen35_lora_6k --seed 1907 --epochs 3 --batch-size 8 --grad-accum 4 --lr 2e-4 --neutral-keep-ratio 0.30 --data-frac 0.25 --augment d4 --class-weight sqrt_inv --bf16
.venv-generalist/bin/python -m generalist.train_lora --model-id Qwen/Qwen3.5-0.8B --input-mode pixels --resume-adapter generated/qwen35_lora_6k --train-dir generated/vlm_train_state_6k --val-dir generated/vlm_val_state_6k --max-val-samples 1200 --out-dir generated/qwen35_lora_v2 --seed 1908 --epochs 3 --batch-size 8 --grad-accum 4 --lr 1.5e-4 --neutral-keep-ratio 0.15 --data-frac 0.35 --augment d4 --class-weight sqrt_inv --bf16
.venv-generalist/bin/python -m generalist.train_lora --model-id Qwen/Qwen3.5-0.8B --input-mode state        --train-dir generated/vlm_train_state_6k --val-dir generated/vlm_val_state_6k --max-val-samples 1200 --out-dir generated/qwen35_lora_state        --seed 1907 --epochs 4 --batch-size 4 --grad-accum 8 --lr 2e-4 --neutral-keep-ratio 0.18 --data-frac 0.35 --augment d4 --class-weight sqrt_inv --bf16
.venv-generalist/bin/python -m generalist.train_lora --model-id Qwen/Qwen3.5-0.8B --input-mode pixels_state --train-dir generated/vlm_train_state_6k --val-dir generated/vlm_val_state_6k --max-val-samples 1200 --out-dir generated/qwen35_lora_pixels_state --seed 1907 --epochs 4 --batch-size 4 --grad-accum 8 --lr 2e-4 --neutral-keep-ratio 0.18 --data-frac 0.30 --augment d4 --class-weight sqrt_inv --bf16

# Train 9B Pixels and State No-Vel LoRA (NVIDIA A100-PCIE-40GB, USE_HUB_KERNELS=NO):
USE_HUB_KERNELS=NO .venv-generalist/bin/python -m generalist.train_lora --model-id Qwen/Qwen3.5-9B --input-mode pixels       --train-dir generated/vlm_train_state_6k --val-dir generated/vlm_val_state_6k --out-dir generated/qwen35_9b_lora_pixels       --seed 1907 --epochs 3 --batch-size 4  --grad-accum 8 --lr 1.5e-4 --neutral-keep-ratio 0.18 --data-frac 1.0 --augment d4 --class-weight sqrt_inv --bf16
USE_HUB_KERNELS=NO .venv-generalist/bin/python -m generalist.train_lora --model-id Qwen/Qwen3.5-9B --input-mode state_no_vel --train-dir generated/vlm_train_state_6k --val-dir generated/vlm_val_state_6k --out-dir generated/qwen35_9b_lora_state_no_vel --seed 1907 --epochs 3 --batch-size 16 --grad-accum 2 --lr 1.5e-4 --neutral-keep-ratio 0.18 --data-frac 1.0 --augment d4 --class-weight sqrt_inv --gradient-checkpointing --bf16

# Evaluate committed PEFT adapters directly on held-out test (offline + uncapped gameplay):
.venv-generalist/bin/python -m generalist.eval_offline  --mode qwen_lora   --model-id Qwen/Qwen3.5-0.8B --input-mode pixels --adapter-dir models/adapters/qwen35_0.8b_lora_pixels --data-dir generated/vlm_test_state --split test --confirm-final-test --bf16 --out generated/eval_08b_pixels_offline.json
.venv-generalist/bin/python -m generalist.eval_gameplay --policy qwen_lora --model-id Qwen/Qwen3.5-0.8B --input-mode pixels --adapter-dir models/adapters/qwen35_0.8b_lora_pixels --split test --confirm-final-test --max-frames 0 --bf16 --out generated/eval_08b_pixels_gameplay.json
```

## HPC jobs

All `Qwen/Qwen3.5-0.8B` zero-shot and LoRA runs were executed locally on an Apple M4 Pro (MPS `bf16`), and all `Qwen/Qwen3.5-9B` runs (`pixels` and `state_no_vel`, `7.585` A100 GPU-hours total) were executed on single `NVIDIA A100-PCIE-40GB` GPUs on a Slurm HPC cluster using checkpointed chunks. The Slurm scripts in [`scripts/`](scripts/) document the cluster workflow when submitted from the repository root with `-A <account>`:

```sh
sbatch -A <account> scripts/data.sbatch 1907
sbatch -A <account> scripts/train.sbatch 1907
sbatch -A <account> scripts/train_generalist.sbatch 1907
sbatch -A <account> scripts/train_generalist_9b.sbatch 1907 pixels
sbatch -A <account> scripts/train_generalist_9b.sbatch 1907 state_no_vel
sbatch -A <account> scripts/evaluate.sbatch 1907
sbatch -A <account> scripts/eval_compare.sbatch 1907 models/adapters/qwen35_0.8b_lora_pixels
```

All underlying Python and Rust commands were executed verbatim during training and evaluation, while the generic `.sbatch` template wrappers in `scripts/` were not submitted verbatim.

## Manuscript and Research Poster

- **IEEE TAI Manuscript:** The complete 10-page manuscript is in [`paper/main.tex`](paper/main.tex) and [`paper/main.pdf`](paper/main.pdf) (compiled with `tectonic`).
- **48×36 in Research Poster:** The print-ready PDF is in [`poster/dodge_poster_48x36.pdf`](poster/dodge_poster_48x36.pdf) (previewed at the top of this README), with HTML source, game-frame assets, and rebuild scripts documented in [`poster/README.md`](poster/README.md).

## Attribution, Licensing, and Background

- **Funding acknowledgment:** This work is partially supported by the NSF Research Traineeship (NRT) grant # 2346001 at Tennessee Tech University.
- **Collaboration and contributions:** Lucas Starkey originally introduced Taylor Turner to *Dodge*, inspired Taylor to join the effort, built separate *Dodge* models outside this repository, and contributed ideas and feedback throughout Taylor's focus on the HNN and hyper-specialist planner. Taylor Turner authored the specialist HNN/Tier 1.1/Tier 2 code, the generalist VLM adaptation and evaluation pipeline, and this README.
- **Game cartridge and license:** Artridge's *Dodge* ([`assets/dodge.p8`](assets/dodge.p8), [artridge.itch.io/dodge](https://artridge.itch.io/dodge)), licensed under **[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)** (see [`LICENSE`](LICENSE), which governs the cartridge and derivative game assets).
- **Engine and environment provenance:** Deterministic Rust engine derived from `dodge-native` (`c3996205`). [`crates/dodge-rl-env`](crates/dodge-rl-env) retains Lucas Starkey's (`LaunchSpark/DodgeAI`) `VelocityFlow` layout and `death_cause` conventions with attribution; all LaunchSpark PPO training, policy, and dashboard code is excluded from this submission tree.
- **Foundation models:** `Qwen/Qwen3.5-0.8B` and `Qwen/Qwen3.5-9B` by the Qwen Team (Alibaba Cloud), licensed under **Apache 2.0**.
- **Libraries and tools:** Built with Rust (`rustc 1.97.1`), PyTorch (`torch`), `torchvision`, Hugging Face `transformers`, `peft`, `accelerate`, `safetensors`, `flash-linear-attention`, `numpy`, `matplotlib`, `pillow`, and `pytest`.
- **External background artifacts:** Historical PPO checkpoints and the marimo visualizer studio live outside this repository.
