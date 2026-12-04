# Verification record

## Environment and pinned versions

- **Primary machine and OS:** Apple Silicon (`arm64`), macOS `27.0.1` (build `26A434`)
- **Remote Tier 1 compute host (`homelab`):** `Intel(R) Xeon(R) CPU X5675 @ 3.07GHz` (`12` vCPUs under QEMU `pc-q35-10.1`), `NixOS x86_64`, `rustc 1.97.1`, `Python 3.12.8`, `torch 2.5.1`, `numpy 1.26.4`, `pytest 8.3.3`
- **Rust toolchain (`rust-toolchain.toml`):** `rustc 1.97.1 (8bab26f4f 2026-07-14)`, `cargo 1.97.1 (c980f4866 2026-06-30)`
- **Python (`uv` managed `.venv`):** `Python 3.12.15`
- **Pinned Python packages (`requirements.txt`):** `matplotlib==3.11.2`, `numpy==2.1.3`, `pillow==13.0.0`, `pytest==9.2.0`, `torch==2.6.0`
- **Git LFS (`nix shell nixpkgs#git-lfs`):** `git-lfs/3.8.1 (darwin arm64)`

## Repository scope and provenance

- Initialized from `dodge-native` commit `c39962051178b9dd140b0ee9d92bc55b768eb24c` and the local `hnn/` study directory.
- LaunchSpark's `learning/` directory and `SOURCE-COMMIT-MAP.md` were removed. `crates/dodge-rl-env` stays in the workspace with attribution to LaunchSpark/DodgeAI for `VelocityFlow` and `death_cause` conventions.
- `hnn/features.py` does not exist in the source study and is not imported by `hnn/train.py`; Taylor explicitly accepted its omission. `project3-file-inventory.md` was unavailable; Section 2 of the project requirements was used as the source of truth.
- Missing event-layer scripts (`events.py`, `bounce.py`, `bounce_curve.py`, `spawns.py`, `fit_kamikaze_observed.py`, `fidelity_accel.py`, `fidelity_kamikaze_rate.py`, `fidelity.py`) were imported and wired through `hnn/build_full_model.py`.

## Artifact SHA-256 hashes

- `hnn/data/physics_train.ndjson` (Git LFS): `f03bd41c12b95e4da3f9280d53bb21125e7c4b00b210854e0dccc893914b84a0`
- `hnn/data/physics_val.ndjson` (Git LFS): `cbd40e5e886284e00f529e8b6637003671bc3d4fde8f6cf6e0f88731e52c4880`
- `hnn/physics.pt`: `50f971f43cbf77317b72d45894ed9e2dcbaf02ab00264cf6a4f4bd93d7d1cd7b`
- `models/specialist_hnn.pt`: `d0dfb17e8745ea319b3deb9469b2730a30c6d4a01079f3d7b7c038b808c59a40`
- `models/specialist_hnn_events.json`: `3fb59350d0a5732b8ea118da568ae8ee827a91695896c9ca28dd549908d51a2c` (`135,320` bytes)
- `models/specialist_tier1_events.json`: `11d5eea6a55740916e7a76c261d13c6d56bb28696eab712f6a8f4771aab93137` (`255,735` bytes)

## Seed splits (`splits.json`)

- `master_seed`: `1907`
- `physics_train_seeds`: `3000..3009` (`0` protected-seed matches)
- `physics_val_seeds`: `9500..9503` (`0` protected-seed matches)
- `shared_train_seeds`: `30001..30080` (`0` protected-seed matches)
- `shared_val_seeds`: `31001..31016` (`0` protected-seed matches)
- `shared_test_seeds`: `32001..32016` (`0` protected-seed matches; touched once at end for specialist/baseline test metrics)
- `dodge083_dev_seeds`: `1907, 2909, 3911, 4913, 5917, 6919, 7927, 8929, 9931, 10937, 11939, 12941` (`0` protected-seed matches)
- `validate_field` internal seeds (`0..23`): `0` protected-seed matches

## Verification results (including clean-room clone)

Clean-room verification ran in `../dodge-project3-verify` cloned via `nix shell nixpkgs#git-lfs -c git clone`, followed by `git lfs install --local && git lfs pull` and the commands in `README.md`.

| Check | Scope / Command | Status | Observed result |
|---|---|---|---|
| Rust workspace tests | `cargo test --workspace -j 2` | Passed | `228/228` tests passed (`dodge-core` 140, `dodge-danger` 19, `dodge-native-runner` 5, `dodge-rl-env` 53, `dodge-viewer` 11) |
| Rust release build | `cargo build --release -p dodge-danger --bin dodge-danger --examples -j 2` | Passed | Zero errors/warnings under `.cargo/config.toml` `-Dwarnings` |
| Rust fmt & clippy (Option A) | `cargo fmt` on `dodge-core`, `dodge-rl-env`, `dodge-native-runner`, `dodge-viewer`; `rustfmt --edition 2024 --check` on `vlm_dataset.rs` and `vlm_bridge.rs`; `cargo clippy` on `dodge-rl-env`, `dodge-native-runner`, and new examples | Passed | Zero warnings in new code and clean crates. `crates/dodge-danger/src/{hnnplan,lib,main}.rs` received surgical edits for `PolicyKind::Exact` while leaving unmodified upstream `c3996205` files untouched |
| Python unit & bridge tests | `.venv/bin/pytest tests/ -v` | Passed | `9/9` passed (`test_hnn_physics.py`, `test_generalist_d4.py`, `test_generalist_model.py` incl. live `vlm_bridge` subprocess round-trip), also verified in clean clone |
| Pixel generation (smoke) | `pixel_dump models/specialist_hnn_events.json ... --frames 4000 --seed 1907` + `hnn/pixels_peek.py` | Passed (smoke) | Wrote `4,000` frames cleanly in clean clone; full `200,000`-frame shard generation was skipped locally to avoid writing ~3.3 GB before push |
| Specialist HNN training (full) | `hnn/physics.py --seed 1907 --epochs 40 --augment d4 --weight-decay 1e-4 --warmup-epochs 3 --patience 10` | Passed | `val_p_rmse = 0.00151` (coasting `0.00999`), `1 - Gamma = 0.98983` (engine `0.98999`), 30-frame rollout `0.326 px` (coasting `5.667 px`), reproduced identically in clean clone |
| Specialist ablations & scaling | `baseline`, `d4_only`, `full_upgraded`, `data_frac` in `{0.1, 0.25, 0.5, 1.0}` | Passed | Saved `docs/evidence/hnn_ablation_and_scaling.json` and `docs/figures/hnn_ablation.png` |
| Full event-layer build | `hnn/build_full_model.py --bounce-frames 25000` on `30001..30012` x D1–D3 | Passed | `events.py` acc `0.980`, `blast` `{1.0, 1.0, 30.0}`, `rect` `{0.01999, 2.0}`, `kamikaze_accel=0.009994`, `kamikaze_rate={25.0, 0.009995}`, `bounce_curve` D1 `0.8125..1.8125` / D2 `1.0625..2.9375` (`16` static, `13` moving) / D3 `1.8125..2.9375`; `models/specialist_hnn_events.json` (`135,320` bytes, all 8 non-`bounce_curve` keys byte-for-byte identical to the prior `2,500`-frame build) |
| Arrival-field evaluation | `hnn/arrival_hnn.py --val hnn/data/physics_val.ndjson --model ...` | Passed | `corr 0.954`, `MAE all 0.34`, `MAE hit cells 3.33`, `hit<=12` P `0.79` R `0.99`, `hit<=24` P `0.93` R `0.93` (clean clone matches `models/specialist_hnn.pt` and `hnn/physics.pt`) |
| Exact field validator | `target/release/examples/validate_field` | Passed | `840/840` exact across D1–D3 (`0.00` MAE, `0` worst), also verified in clean clone |
| First-hit fidelity probes | `fidelity` on DODGE-083 (`12` seeds) & `shared_val_seeds` (`16` seeds) | Passed | Re-verified on `3fb59350...`: DODGE-083 (`5,220` cases): H24 P `1.000`/R `1.000`, H36 P `1.000`/R `0.997`, MAE `0.008` (`284/284` exact enemy contact); Val (`6,960` cases): H24 P `0.991`/R `1.000`, H36 P `1.000`/R `0.992` |
| Headless gameplay smoke | `dodge-danger --physics-model models/specialist_hnn_events.json --policy hnn --patterns --seed 1907 --frames 600` | Passed | `survival=600 dead=false frames=600`, also verified in clean clone |
| VLM dataset export (smoke + val/test) | `vlm_dataset --teacher exact` on `shared_val_seeds` and `shared_test_seeds` (`600` frames/game, stride `4`, gap `2`) | Passed | `7,200` val samples and `7,200` test samples using matched `Exact Lookahead` teacher |
| Held-out gameplay comparison (specialist & baselines) | `generalist.eval_gameplay` on `shared_test_seeds` (`48` games, cap `6,000`, planner-only `--survival` mode) | Passed | `exact`: `48/48` capped (`6000.0`, `0.053 ms/frame`); `hnn`: `47/48` capped (`5964.4` mean, D2 `seed 32005` died at frame `4,290`, `0.065 ms/frame`); `random`: `mean 252.8`, `0/48` capped (`min 126`, `0.0003 ms/frame`). On `shared_val_seeds`, `hnn` and `exact` both hit `48/48` capped (`6000.0`, `0.065` and `0.052 ms/frame`) |
| 100k endurance & max-speed comparison | `generalist.eval_gameplay` on `shared_test_seeds` (`48` games, cap `100,000`, `--threads 2`, diagnostic path allocs disabled) | Passed | `lookahead` (Heat-Goal): `38/48` capped (`88,009.4` mean, `0.1512 ms/f`, `6,613 fps`); `exact` (HNN Cost): `26/48` capped (`81,290.9` mean, `0.0613 ms/f`, `16,325 fps`); `hnn` (`25k` bounce probe): `13/48` capped (`65,184.0` mean, D1 `78,515.6`, D2 `71,257.2`, D3 `45,779.2`, `0.0953 ms/f`, `10,488 fps`); preserved `2.5k` probe baseline (`specialist_test_100k_probe2500.json`): `7/48` capped (`55,057.5` mean, D2 `40,444.6`, `0.0918 ms/f`, `10,888 fps`). Saved `docs/figures/comparison_test_100k.png` |
| Engine equivalence cross-check (`19e3e66` vs `c3996205`) | Marimo studio binary (`19e3e66`) vs `dodge-project3` (`c3996205`), `D3 --patterns` (`powerups=false`, horizon `36`) | Passed (3 runs) | Exact frame/cap matches: seed `32012` `lookahead` died at frame `6,921` on both; seed `42` `lookahead` survived `30,000/30,000` on both; seed `32012` `hnn` (`models/physics_events.json`) survived `20,000/20,000` on both. Full 48-seed cross-binary replay unverified |
| Torch Canvas architecture diagrams | `.venv/bin/python hnn/render_torch_canvas_arch.py` (`rsvg-convert -w 2200`) | Passed | Generated `arch_specialist_hnn.{svg,png}` and `arch_exact_lookahead.{svg,png}` (`2200x1677` px), verified standalone `Physics` module (`4,738` trainable params) and round-trip `#zip=` URL |
| Offline HNN vs. Exact Lookahead agreement | `generalist.eval_offline --mode hnn_recorded` against `--teacher exact` on `val` (`7,200`) and `test` (`7,200`) | Passed | Test (re-verified on `3fb59350...`): `top1_acc=0.9704` (`6,987/7,200`), `macro_f1=0.8655`; Val (600-frame baseline): `top1_acc=0.9703`, `macro_f1=0.8425` |
| Tier 1 Rust tests, clippy, and Python tests (`homelab`) | `cargo test -p dodge-danger`, `cargo clippy -p dodge-danger --tests --examples`, `tier1_probe` + `train_tier1.py`, `pytest tests/test_tier1_models.py` | Passed | `23/23` `dodge-danger` unit tests passed (incl. ReLU activation, flattened weights, `16`-entry lifecycle cache, and bit-identical rect preroll), `0` clippy warnings in edited/new code, `2/2` `test_tier1_models.py` passed (`11,876` neural params, zero legacy transition rule keys; internal val: Player `36`-step mean `0.0420` / max `0.1405 px`, KamikazeRate `mae 0.00171`, Rebound `rmse 0.06542`, Lifecycle `acc_min 0.99969`, Rect `acc_min 0.99892`) |
| Tier 1 validation gate (`homelab`) | `fidelity` (`DODGE-083` & `val`) + `eval_gameplay --policy hnn --split val --max-frames 6000 --threads 4` | Passed | DODGE-083 (`5,220` cases): H24 P `0.837`/R `1.000`, H36 P `0.973`/R `0.994`, MAE `0.090`; Val (`6,960` cases): H24 P `0.845`/R `1.000`, H36 P `0.973`/R `0.996`, MAE `0.110`; Val `6k` gameplay: **`48/48` capped** (`6000.0` mean, `0.609 ms/f`) |
| Tier 1 held-out test (`homelab`) | `eval_offline`, `eval_gameplay` `6k` (`--threads 4`, + same-CPU `v1`), and `100k` (`--threads 10`) on `shared_test_seeds` | Passed | Offline (`7,200`): `top1_acc=0.9021`, `macro_f1=0.5698`; Test `6k`: **`45/48` capped** (`5855.8` mean, min `2750`, D1 `6000.0`, D2 `5701.1`, D3 `5866.4`, `0.617 ms/f` vs same-CPU `v1` `47/48` capped, `5964.4` mean, `0.223 ms/f`); Test `100k`: **`35,601.0` mean** (`2/48` capped, median `32,489.5`, D1 `48,446.6`, D2 `27,498.2`, D3 `30,858.2`, `0.7163 ms/f` at `10` threads) |

### Upstream `clippy` and `rustfmt` deviation (Option A)

Running `cargo clippy --workspace --all-targets` and `cargo fmt --all --check` workspace-wide fails on unmodified upstream files from `dodge-native` `c3996205`:
- `crates/dodge-core`: 31 `clippy::indexing_slicing` errors in `src/m0_policy.rs`, `src/planner.rs`, and `src/value.rs`.
- `crates/dodge-danger`: 18 lib / 19 `--all-targets` clippy errors (such as `manual_range_contains`), plus formatting diffs in 7 unmodified files (`examples/bounce_probe.rs`, `examples/explain_death.rs`, `examples/fidelity_hard.rs`, `examples/pixel_dump.rs`, `src/deaths.rs`, `src/hnnplan.rs`, `src/observe.rs`).
- `crates/dodge-viewer`: 1 `clippy::collapsible_if` error in `src/main.rs`.

Those upstream files stay mostly untouched to preserve proven engine behavior, with surgical edits in `crates/dodge-danger/src/{hnnplan,lib,main}.rs` to add `PolicyKind::Exact` and skip discarded `--survival` diagnostics. All new Rust code (`vlm_dataset.rs`, `vlm_bridge.rs`, `exact_lookahead`) and `dodge-rl-env` / `dodge-native-runner` pass `rustfmt` and `clippy` cleanly with zero new warnings.

## Publish and hygiene scan

Scanned all `188` tracked files (`git ls-files`) prior to push:
- **Private identifiers:** `0` matches.
- **Protected seeds:** `1` distinct seed pattern substring match inside `assets/dodge.p8` (`0` matches in `splits.json`, scripts, docs, models, or evidence files).
- **Email pattern:** Matches in `3` binary files only (`docs/figures/arch_exact_lookahead.png`, `hnn/physics.pt`, `models/specialist_hnn.pt`; `0` matches in text files).
- **Absolute user home paths:** `0` matches across all tracked files.
- **Files > 100 MB outside Git LFS:** `0`.
- **LaunchSpark `learning/` or `SOURCE-COMMIT-MAP.md`:** `0` files present.

## Unverified / TBD (pending HPC execution)

- **Unmodified non-Tier-1 boundaries:** Rollout cost terms and the empirical `spawn` table (Tier 2), plus exact state inputs (`read_exact_bodies`, `rect_snapshot`, game speed, and difficulty; Tier 3) remain outside Tier 1 and are unchanged.
- **Unverified on this Mac host directly for Tier 1:** Tier 1 compilation, training, fidelity, and gameplay benchmarks executed on `homelab` (`Intel Xeon X5675`) while local Mac load was elevated (`~21–59`), with `v1` cross-checked on both hosts (`47/48` capped, `5,964.4` mean on both).
- **`Qwen/Qwen3.5-0.8B` generalist:** Zero-shot and LoRA GPU training (`scripts/train_generalist.sbatch`) and final test evaluation (`scripts/eval_compare.sbatch`) remain **TBD — pending HPC GPU run**.
- Full `200,000`-frame `pixel_dump` generation and cluster submission of all `.sbatch` jobs remain with Taylor on the HPC cluster.
