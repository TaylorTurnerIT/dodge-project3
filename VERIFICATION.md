# Verification record

## Environment and pinned versions

- **Machine and OS:** Apple Silicon (`arm64`), macOS `27.0.1` (build `26A434`)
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
- `models/specialist_hnn_events.json`: `a1f6954e4635ce10ca077d5036c11b93b44ea8b696477df90a8208ff8359782c`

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
| Full event-layer build | `hnn/build_full_model.py` on `30001..30012` x D1–D3 | Passed | `events.py` acc `0.980`, `blast` `{1.0, 1.0, 30.0}`, `rect` `{0.01999, 2.0}`, `kamikaze_accel=0.009994`, `kamikaze_rate={25.0, 0.009995}`; `models/specialist_hnn_events.json` (`134,515` bytes) |
| Arrival-field evaluation | `hnn/arrival_hnn.py --val hnn/data/physics_val.ndjson --model ...` | Passed | `corr 0.954`, `MAE all 0.34`, `MAE hit cells 3.33`, `hit<=12` P `0.79` R `0.99`, `hit<=24` P `0.93` R `0.93` (clean clone matches `models/specialist_hnn.pt` and `hnn/physics.pt`) |
| Exact field validator | `target/release/examples/validate_field` | Passed | `840/840` exact across D1–D3 (`0.00` MAE, `0` worst), also verified in clean clone |
| First-hit fidelity probes | `fidelity` on DODGE-083 (`12` seeds) & `shared_val_seeds` (`16` seeds) | Passed | DODGE-083 (`5,220` cases): H24 P `1.000`/R `1.000`, H36 P `1.000`/R `0.997`, MAE `0.008` (matches `models/physics_events.json`); Val (`6,960` cases): H24 P `0.991`/R `1.000`, H36 P `1.000`/R `0.992`; clean clone seed `1907`: `30/30` exact |
| Headless gameplay smoke | `dodge-danger --physics-model models/specialist_hnn_events.json --policy hnn --patterns --seed 1907 --frames 600` | Passed | `survival=600 dead=false frames=600`, also verified in clean clone |
| VLM dataset export (smoke + val/test) | `vlm_dataset --teacher exact` on `shared_val_seeds` and `shared_test_seeds` (`600` frames/game, stride `4`, gap `2`) | Passed | `7,200` val samples and `7,200` test samples using matched `Exact Lookahead` teacher |
| Held-out gameplay comparison (specialist & baselines) | `generalist.eval_gameplay` on `shared_test_seeds` (`48` games, cap `6,000`, planner-only `--survival` mode) | Passed | `exact`: `48/48` capped (`6000.0`, `0.053 ms/frame`); `hnn`: `48/48` capped (`6000.0`, `0.063 ms/frame`); `random`: `mean 252.8`, `0/48` capped (`min 126`, `0.0003 ms/frame`). On `shared_val_seeds`, `exact` also hit `48/48` capped (`6000.0`, `0.052 ms/frame`) |
| 100k endurance & max-speed comparison | `generalist.eval_gameplay` on `shared_test_seeds` (`48` games, cap `100,000`, `--threads 2`, diagnostic path allocs disabled) | Passed | `lookahead` (Heat-Goal): `38/48` capped (`88,009.4` mean, `0.1512 ms/f`, `6,613 fps`); `exact` (HNN Cost): `26/48` capped (`81,290.9` mean, `0.0613 ms/f`, `16,325 fps`); `hnn`: `7/48` capped (`55,057.5` mean, `0.0918 ms/f`, `10,888 fps`). Saved `docs/figures/comparison_test_100k.png` |
| Torch Canvas architecture diagrams | `.venv/bin/python hnn/render_torch_canvas_arch.py` (`rsvg-convert -w 2200`) | Passed | Generated `arch_specialist_hnn.{svg,png}` and `arch_exact_lookahead.{svg,png}` (`2200x1677` px), verified standalone `Physics` module (`4,738` trainable params) and round-trip `#zip=` URL |
| Offline HNN vs. Exact Lookahead agreement | `generalist.eval_offline --mode hnn_recorded` against `--teacher exact` on `val` (`7,200`) and `test` (`7,200`) | Passed | Test: `top1_acc=0.9704` (`6,987/7,200`), `macro_f1=0.8655`; Val: `top1_acc=0.9703`, `macro_f1=0.8425` |

### Upstream `clippy` and `rustfmt` deviation (Option A)

Running `cargo clippy --workspace --all-targets` and `cargo fmt --all --check` workspace-wide fails on unmodified upstream files from `dodge-native` `c3996205`:
- `crates/dodge-core`: 31 `clippy::indexing_slicing` errors in `src/m0_policy.rs`, `src/planner.rs`, and `src/value.rs`.
- `crates/dodge-danger`: 18 lib / 19 `--all-targets` clippy errors (such as `manual_range_contains`), plus formatting diffs in 7 unmodified files (`examples/bounce_probe.rs`, `examples/explain_death.rs`, `examples/fidelity_hard.rs`, `examples/pixel_dump.rs`, `src/deaths.rs`, `src/hnnplan.rs`, `src/observe.rs`).
- `crates/dodge-viewer`: 1 `clippy::collapsible_if` error in `src/main.rs`.

Those upstream files stay mostly untouched to preserve proven engine behavior, with surgical edits in `crates/dodge-danger/src/{hnnplan,lib,main}.rs` to add `PolicyKind::Exact` and skip discarded `--survival` diagnostics. All new Rust code (`vlm_dataset.rs`, `vlm_bridge.rs`, `exact_lookahead`) and `dodge-rl-env` / `dodge-native-runner` pass `rustfmt` and `clippy` cleanly with zero new warnings.

## Publish and hygiene scan

Scanned all `176` tracked files (`git ls-files`) prior to push:
- **Private identifiers:** `0` matches.
- **Protected seeds:** `2` fixed-string matches in `assets/dodge.p8` (substring occurrences inside longer cartridge hex/digit strings; `0` matches in `splits.json`, scripts, docs, or evidence files).
- **Email pattern:** `4` matches in binary files (`1` each in `docs/figures/arch_specialist_hnn.png`, `docs/figures/arch_exact_lookahead.png`, `hnn/physics.pt`, and `models/specialist_hnn.pt`; `0` matches in text files).
- **Absolute user home paths:** `0` matches across all tracked files.
- **Files > 100 MB outside Git LFS:** `0`.
- **LaunchSpark `learning/` or `SOURCE-COMMIT-MAP.md`:** `0` files present.

## Unverified / TBD (pending HPC execution)

- `Qwen/Qwen3.5-0.8B` zero-shot and LoRA GPU training (`scripts/train_generalist.sbatch`) and final test evaluation (`scripts/eval_compare.sbatch`) were not executed on this Mac and remain **TBD — pending HPC GPU run**.
- Full `200,000`-frame `pixel_dump` generation and cluster submission of all `.sbatch` jobs remain with Taylor on the HPC cluster.
