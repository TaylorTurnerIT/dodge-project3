# AI-4200/5200 Project 3: A Specialist vs. a Generalist

## Problem

Learn the dynamics of the game Dodge, then use a learned potential field to select safe actions in its deterministic game engine.

## Data

The HNN training and validation files are recorded rollouts from the project study. `physics_train.ndjson` and `physics_val.ndjson` are stored with Git LFS. Their SHA-256 hashes are recorded below. Pixel frames are generated from the included deterministic engine and are not committed.

Train data SHA-256: `f03bd41c12b95e4da3f9280d53bb21125e7c4b00b210854e0dccc893914b84a0`

Validation data SHA-256: `cbd40e5e886284e00f529e8b6637003671bc3d4fde8f6cf6e0f88731e52c4880`

The expected train/validation/test split and total pixel-frame count require confirmation from a reproduced data-generation run. No test split is claimed here.

## Metric

The included Rust fidelity probes compare model-predicted danger against the deterministic engine. The arrival-field example compares learned arrival estimates with exact engine arrival. Reported results remain TBD until reproduction.

## Work that influenced your approach

The specialist uses the Hamiltonian Neural Network approach in the included `hnn/physics.py` and `hnn/train.py`, with the deterministic Dodge engine providing the task-specific data and evaluation.

## The model you built

The specialist is a learned physics model and potential controller, paired with a Rust planner. The included source preserves the study implementation. Training uses the source defaults and fixed seed supplied on the command line. No training redesign or new run was performed during repository preparation. `hnn/features.py` is absent and was explicitly accepted; `train.py` does not import it.

## The generalist

TBD — foundation model to be chosen (next step)

## Results

TBD — reproduction and comparison have not been run in this repository.

## Interpretation

TBD until the generalist comparison exists.

## Install and reproduce

Install Rust using the pinned `rust-toolchain.toml`, Python, and Git LFS. Exact Python package versions remain TBD until the verification environment is selected. Install Python dependencies with `python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt`. Clone with LFS enabled so the two recorded datasets are populated.

Generate 200,000 pixel frames with seed 1907:

```sh
cargo run --release -p dodge-danger --example pixel_dump -- models/physics_events.json hnn/data/pixels.ndjson --frames 200000 --seed 1907
```

Train with seed 1907, export the checkpoint, and build the planner:

```sh
python hnn/train.py --train hnn/data/physics_train.ndjson --val hnn/data/physics_val.ndjson --out hnn/physics.pt --seed 1907
python hnn/export_physics.py hnn/physics.pt
cargo build --release -p dodge-danger
```

Evaluate the fixed DODGE-083 seed list (`1907, 2909, 3911, 4913, 5917, 6919, 7927, 8929, 9931, 10937, 11939, 12941`):

```sh
cargo run --release -p dodge-danger --example fidelity -- models/physics_events.json 12 120 1907
cargo run --release -p dodge-danger --example validate_field
python hnn/arrival_hnn.py --val hnn/data/physics_val.ndjson --model hnn/physics.pt
```

The fidelity example currently accepts a seed count and first seed, not an arbitrary seed list. The exact evaluation invocation and full pinned-seed coverage remain unverified. Play with the world model using `cargo run --release -p dodge-danger -- --help` and select the learned planner options shown by that command.

## Background

The PPO teacher checkpoint remains in the source project's `learning/artifacts/models/` and is deliberately excluded. The marimo studio remains outside this repository because it is a visualizer. Noise and smoother study notes are withheld and were not copied. Provenance for PPO code remains in `SOURCE-COMMIT-MAP.md`. Cartridge attribution and its CC BY-NC-SA 4.0 license note remain with `assets/dodge.p8`.

## HPC jobs

Submit the scripts in `scripts/` from the repository root. Each script accepts `SEED` as its first positional argument and uses repository-relative paths.
