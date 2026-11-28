#!/usr/bin/env bash
#SBATCH --job-name=dodge-p3-eval
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:?submit from the repository root}"
SEED="${1:?usage: sbatch scripts/evaluate.sbatch SEED}"
cd "$ROOT"
cargo run --release -p dodge-danger --example fidelity -- models/physics_events.json 1 120 "$SEED"
cargo run --release -p dodge-danger --example validate_field
python hnn/arrival_hnn.py --val hnn/data/physics_val.ndjson --model generated/physics.pt
