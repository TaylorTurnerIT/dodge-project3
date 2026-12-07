#!/usr/bin/env bash
#SBATCH --job-name=dodge-p3-eval
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:?submit from the repository root}"
SEED="${1:?usage: sbatch -A <account> scripts/evaluate.sbatch SEED}"
cd "$ROOT"

if [ -d ".venv" ]; then
  . .venv/bin/activate
fi

mkdir -p generated
cargo build --release -p dodge-danger --bin dodge-danger --example fidelity --example validate_field
target/release/examples/fidelity models/specialist_hnn_events.json 1 120 "$SEED" > generated/fidelity_seed.jsonl
python hnn/fidelity.py generated/fidelity_seed.jsonl --json-out generated/fidelity_seed.json
target/release/examples/validate_field
python hnn/arrival_hnn.py --val hnn/data/physics_val.ndjson --model models/specialist_hnn.pt --threads 4
