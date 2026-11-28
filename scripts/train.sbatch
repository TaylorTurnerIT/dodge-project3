#!/usr/bin/env bash
#SBATCH --job-name=dodge-p3-train
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:?submit from the repository root}"
SEED="${1:?usage: sbatch scripts/train.sbatch SEED}"
cd "$ROOT"
mkdir -p generated
python hnn/physics.py --train hnn/data/physics_train.ndjson --val hnn/data/physics_val.ndjson --out generated/physics.pt --seed "$SEED"
