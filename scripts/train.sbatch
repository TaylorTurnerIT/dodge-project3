#!/usr/bin/env bash
#SBATCH --job-name=dodge-p3-train
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SEED="${1:?usage: sbatch scripts/train.sbatch SEED}"
cd "$ROOT"
python hnn/train.py --train hnn/data/physics_train.ndjson --val hnn/data/physics_val.ndjson --out hnn/physics.pt --seed "$SEED"
