#!/usr/bin/env bash
#SBATCH --job-name=dodge-p3-train
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:?submit from the repository root}"
SEED="${1:?usage: sbatch -A <account> scripts/train.sbatch SEED}"
cd "$ROOT"

if [ -d ".venv" ]; then
  . .venv/bin/activate
fi

mkdir -p generated docs/figures
python hnn/physics.py \
  --train hnn/data/physics_train.ndjson \
  --val hnn/data/physics_val.ndjson \
  --out generated/specialist_hnn.pt \
  --seed "$SEED" \
  --epochs 40 \
  --augment d4 \
  --weight-decay 1e-4 \
  --warmup-epochs 3 \
  --patience 10 \
  --threads 4 \
  --history-out generated/hnn_history.json \
  --plot-out generated/hnn_training_curves.png

python hnn/export_physics.py generated/specialist_hnn.pt generated/specialist_hnn.json
python hnn/build_full_model.py \
  --physics-pt generated/specialist_hnn.pt \
  --out generated/specialist_hnn_events.json \
  --seed "$SEED" \
  --threads 4
