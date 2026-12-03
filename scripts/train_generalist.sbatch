#!/usr/bin/env bash
#SBATCH --job-name=dodge-p3-qwen-lora
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:?submit from the repository root}"
SEED="${1:?usage: sbatch -A <account> scripts/train_generalist.sbatch SEED [DATA_FRAC]}"
DATA_FRAC="${2:-1.0}"
cd "$ROOT"

if [ -d ".venv" ]; then
  . .venv/bin/activate
fi

export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
OUT_DIR="generated/qwen35_lora_f${DATA_FRAC}"
python -m generalist.train_lora \
  --model-id Qwen/Qwen3.5-0.8B \
  --train-dir generated/vlm_train \
  --val-dir generated/vlm_val \
  --out-dir "$OUT_DIR" \
  --splits splits.json \
  --seed "$SEED" \
  --epochs 5 \
  --batch-size 4 \
  --grad-accum 8 \
  --lr 2e-4 \
  --weight-decay 0.01 \
  --warmup-ratio 0.05 \
  --lora-r 16 \
  --lora-alpha 32 \
  --lora-dropout 0.05 \
  --augment d4 \
  --class-weight sqrt_inv \
  --patience 2 \
  --data-frac "$DATA_FRAC" \
  --upscale 2 \
  --zero-shot-eval \
  --bf16 \
  --threads 4
