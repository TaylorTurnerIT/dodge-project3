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
STAGE1_DIR="generated/qwen35_lora_6k"
STAGE2_DIR="generated/qwen35_lora_v2"

# Stage 1: 3 epochs across full 0..6000 frame speed envelope with neutral subsampling (0.30).
python -m generalist.train_lora \
  --model-id Qwen/Qwen3.5-0.8B \
  --train-dir generated/vlm_train_6k \
  --val-dir generated/vlm_val_6k \
  --max-val-samples 2400 \
  --out-dir "$STAGE1_DIR" \
  --splits splits.json \
  --seed "$SEED" \
  --epochs 3 \
  --batch-size 8 \
  --val-batch-size 16 \
  --grad-accum 4 \
  --lr 2e-4 \
  --weight-decay 0.01 \
  --warmup-ratio 0.05 \
  --lora-r 16 \
  --lora-alpha 32 \
  --lora-dropout 0.05 \
  --augment d4 \
  --class-weight sqrt_inv \
  --neutral-keep-ratio 0.30 \
  --patience 2 \
  --data-frac 0.25 \
  --upscale 2 \
  --bf16 \
  --threads 4

# Stage 2: 3 resumed epochs focusing further on active-dodge scenes (neutral ratio 0.15).
python -m generalist.train_lora \
  --model-id Qwen/Qwen3.5-0.8B \
  --resume-adapter "$STAGE1_DIR" \
  --train-dir generated/vlm_train_6k \
  --val-dir generated/vlm_val_6k \
  --max-val-samples 1200 \
  --out-dir "$STAGE2_DIR" \
  --splits splits.json \
  --seed "$((SEED + 1))" \
  --epochs 3 \
  --batch-size 8 \
  --val-batch-size 16 \
  --grad-accum 4 \
  --lr 1.5e-4 \
  --weight-decay 0.01 \
  --warmup-ratio 0.05 \
  --augment d4 \
  --class-weight sqrt_inv \
  --neutral-keep-ratio 0.15 \
  --patience 2 \
  --data-frac 0.35 \
  --upscale 2 \
  --bf16 \
  --threads 4
