#!/usr/bin/env bash
#SBATCH --job-name=dodge-p3-qwen9b
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:?submit from the repository root}"
SEED="${1:?usage: sbatch -A <account> scripts/train_generalist_9b.sbatch SEED [pixels|state_no_vel]}"
MODE="${2:-pixels}"
cd "$ROOT"

if [ -d ".venv-generalist" ]; then
  . .venv-generalist/bin/activate
elif [ -d ".venv" ]; then
  . .venv/bin/activate
fi

export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
export USE_HUB_KERNELS=NO

if [ "$MODE" = "pixels" ]; then
  OUT_DIR="generated/qwen35_9b_lora_pixels"
  BS=4
  GA=8
  EXTRA_FLAGS=()
  EVAL_BS=16
elif [ "$MODE" = "state_no_vel" ]; then
  OUT_DIR="generated/qwen35_9b_lora_state_no_vel"
  BS=16
  GA=2
  EXTRA_FLAGS=(--gradient-checkpointing)
  EVAL_BS=24
else
  echo "Unknown mode: $MODE (expected pixels or state_no_vel)" >&2
  exit 2
fi

mkdir -p "$OUT_DIR"

python -m generalist.train_lora \
  --model-id Qwen/Qwen3.5-9B \
  --input-mode "$MODE" \
  --train-dir generated/vlm_train_state_6k \
  --val-dir generated/vlm_val_state_6k \
  --out-dir "$OUT_DIR" \
  --splits splits.json \
  --seed "$SEED" \
  --epochs 3 \
  --batch-size "$BS" \
  --val-batch-size "$BS" \
  --grad-accum "$GA" \
  --lr 1.5e-4 \
  --weight-decay 0.01 \
  --warmup-ratio 0.05 \
  --lora-r 16 \
  --lora-alpha 32 \
  --lora-dropout 0.05 \
  --augment d4 \
  --class-weight sqrt_inv \
  --neutral-keep-ratio 0.18 \
  --data-frac 1.0 \
  --upscale 2 \
  --bf16 \
  --threads 8 \
  "${EXTRA_FLAGS[@]}"

python -m generalist.eval_offline \
  --mode qwen_lora \
  --model-id Qwen/Qwen3.5-9B \
  --input-mode "$MODE" \
  --adapter-dir "$OUT_DIR" \
  --data-dir generated/vlm_test_state \
  --splits splits.json \
  --split test \
  --confirm-final-test \
  --batch-size "$BS" \
  --bf16 \
  --out "$OUT_DIR/eval_offline_test.json"

python -m generalist.eval_gameplay \
  --policy qwen_lora \
  --model-id Qwen/Qwen3.5-9B \
  --input-mode "$MODE" \
  --adapter-dir "$OUT_DIR" \
  --splits splits.json \
  --split test \
  --confirm-final-test \
  --max-frames 0 \
  --eval-batch-size "$EVAL_BS" \
  --seed "$SEED" \
  --bf16 \
  --threads 8 \
  --out "$OUT_DIR/eval_gameplay_test_uncapped.json"
