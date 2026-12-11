#!/usr/bin/env bash
#SBATCH --job-name=dodge-08b-v2-s1-bc
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
set -euo pipefail

ROOT="${SLURM_SUBMIT_DIR:?submit from the repository root}"
SEED="${1:-1907}"
cd "$ROOT"

if [ -d ".venv-generalist" ]; then
  . .venv-generalist/bin/activate
elif [ -d ".venv" ]; then
  . .venv/bin/activate
fi

export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
export USE_HUB_KERNELS=NO

if [ ! -x target/release/examples/vlm_dataset ] || [ ! -x target/release/examples/vlm_bridge ]; then
  cargo build --release -p dodge-danger --example vlm_dataset --example vlm_bridge -j 8
fi

TRAIN_SEEDS="$(python -c 'import json; print(",".join(map(str, json.load(open("splits.json"))["shared_train_seeds"])))')"
VAL_SEEDS="$(python -c 'import json; print(",".join(map(str, json.load(open("splits.json"))["shared_val_seeds"])))')"

TRAIN_DIR="generated/vlm_train_d3_dense"
VAL_DIR="generated/vlm_val_d3_dense"
OUT_DIR="generated/qwen35_0.8b_v2_stage1_bc"

if [ ! -f "$TRAIN_DIR/manifest.json" ]; then
  target/release/examples/vlm_dataset "$TRAIN_DIR" \
    --seeds "$TRAIN_SEEDS" \
    --difficulties 3 \
    --frames-per-game 6000 \
    --dense-opening-frames 600 \
    --dense-opening-stride 2 \
    --sample-stride 12 \
    --frame-gap 2 \
    --teacher exact \
    --patterns \
    --include-costs
fi

if [ ! -f "$VAL_DIR/manifest.json" ]; then
  target/release/examples/vlm_dataset "$VAL_DIR" \
    --seeds "$VAL_SEEDS" \
    --difficulties 3 \
    --frames-per-game 2000 \
    --dense-opening-frames 600 \
    --dense-opening-stride 4 \
    --sample-stride 16 \
    --frame-gap 2 \
    --teacher exact \
    --patterns \
    --include-costs
fi

mkdir -p "$OUT_DIR"
RESUME_ARGS=()
if [ -f "$OUT_DIR/last_train_state.pt" ] && [ -d "$OUT_DIR/last_adapter" ]; then
  RESUME_ARGS=(--resume-checkpoint "$OUT_DIR/last_train_state.pt")
fi

python -m generalist.train_lora \
  --model-id Qwen/Qwen3.5-0.8B \
  --input-mode pixels \
  --lora-preset full_multimodal \
  --train-dir "$TRAIN_DIR" \
  --val-dir "$VAL_DIR" \
  --out-dir "$OUT_DIR" \
  --splits splits.json \
  --seed "$SEED" \
  --epochs 5 \
  --batch-size 16 \
  --val-batch-size 16 \
  --grad-accum 2 \
  --lr 2e-4 \
  --weight-decay 0.01 \
  --warmup-ratio 0.05 \
  --lora-r 16 \
  --lora-alpha 32 \
  --lora-dropout 0.05 \
  --augment d4 \
  --neutral-to-active-ratio 1.5 \
  --cost-kl-weight 0.5 \
  --cost-temp 5.0 \
  --upscale 3 \
  --patience 3 \
  --val-live-difficulties 3 \
  --val-live-max-frames 1500 \
  --val-live-batch-size 16 \
  --max-runtime-sec 13200 \
  --bf16 \
  --threads 8 \
  "${RESUME_ARGS[@]}"
