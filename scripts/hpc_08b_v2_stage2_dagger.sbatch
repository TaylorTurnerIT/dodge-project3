#!/usr/bin/env bash
#SBATCH --job-name=dodge-08b-v2-s2-dagger
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
set -euo pipefail

ROOT="${SLURM_SUBMIT_DIR:?submit from the repository root}"
SEED="${1:-1907}"
INIT_ADAPTER="${2:-generated/qwen35_0.8b_v2_stage1_bc}"
cd "$ROOT"

if [ -d ".venv-generalist" ]; then
  . .venv-generalist/bin/activate
elif [ -d ".venv" ]; then
  . .venv/bin/activate
fi

export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
export USE_HUB_KERNELS=NO

if [ ! -x target/release/examples/vlm_bridge ]; then
  cargo build --release -p dodge-danger --example vlm_bridge -j 8
fi

OUT_DIR="generated/qwen35_0.8b_v2_stage2_dagger"
mkdir -p "$OUT_DIR"

python -m generalist.train_dagger \
  --model-id Qwen/Qwen3.5-0.8B \
  --init-adapter "$INIT_ADAPTER" \
  --bc-dir generated/vlm_train_d3_dense \
  --out-dir "$OUT_DIR" \
  --splits splits.json \
  --seed "$SEED" \
  --rounds 5 \
  --episodes-per-round 40 \
  --round-difficulties "3,3,3,3:3:3:2:1,3:3:3:2:1" \
  --beta-schedule "0.20,0.10,0.0,0.0,0.0" \
  --rollout-batch-size 32 \
  --rollout-max-frames 2500 \
  --sample-stride 6 \
  --death-window 60 \
  --max-buffer-samples 60000 \
  --bc-mix-ratio 0.35 \
  --epochs-per-round 2 \
  --batch-size 16 \
  --grad-accum 2 \
  --lr 1e-4 \
  --min-lr 2e-5 \
  --weight-decay 0.01 \
  --cost-kl-weight 0.5 \
  --cost-temp 5.0 \
  --val-live-difficulties 3 \
  --val-live-max-frames 2000 \
  --val-live-batch-size 16 \
  --max-runtime-sec 13200 \
  --resume \
  --bf16 \
  --threads 8
