#!/usr/bin/env bash
#SBATCH --job-name=dodge-08b-v2-s3-ppo
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
set -euo pipefail

ROOT="${SLURM_SUBMIT_DIR:?submit from the repository root}"
SEED="${1:-1907}"
INIT_ADAPTER="${2:-generated/qwen35_0.8b_v2_stage2_dagger}"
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

OUT_DIR="generated/qwen35_0.8b_v2_stage3_ppo"
mkdir -p "$OUT_DIR"

python -m generalist.train_ppo \
  --model-id Qwen/Qwen3.5-0.8B \
  --init-adapter "$INIT_ADAPTER" \
  --out-dir "$OUT_DIR" \
  --splits splits.json \
  --seed "$SEED" \
  --updates 50 \
  --value-warmup-updates 2 \
  --num-envs 32 \
  --steps-per-env 128 \
  --train-difficulties "3:3:3:2:1" \
  --train-max-frames 3000 \
  --alive-reward 0.02 \
  --death-penalty 5.0 \
  --gamma 0.99 \
  --gae-lambda 0.95 \
  --ppo-epochs 2 \
  --minibatch-size 16 \
  --grad-accum 2 \
  --ref-batch-size 32 \
  --clip-eps 0.2 \
  --kl-coef 0.05 \
  --vf-coef 0.5 \
  --ent-coef 0.01 \
  --lr 3e-5 \
  --value-lr 3e-4 \
  --weight-decay 0.01 \
  --eval-every 5 \
  --val-live-difficulties 3 \
  --val-live-max-frames 2500 \
  --val-live-batch-size 16 \
  --max-runtime-sec 13200 \
  --resume \
  --bf16 \
  --threads 8
