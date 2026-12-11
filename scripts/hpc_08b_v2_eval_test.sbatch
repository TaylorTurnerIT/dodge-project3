#!/usr/bin/env bash
#SBATCH --job-name=dodge-08b-v2-eval
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
set -euo pipefail

ROOT="${SLURM_SUBMIT_DIR:?submit from the repository root}"
ADAPTER_DIR="${1:?usage: sbatch -A <account> scripts/hpc_08b_v2_eval_test.sbatch ADAPTER_DIR [SEED]}"
SEED="${2:-1907}"
cd "$ROOT"

if [ -d ".venv-generalist" ]; then
  . .venv-generalist/bin/activate
elif [ -d ".venv" ]; then
  . .venv/bin/activate
fi

export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
export USE_HUB_KERNELS=NO

if [ ! -x target/release/examples/vlm_bridge ] || [ ! -x target/release/examples/vlm_dataset ]; then
  cargo build --release -p dodge-danger --example vlm_bridge --example vlm_dataset -j 8
fi

TEST_DIR="generated/vlm_test_state"
if [ ! -f "$TEST_DIR/manifest.json" ]; then
  TEST_SEEDS="$(python -c 'import json; print(",".join(map(str, json.load(open("splits.json"))["shared_test_seeds"])))')"
  target/release/examples/vlm_dataset "$TEST_DIR" \
    --seeds "$TEST_SEEDS" \
    --difficulties 1,2,3 \
    --frames-per-game 600 \
    --sample-stride 4 \
    --frame-gap 2 \
    --teacher exact \
    --physics-model models/specialist_tier1_events.json \
    --include-state \
    --patterns
fi

# 1. Held-out offline agreement (auto-reads upscale and validates input_mode from decision_meta.json)
python -m generalist.eval_offline \
  --mode qwen_lora \
  --model-id Qwen/Qwen3.5-0.8B \
  --input-mode pixels \
  --adapter-dir "$ADAPTER_DIR" \
  --data-dir "$TEST_DIR" \
  --splits splits.json \
  --split test \
  --confirm-final-test \
  --batch-size 16 \
  --bf16 \
  --threads 8 \
  --out "$ADAPTER_DIR/eval_offline_test.json"

# 2. Held-out uncapped 48-game live survival (D1, D2, D3)
python -m generalist.eval_gameplay \
  --policy qwen_lora \
  --model-id Qwen/Qwen3.5-0.8B \
  --input-mode pixels \
  --adapter-dir "$ADAPTER_DIR" \
  --splits splits.json \
  --split test \
  --confirm-final-test \
  --max-frames 0 \
  --eval-batch-size 16 \
  --seed "$SEED" \
  --bf16 \
  --threads 8 \
  --out "$ADAPTER_DIR/eval_gameplay_test_uncapped.json"

# 3. Single-stream batch-1 A100 decision latency check on 1 game (capped at 300 frames)
python -m generalist.eval_gameplay \
  --policy qwen_lora \
  --model-id Qwen/Qwen3.5-0.8B \
  --input-mode pixels \
  --adapter-dir "$ADAPTER_DIR" \
  --splits splits.json \
  --split val \
  --max-frames 300 \
  --eval-batch-size 1 \
  --seed "$SEED" \
  --bf16 \
  --threads 8 \
  --out "$ADAPTER_DIR/eval_latency_b1_val.json"
