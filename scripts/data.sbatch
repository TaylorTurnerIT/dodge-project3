#!/usr/bin/env bash
#SBATCH --job-name=dodge-p3-data
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:?submit from the repository root}"
SEED="${1:?usage: sbatch -A <account> scripts/data.sbatch SEED}"
cd "$ROOT"

if [ -d ".venv" ]; then
  . .venv/bin/activate
fi

cargo build --release -p dodge-danger --bin dodge-danger --example pixel_dump --example vlm_dataset --example vlm_bridge

TRAIN_SEEDS="$(python -c 'import json; print(",".join(map(str, json.load(open("splits.json"))["shared_train_seeds"])))')"
VAL_SEEDS="$(python -c 'import json; print(",".join(map(str, json.load(open("splits.json"))["shared_val_seeds"])))')"
TEST_SEEDS="$(python -c 'import json; print(",".join(map(str, json.load(open("splits.json"))["shared_test_seeds"])))')"

rm -rf generated/pixels generated/vlm_train_6k generated/vlm_val_6k generated/vlm_test
target/release/examples/pixel_dump models/specialist_hnn_events.json generated/pixels --frames 200000 --seed "$SEED"

target/release/examples/vlm_dataset generated/vlm_train_6k \
  --seeds "$TRAIN_SEEDS" --difficulties 1,2,3 --frames-per-game 6000 \
  --sample-stride 24 --frame-gap 2 --teacher exact \
  --physics-model models/specialist_tier1_events.json --patterns

target/release/examples/vlm_dataset generated/vlm_val_6k \
  --seeds "$VAL_SEEDS" --difficulties 1,2,3 --frames-per-game 6000 \
  --sample-stride 40 --frame-gap 2 --teacher exact \
  --physics-model models/specialist_tier1_events.json --patterns

target/release/examples/vlm_dataset generated/vlm_test \
  --seeds "$TEST_SEEDS" --difficulties 1,2,3 --frames-per-game 600 \
  --sample-stride 4 --frame-gap 2 --teacher exact \
  --physics-model models/specialist_tier1_events.json --patterns
