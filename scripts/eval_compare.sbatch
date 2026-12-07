#!/usr/bin/env bash
#SBATCH --job-name=dodge-p3-compare
#SBATCH --time=08:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:?submit from the repository root}"
SEED="${1:?usage: sbatch -A <account> scripts/eval_compare.sbatch SEED [ADAPTER_DIR]}"
ADAPTER_DIR="${2:-generated/qwen35_lora_v2}"
cd "$ROOT"

if [ -d ".venv" ]; then
  . .venv/bin/activate
fi

export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
mkdir -p docs/evidence docs/figures

# Final once-only test set evaluation across specialist, generalist, and baselines.
python -m generalist.eval_offline \
  --mode hnn_recorded --data-dir generated/vlm_test --splits splits.json --split test \
  --confirm-final-test --out docs/evidence/specialist_tier1_offline_agreement.json

python -m generalist.eval_offline \
  --mode qwen_zeroshot --model-id Qwen/Qwen3.5-0.8B --data-dir generated/vlm_test \
  --splits splits.json --split test --confirm-final-test --bf16 \
  --out docs/evidence/generalist_zeroshot_offline.json

python -m generalist.eval_offline \
  --mode qwen_lora --model-id Qwen/Qwen3.5-0.8B --adapter-dir "$ADAPTER_DIR" \
  --data-dir generated/vlm_test --splits splits.json --split test --confirm-final-test --bf16 \
  --out docs/evidence/generalist_lora_offline.json

python -m generalist.eval_gameplay \
  --policy hnn --splits splits.json --split test --confirm-final-test \
  --physics-model models/specialist_tier1_events.json --max-frames 0 --seed "$SEED" --threads 4 \
  --out docs/evidence/specialist_tier1_test_uncapped.json

python -m generalist.eval_gameplay \
  --policy hnn --splits splits.json --split test --confirm-final-test \
  --physics-model models/specialist_tier2_ga_v2.json --max-frames 0 --seed "$SEED" --threads 4 \
  --out docs/evidence/specialist_tier2_ga_v2_test_uncapped.json

python -m generalist.eval_gameplay \
  --policy hnn --splits splits.json --split test --confirm-final-test \
  --physics-model models/specialist_tier2_deepsets_v2.json --max-frames 0 --seed "$SEED" --threads 4 \
  --out docs/evidence/specialist_tier2_deepsets_v2_test_uncapped.json

python -m generalist.eval_gameplay \
  --policy exact --splits splits.json --split test --confirm-final-test \
  --max-frames 0 --seed "$SEED" --threads 4 --out docs/evidence/exact_lookahead_test_uncapped.json

python -m generalist.eval_gameplay \
  --policy lookahead --splits splits.json --split test --confirm-final-test \
  --max-frames 0 --seed "$SEED" --threads 4 --out docs/evidence/lookahead_heatgoal_test_uncapped.json

python -m generalist.eval_gameplay \
  --policy random --splits splits.json --split test --confirm-final-test \
  --max-frames 0 --seed "$SEED" --threads 4 --out docs/evidence/random_test_uncapped.json

python -m generalist.eval_gameplay \
  --policy qwen_zeroshot --model-id Qwen/Qwen3.5-0.8B --splits splits.json --split test \
  --confirm-final-test --max-frames 0 --seed "$SEED" --bf16 --threads 4 \
  --out docs/evidence/generalist_zeroshot_gameplay.json

python -m generalist.eval_gameplay \
  --policy qwen_lora --model-id Qwen/Qwen3.5-0.8B --adapter-dir "$ADAPTER_DIR" \
  --splits splits.json --split test --confirm-final-test --max-frames 0 --seed "$SEED" --bf16 --threads 4 \
  --out docs/evidence/generalist_lora_gameplay.json

python -m generalist.plot_comparison \
  --hnn-gameplay docs/evidence/specialist_tier1_test_uncapped.json \
  --arm-a-gameplay docs/evidence/specialist_tier2_ga_v2_test_uncapped.json \
  --arm-b-gameplay docs/evidence/specialist_tier2_deepsets_v2_test_uncapped.json \
  --exact-gameplay docs/evidence/exact_lookahead_test_uncapped.json \
  --lookahead-gameplay docs/evidence/lookahead_heatgoal_test_uncapped.json \
  --random-gameplay docs/evidence/random_test_uncapped.json \
  --qwen-zs-gameplay docs/evidence/generalist_zeroshot_gameplay.json \
  --qwen-lora-gameplay docs/evidence/generalist_lora_gameplay.json \
  --out docs/figures/comparison_test_survival.png
