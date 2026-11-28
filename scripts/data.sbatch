#!/usr/bin/env bash
#SBATCH --job-name=dodge-p3-data
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SEED="${1:?usage: sbatch scripts/data.sbatch SEED}"
cd "$ROOT"
cargo run --release -p dodge-danger --example pixel_dump -- models/physics_events.json hnn/data/pixels.ndjson --frames 200000 --seed "$SEED"
