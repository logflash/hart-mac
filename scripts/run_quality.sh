#!/bin/zsh
# Quality-evaluation queue: generate the fixed MJHQ subset per variant (priority order), then score.
# Usage: scripts/run_quality.sh [per_category]
set -u
cd "$(dirname "$0")/.."
PER=${1:-15}
# MJHQ-30K reference features (Inception, MPS) in parallel with generation
gen() { .venv/bin/python -m eval.generate "$@" 2>&1 | grep -v Warn | tail -2; }
gen --variant mlx_fp16 --per_category $PER
gen --variant mlx_fp16_fastvar --per_category $PER
gen --variant mlx_fp16 --per_category $PER --seed_offset 1000
gen --variant mlx_fp16_w4 --per_category $PER
gen --variant mlx_fp16_textw4 --per_category $PER
gen --variant mlx_fp16_sparse --per_category $PER
gen --variant mlx_fp16_trim --per_category 5
gen --variant mlx_fp16_w8 --per_category $PER
gen --variant mlx_bf16 --per_category $PER
gen --variant mlx_fp32 --per_category $PER
echo "generation done $(date)"
