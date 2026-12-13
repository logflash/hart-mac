#!/bin/bash
# MJHQ-30K quality subset (150 prompts) per CUDA variant, then the Mac metrics (separate env: torch 2.15 + clean-fid
# 0.1.35 + open-clip 4.2.2, as .venv-ref on the Mac). Usage: cuda/run_quality.sh [per_category]
set -u
cd "$(dirname "$0")/.."
PER=${1:-15}
G() { echo "=== generate $* $(date +%T)"; .venv-cuda/bin/python -m cuda.generate_cuda "$@" --per_category $PER 2>&1 | grep -E 'img|nothing|Error' | tail -2; }
G --impl upstream --precision fp16_half
G --impl fastvar  --precision fp16_half
G --impl upstream --precision fp16_half --attn flash
echo "=== scoring $(date +%T)"
.venv-cuda-eval/bin/python -m cuda.score_cuda drift 2>&1 | grep -E '^(mlx|torch)|Error|Traceback'
.venv-cuda-eval/bin/python -m cuda.score_cuda score results/cuda/images/cuda_fp16_half results/cuda/images/cuda_fp16_half_fastvar results/cuda/images/cuda_fp16_half_flash 2>&1 | grep -E '^\{|Error|Traceback'
.venv-cuda-eval/bin/python -m cuda.score_cuda stats 2>&1 | grep -E '^cuda|Error|Traceback'
echo "quality done $(date +%T)"
