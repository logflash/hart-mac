#!/bin/bash
# Teacher-forced cross-checks (results/cuda/crosscheck/*.json). See cuda/README.md for what each one answers.
set -u
cd "$(dirname "$0")/.."
X() { echo "=== crosscheck $* $(date +%T)"; .venv-cuda/bin/python -m cuda.crosscheck "$@" 2>&1 | grep -E '^\{|^wrote|Error' || echo "FAILED: $*"; }
# 0. forcing machinery: official CUDA fp32 forced from its own dump must be bit-identical
X --ref results/dumps/cuda_fp32 --impl upstream --precision fp32 --skip-text
# 1. Mac CPU reference (what the MLX port was validated against) vs official CUDA, fp32
X --ref results/dumps/cpu_fp32 --impl upstream --precision fp32
X --ref results/dumps/cpu_fp32 --impl upstream --precision fp32 --strict --skip-text
# 2. Mac FastVAR re-implementation (reference/mps_opts.py; produced cpu_fp32_fastvar) vs official FastVAR
X --ref results/dumps/cpu_fp32_fastvar --impl fastvar --precision fp32 --skip-text
X --ref results/dumps/cpu_fp32_fastvar --impl fastvar --precision fp32 --strict --skip-text
X --ref results/dumps/cuda_fp32_fastvar --impl macfastvar --precision fp32 --skip-text
X --ref results/dumps/cuda_fp32_fastvar --impl macfastvar --precision fp32 --strict --skip-text
# 3. fp16 error budgets of the official code under identical draws (context for MLX/MPS fp16 parity)
X --ref results/dumps/cuda_fp32 --impl upstream --precision fp16
X --ref results/dumps/cuda_fp32 --impl upstream --precision fp16 --strict --skip-text
X --ref results/dumps/cuda_fp32 --impl upstream --precision fp16_half
X --ref results/dumps/cuda_fp32 --impl upstream --precision fp16_half --strict --skip-text
X --ref results/dumps/cuda_fp32_fastvar --impl fastvar --precision fp16 --strict --skip-text
# 4. the Mac PyTorch path (upstream + runtime shim) on CPU vs the official CUDA fp32 reference (1 prompt)
X --ref results/dumps/cuda_fp32 --impl upstream --precision fp32 --device cpu --strict --n 1
echo "crosscheck done $(date +%T)"
