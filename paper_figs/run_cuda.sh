#!/bin/bash
# HART paper Figures 11-12 prompts on the NVIDIA GPU: official HART, then official HART + FastVAR, then the figure.
set -u
cd "$(dirname "$0")/.."
mkdir -p results/paper_figs/logs
for impl in upstream fastvar; do
  sleep 20
  echo "=== $impl $(date +%T) $(nvidia-smi --query-gpu=temperature.gpu,clocks.sm --format=csv,noheader)"
  .venv-cuda/bin/python -m paper_figs.generate_cuda --impl $impl 2>&1 | grep -E '^\{|Error|Traceback' || echo "FAILED: $impl"
done
echo "paper figs done $(date +%T)"
