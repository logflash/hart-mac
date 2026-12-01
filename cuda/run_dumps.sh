#!/bin/bash
# Reference dumps (4 validation prompts, as results/dumps/cpu_fp32): official upstream and official FastVAR, fp32 + fp16.
set -u
cd "$(dirname "$0")/.."
for args in "--precision fp32" "--precision fp16" "--precision fp32 --impl fastvar" "--precision fp16 --impl fastvar"; do
  echo "=== dump $args $(date +%T)"
  .venv-cuda/bin/python -m cuda.dump_cuda $args --n 4 2>&1 | grep -E '^\{|loaded|Error|error' || echo "FAILED: $args"
done
echo "dumps done $(date +%T)"
