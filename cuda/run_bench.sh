#!/bin/bash
# Latency / GPU-memory matrix on this machine (appends to results/cuda/bench.jsonl). Usage: cuda/run_bench.sh [runs] [warmup] [resident|offload|all]
# On the 8 GB RTX 4070 Laptop GPU no configuration fits with the text encoder resident next to HART (recorded as OOM);
# --offload-text keeps the text encoder's weights in pinned host memory and copies them in per prompt (text_load).
set -u
cd "$(dirname "$0")/.."
RUNS=${1:-10}; WARM=${2:-2}; WHICH=${3:-all}
B() { sleep 30; echo "=== bench $* $(date +%T) $(nvidia-smi --query-gpu=temperature.gpu,clocks.sm --format=csv,noheader)";
      .venv-cuda/bin/python -m cuda.bench_cuda "$@" --runs $RUNS --warmup $WARM 2>&1 | grep '^{' || echo "FAILED: $*"; }
if [[ $WHICH != offload ]]; then   # everything resident, as upstream sample.py does
  B --impl upstream   --precision fp16_half
  B --impl fastvar    --precision fp16_half
  B --impl upstream   --precision fp16_half --attn flash
  B --impl macfastvar --precision fp16_half
  B --impl upstream   --precision fp16              # upstream sample.py precision (fp32 weights + autocast)
  B --impl upstream   --precision fp32
fi
if [[ $WHICH != resident ]]; then
  B --impl upstream   --precision fp16_half --offload-text                # standard HART (official code, PyTorch SDPA)
  B --impl fastvar    --precision fp16_half --offload-text                # HART + FastVAR (official fork, flash-attn 2)
  B --impl upstream   --precision fp16_half --attn flash --offload-text   # standard HART, same attention as FastVAR
  B --impl macfastvar --precision fp16_half --offload-text                # Mac FastVAR re-implementation on CUDA
  B --impl upstream   --precision fp16 --offload-text                     # sample.py precision, text offloaded
fi
echo "bench done $(date +%T)"
