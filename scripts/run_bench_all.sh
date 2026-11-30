#!/bin/zsh
# Full latency/memory benchmark matrix on this machine (results appended to results/bench.jsonl).
# Usage: scripts/run_bench_all.sh [runs] [warmup]
set -u
cd "$(dirname "$0")/.."
RUNS=${1:-10}
WARM=${2:-2}
VARIANTS=(mlx_fp32 mlx_fp16 mlx_fp16_textfp32 mlx_bf16 mlx_fp16_nosync mlx_fp16_prealloc
          mlx_fp16_compile mlx_fp16_trim mlx_fp16_w8 mlx_fp16_w4 mlx_fp16_textw4 mlx_fp16_fastvar)
for v in $VARIANTS; do
  # wait for a nominal thermal state before each configuration
  sleep 20
  .venv/bin/python -m bench.bench --variant $v --runs $RUNS --warmup $WARM 2>&1 | grep '^{' || echo "{\"variant\": \"$v\", \"error\": true}"
done
sleep 20
.venv-ref/bin/python -m bench.bench_torch --device mps --autocast fp16 --runs $((RUNS / 2)) --warmup 1 2>&1 | grep '^{' || echo '{"variant": "torch_mps_fp16", "error": true}'
sleep 20
.venv-ref/bin/python -m bench.bench_torch --device mps --autocast none --runs $((RUNS / 2)) --warmup 1 2>&1 | grep '^{' || echo '{"variant": "torch_mps_none", "error": true}'
sleep 20
.venv-ref/bin/python -m bench.bench_torch --device cpu --autocast none --runs 2 --warmup 0 2>&1 | grep '^{' || echo '{"variant": "torch_cpu_none", "error": true}'
