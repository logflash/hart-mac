#!/bin/zsh
# One-command benchmark for any team MacBook (Apple Silicon). Results: results/machines/<host>_<chip>.jsonl
# Usage: scripts/run_team_bench.sh [runs]          (plug in, close other apps, Low Power Mode off)
# Prerequisites: README quick start (both venvs, scripts/download.py, mlx_hart.convert).
set -u
cd "$(dirname "$0")/.."
RUNS=${1:-6}
MEM_GB=$(( $(sysctl -n hw.memsize) / 1073741824 ))
CHIP=$(sysctl -n machdep.cpu.brand_string | tr ' ' '_')
OUT="results/machines/$(hostname -s)_${CHIP}.jsonl"
mkdir -p results/machines
echo "machine: $CHIP, ${MEM_GB} GB -> $OUT"
# MLX keeps freed buffers; cap the cache everywhere so 16/24 GB machines do not swap (latency unaffected, measured)
CL=2
MLX=(mlx_fp16 mlx_fp16_fastvar mlx_fast_lowmem mlx_fast_lowmem_textw4 mlx_best)
(( MEM_GB < 32 )) && MLX=(mlx_fast_lowmem_textw4 mlx_best mlx_fast_lowmem mlx_fp16 mlx_fp16_fastvar)   # low-memory configs first
for v in $MLX; do
  sleep 20
  .venv/bin/python -m bench.bench --variant $v --runs $RUNS --warmup 1 --cache_limit_gb $CL --out $OUT 2>&1 | grep '^{' \
    || echo "{\"variant\": \"$v\", \"error\": true}"
done
# upstream PyTorch on MPS: fp32 weights need ~22 GB; on < 32 GB machines run the fp16-weight variants only
MPS=("" "--half --fastvar")
(( MEM_GB < 32 )) && MPS=("--half" "--half --fastvar")
for f in "${MPS[@]}"; do   # quoted: zsh drops the empty (baseline) element otherwise
  sleep 20
  .venv-ref/bin/python -m bench.bench_torch --device mps --autocast fp16 ${=f} --runs $(( RUNS / 2 + 1 )) --warmup 1 \
    --out $OUT 2>&1 | grep '^{' || echo "{\"variant\": \"torch $f\", \"error\": true}"
done
echo "done: $OUT"
