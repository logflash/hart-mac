#!/bin/bash
# Unmodified mlx_hart/validate.py on Linux (MLX CPU backend) against the CUDA fp32 references
# (outputs: results/cuda/mlx_cpu/parity_*.json). The Linux mlx-cpu wheel links the single-threaded *reference* netlib
# BLAS (~100x slower fp32 GEMM than Accelerate on the Mac); if an MKL runtime is available it is preloaded instead
# (fp32 GEMM accuracy unchanged: 2.5e-7 relative vs. float64). Set MKL_RT to point at libmkl_rt.so.2 if needed.
set -u
cd "$(dirname "$0")/.."
MKL_RT=${MKL_RT:-$HOME/anaconda3/lib/libmkl_rt.so.2}
if [[ -f $MKL_RT ]]; then
  export LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libstdc++.so.6 $MKL_RT" MKL_NUM_THREADS=${MKL_NUM_THREADS:-16}
  echo "BLAS: $MKL_RT ($MKL_NUM_THREADS threads)"
fi
# fp32 MLX on CPU needs ~18 GB of host RAM (weights 9.4 GB + KV 5.75 GB + intermediates): run it alone
avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
if (( avail < 20 )); then echo "only ${avail} GB RAM available; need ~20 GB free (stop other jobs first)"; exit 1; fi
V() { echo "=== mlx validate $* $(date +%T)"; .venv-mlx-cpu/bin/python -m cuda.mlx_validate_linux "$@" 2>&1 | grep -E '^\{|Error|Traceback' || echo "FAILED: $*"; }
V --ref results/dumps/cuda_fp32 --dtype float32 --strict
V --ref results/dumps/cuda_fp32_fastvar --dtype float32 --fastvar --strict
echo "mlx validate done $(date +%T)"
