#!/bin/bash
# Strict teacher-forced validation of the Mac implementations against the official CUDA references
# (results/dumps/cuda_*): the MLX port on the Apple GPU (unmodified mlx_hart/validate.py) and upstream PyTorch on MPS
# (cuda/crosscheck.py --device mps, through the existing runtime shim), each with and without FastVAR, fp32 and fp16.
# Run from the Mac project root after installing the transfer package:
#   cuda/mac_validation.sh            # all eight checks, then cuda/summarize_mac.py
#   cuda/mac_validation.sh mlx        # MLX only  (.venv)
#   cuda/mac_validation.sh mps        # MPS only  (.venv-ref)
# Outputs: results/parity_cuda_*_mlx_*_strict.json (MLX), results/cuda/crosscheck/cuda_*__mps_*_strict.json (MPS),
# results/cuda/APPLE_VALIDATION.md and report/cuda/generated/apple_validation_table.tex. Nothing existing is overwritten
# (all output names are new; mlx_hart/validate.py also writes mlx_<dtype>_<seed>.png into each dump folder).
set -u
cd "$(dirname "$0")/.."
WHICH=${1:-all}
for d in cuda_fp32 cuda_fp16 cuda_fp32_fastvar cuda_fp16_fastvar; do
  for s in 000 001 002 003; do
    [ -f "results/dumps/$d/$s.npz" ] || { echo "missing results/dumps/$d/$s.npz (install the transfer package first)"; exit 1; }
  done
done
mkdir -p results/cuda/logs
LOG=results/cuda/logs/mac_validation.log
run() {
  echo "=== $* $(date +%T)" | tee -a "$LOG"
  "$@" >> "$LOG" 2>&1 && grep -E '^\{' "$LOG" | tail -4 || echo "FAILED (see $LOG): $*" | tee -a "$LOG"
}
if [ "$WHICH" != mps ]; then
  run .venv/bin/python -m mlx_hart.validate --ref results/dumps/cuda_fp32 --dtype float32 --strict
  run .venv/bin/python -m mlx_hart.validate --ref results/dumps/cuda_fp16 --dtype float16 --strict
  run .venv/bin/python -m mlx_hart.validate --ref results/dumps/cuda_fp32_fastvar --dtype float32 --fastvar --strict
  run .venv/bin/python -m mlx_hart.validate --ref results/dumps/cuda_fp16_fastvar --dtype float16 --fastvar --strict
fi
if [ "$WHICH" != mlx ]; then
  run .venv-ref/bin/python -m cuda.crosscheck --device mps --ref results/dumps/cuda_fp32 --impl upstream --precision fp32 --strict
  run .venv-ref/bin/python -m cuda.crosscheck --device mps --ref results/dumps/cuda_fp16 --impl upstream --precision fp16 --strict
  run .venv-ref/bin/python -m cuda.crosscheck --device mps --ref results/dumps/cuda_fp32_fastvar --impl macfastvar --precision fp32 --strict
  run .venv-ref/bin/python -m cuda.crosscheck --device mps --ref results/dumps/cuda_fp16_fastvar --impl macfastvar --precision fp16 --strict
fi
.venv-ref/bin/python -m cuda.summarize_mac
