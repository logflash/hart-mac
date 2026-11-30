#!/bin/zsh
# HART paper Figures 11-12 prompts (paper_figs/prompts.py: 10 prompts, seed = index) on the Mac, for every
# configuration the report recommends or ablates. Same protocol as the CUDA run (2 warm-ups, 3 timed + 1 untimed per
# prompt, bit-identity check). Run alone (latency is recorded). Outputs: results/paper_figs/<variant>/.
#   scripts/run_paper_figs_mac.sh
set -u
cd "$(dirname "$0")/.."
LOG=results/paper_figs/logs/mac_generate.log
mkdir -p results/paper_figs/logs
MPS=(torch_mps_fp16 torch_mps_fp16_half_fastvar)
MLX=(mlx_fp16 mlx_fp16_lowmem mlx_fp16_fastvar mlx_fast_lowmem mlx_fast_lowmem_textw4 mlx_best_textfp16 mlx_best)
for v in "${MPS[@]}"; do
  echo "=== $v $(date +%T)" | tee -a "$LOG"
  .venv-ref/bin/python -m paper_figs.generate_mac --variant "$v" >> "$LOG" 2>&1 || echo "FAILED $v" | tee -a "$LOG"
  tail -1 "$LOG"
done
for v in "${MLX[@]}"; do
  echo "=== $v $(date +%T)" | tee -a "$LOG"
  .venv/bin/python -m paper_figs.generate_mac --variant "$v" >> "$LOG" 2>&1 || echo "FAILED $v" | tee -a "$LOG"
  tail -1 "$LOG"
done
echo "done $(date +%T)" | tee -a "$LOG"
