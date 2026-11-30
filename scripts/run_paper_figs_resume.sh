#!/bin/zsh
# Resume the paper-prompt runs after the 29 Nov battery throttling (results/v3/throttled/): wait until the Mac is on AC
# with >= 25% battery, then run the remaining configurations one at a time (timed; nothing else may run).
set -u
cd "$(dirname "$0")/.."
LOG=results/paper_figs/logs/mac_generate.log
until pmset -g batt | grep -q "AC Power" && [ "$(pmset -g batt | grep -o '[0-9]*%' | tr -d %)" -ge 25 ]; do sleep 30; done
echo "=== resume $(date +%T) $(pmset -g batt | tail -1)" | tee -a "$LOG"
for v in torch_mps_fp16_half_fastvar; do
  echo "=== $v $(date +%T)" | tee -a "$LOG"
  .venv-ref/bin/python -m paper_figs.generate_mac --variant "$v" >> "$LOG" 2>&1 || echo "FAILED $v" | tee -a "$LOG"
done
for v in mlx_fp16 mlx_fp16_lowmem mlx_fp16_fastvar mlx_fast_lowmem mlx_fast_lowmem_textw4 mlx_best_textfp16 mlx_best; do
  echo "=== $v $(date +%T) $(pmset -g batt | grep -o '[0-9]*%')" | tee -a "$LOG"
  .venv/bin/python -m paper_figs.generate_mac --variant "$v" >> "$LOG" 2>&1 || echo "FAILED $v" | tee -a "$LOG"
done
echo "=== bench fp32-residual diagnostic $(date +%T)" | tee -a "$LOG"
for v in mlx_fp16_fastvar mlx_fp16_fastvar_fp32res; do
  .venv/bin/python -m bench.bench --variant $v --runs 6 --warmup 1 --out results/v3/bench_fp32res.jsonl 2>&1 | grep '^{' | tail -1 | cut -c1-200 | tee -a "$LOG"
done
echo "done $(date +%T)" | tee -a "$LOG"
