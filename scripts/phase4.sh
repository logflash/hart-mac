#!/bin/zsh
# After the quality queue: baselines, the FastVAR+sparse combination, scoring, stats, report.
cd "$(dirname "$0")/.."
until grep -q "generation done" results/phase3.log 2>/dev/null; do sleep 15; done
echo "queue finished $(date)"
for v in mlx_fp16_w8 mlx_fp32; do
  [[ -f results/images/$v/PLACEHOLDER_DELETE_ME ]] && rm -rf results/images/$v && echo "removed placeholder $v"
done
sleep 20
.venv/bin/python -m bench.bench_sdxl --runs 6 --quality 15 2>&1 | grep '^{'
sleep 15
.venv/bin/python -m bench.bench --variant mlx_fp16_fastvar_sparse --runs 6 --warmup 1 2>&1 | grep '^{'
.venv/bin/python -m eval.generate --variant mlx_fp16_fastvar_sparse --per_category 15 2>&1 | grep -v Warn | tail -1
until grep -q "all scored" results/scoring.log 2>/dev/null; do sleep 15; done
.venv-ref/bin/python -m eval.metrics score results/images/sdxl_turbo_512_1step results/images/mlx_fp16_fastvar_sparse 2>&1 | grep '^{'
.venv-ref/bin/python -m eval.stats 2>&1 | grep -v Warn | cut -c1-260
.venv/bin/python scripts/make_report_assets.py > /dev/null 2>&1 && echo "assets ok"
echo "phase4 done $(date)"
