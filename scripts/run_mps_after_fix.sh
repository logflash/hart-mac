#!/bin/zsh
# After the MPS autocast fix (reference/upstream_shim.py, patch (d)): re-benchmark the MPS configurations and
# regenerate the two MPS quality sets (150 MJHQ prompts). Run alone. Pre-fix images: results/v3/mps_prefix_images/.
set -u
cd "$(dirname "$0")/.."
OUT=results/v3/bench_mps_fixed.jsonl
for f in "" "--half" "--half --fastvar" "--half --w8" "--half --fastvar --w8"; do
  echo "=== bench mps fp16 $f $(date +%T)"
  .venv-ref/bin/python -m bench.bench_torch --device mps --autocast fp16 ${=f} --runs 4 --warmup 1 --out $OUT 2>&1 | grep '^{' \
    || echo "FAILED bench $f"
  tail -1 $OUT | cut -c1-200
done
mkdir -p results/v3/mps_prefix_images
for d in torch_mps_fp16 torch_mps_fp16_half_fastvar; do
  [ -d results/images/$d ] && [ ! -d results/v3/mps_prefix_images/$d ] && mv results/images/$d results/v3/mps_prefix_images/$d
done
echo "=== gen fp16 $(date +%T)"; .venv-ref/bin/python -m eval.generate_torch --per_category 15 2>&1 | tail -2
echo "=== gen half fastvar $(date +%T)"; .venv-ref/bin/python -m eval.generate_torch --per_category 15 --half --fastvar 2>&1 | tail -2
echo "done $(date +%T)"
