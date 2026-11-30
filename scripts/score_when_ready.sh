#!/bin/zsh
# Score each quality variant as soon as its image set is complete.
cd "$(dirname "$0")/.."
typeset -A want
want=(mlx_fp16_fastvar 150 mlx_fp16_seedoff1000 150 mlx_fp16_w4 150 mlx_fp16_textw4 150 mlx_fp16_sparse 150 mlx_fp16_trim 50 mlx_bf16 150)
done_list=()
while (( ${#done_list} < ${#want} )); do
  for v n in ${(kv)want}; do
    (( ${done_list[(Ie)$v]} )) && continue
    c=$(find results/images/$v -name "*.png" -size +0 2>/dev/null | wc -l | tr -d ' ')
    if (( c >= n )); then
      .venv-ref/bin/python -m eval.metrics score results/images/$v 2>&1 | grep '^{'
      done_list+=($v)
    fi
  done
  sleep 30
done
echo "all scored $(date)"
