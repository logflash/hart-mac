# HART paper Figures 11-12 prompts: latency

Seconds, median of the timed repeats per image (stage syncs on); `total` is end to end including the text encoder. CUDA rows: text-encoder weights are copied host→GPU per prompt (`text_load`, 8 GB GPU); Mac rows keep the text encoder resident, so compare `total − text_load` across devices.

## Per configuration (median over the ten prompts)

| configuration | text_load | text | ar_loop | final_scale | diffusion | decode | total | total − text_load | untimed total | images bit-identical across runs |
|---|---|---|---|---|---|---|---|---|---|---|
| cuda_fp16_half_offload | 0.292 | 0.043 | 0.971 | 0.896 | 0.295 | 0.647 | 3.145 | 2.853 | 3.142 | True |
| cuda_fp16_half_fastvar_offload | 0.288 | 0.044 | 0.816 | 0.314 | 0.291 | 0.649 | 2.401 | 2.113 | 2.402 | True |

## Per image: end-to-end total (s)

| id | seed | cuda_fp16_half_offload | cuda_fp16_half_fastvar_offload |
|---|---|---|---|
| fig11-1 | 0 | 3.134 | 2.398 |
| fig11-2 | 1 | 3.134 | 2.401 |
| fig11-3 | 2 | 3.139 | 2.405 |
| fig11-4 | 3 | 3.145 | 2.401 |
| fig11-5 | 4 | 3.145 | 2.403 |
| fig12-1 | 5 | 3.145 | 2.403 |
| fig12-2 | 6 | 3.149 | 2.401 |
| fig12-3 | 7 | 3.153 | 2.402 |
| fig12-4 | 8 | 3.145 | 2.400 |
| fig12-5 | 9 | 3.137 | 2.399 |

CUDA FastVAR speedup (median over prompts): total 1.31x, final scale 2.85x.
