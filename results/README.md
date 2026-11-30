# results/

Raw outputs behind every number in `report/main.pdf` (regenerate the report with
`scripts/make_report_assets.py`). Large artifacts (dumps, images, features) are git-ignored.

| File | Produced by | Contents |
| --- | --- | --- |
| `dumps/cpu_fp32/*.npz` | `reference/dump_reference.py` | Upstream reference intermediates (4 prompts) |
| `parity_cpu_fp32_mlx_*.json` | `mlx_hart/validate.py` | Per-stage parity, strict and free-running, fp32/fp16/bf16 |
| `text_precision.json` | (ad hoc, see report) | Text-encoder cosine on real vs. padding positions per precision |
| `bench.jsonl` | `bench/bench.py`, `bench_torch.py`, `bench_sdxl.py` | One JSON record per variant: stages, memory, machine, power/thermal (last record per variant wins) |
| `bench_run.log`, `bench_lowmem.log`, `phase2.log`, `phase3.log` | run scripts | Console summaries of the benchmark runs |
| `matmul_peak.json` | `bench/matmul_peak.py` | Practical fp16/fp32/bf16 matmul TFLOPS and copy bandwidth |
| `sdpa_mem.json` | `bench/sdpa_mem.py` | Final-scale attention memory/time (fused vs. chunked) |
| `memprobe.jsonl`, `mem_stages.json` | `bench/memprobe.py`, ad hoc | Footprint vs. MLX cache limit; per-stage live memory |
| `output_preserving_check.json` | ad hoc | Bit-identity of no-sync / prealloc / compile / low-memory outputs |
| `images/<variant>/<category>/<mjhq id>.png` | `eval/generate.py`, `bench_sdxl.py` | Quality subset (150 prompts; trim: 50) |
| `features/*.npz` | `eval/metrics.py` | Inception features (MJHQ-30K reference + each variant) |
| `clip_scores/*.json` | `eval/metrics.py` | Per-image CLIP scores |
| `quality.jsonl` | `eval/metrics.py` | FID / KID / CLIP per variant (last record per directory wins) |
| `real_subset_metrics.json` | ad hoc | Metrics of the real MJHQ images for the same prompts (small-N calibration) |
| `quality_stats.json` | `eval/stats.py` | KID with bootstrap CI; paired dKID / dCLIP vs. fp16 with 95% CIs |
| `smoke/`, `torch_samples/` | `scripts/smoke.py`, `bench_torch.py` | One image per variant for eyeballing |
