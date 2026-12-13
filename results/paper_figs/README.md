> **Note (hart-mac `mps`-based branch).** The Mac side runs on this repository's MPS port; checkpoints are in
> `models/`. Files listed here but not in this branch (the MLX validator `mlx_hart.validate` and
> `mac_validation.sh`, the report and packaging scripts) are on the `mlx_mps_alt` branch.

# HART paper Figures 11–12 prompts: official CUDA HART vs. CUDA HART + FastVAR

All ten text-to-image prompts of Figures 11 and 12 of the HART paper (arXiv:2410.10812v1, pp. 17–18). They were
generated at 1024×1024 on an NVIDIA RTX 4070 Laptop GPU (8 GB) with the official implementations, in the existing
benchmark configuration. The folder is laid out so that Mac (MPS / MLX) runs of the same prompts and seeds can be
dropped in next to the CUDA ones (see "Adding the Mac configurations").

![comparison](comparison.png)

## Contents

```
results/paper_figs/
  prompts.json                           ten prompts (verbatim), figure / example, source, seeds
  paper_hart/<id>.jpg, source.json       the paper's own HART panels, extracted byte-exact from the PDF (reference only)
  cuda_fp16_half_offload/<id>.png        official CUDA HART
  cuda_fp16_half_offload/run.json          settings, software, machine, per-image latency + memory, image hashes
  cuda_fp16_half_fastvar_offload/...     official CUDA HART + FastVAR (same layout)
  comparison.png, comparison_fig11.png, comparison_fig12.png    side-by-side figures (built from the folders present)
  latency.md, latency.csv                latency tables over every configuration folder present
  logs/                                  console logs
```

Image ids are `fig<figure>-<example>`, in the paper's row order.

## Prompts and seeds

The prompts are copied verbatim from the paper; `paper_figs/prompts.py` is the source of truth. Where a figure row
shows a shortened prompt (examples 11-2, 11-3, 12-2, 12-3 and 12-5), the full prompt from the figure caption is
used, character for character. That includes the typographic apostrophe in "Big Sur’s" (U+2019) and the final
period the caption prints. Every string was checked against the PDF text. Where upstream's `app.py` or
`constants.py` has a slightly different string (for example no final period, or "melting apple"), that is recorded
as a note in `prompts.json`; the paper's text is what was used.

Seeds are fixed: seed = index in figure order (11-1 → 0 … 11-5 → 4, 12-1 → 5 … 12-5 → 9). This is the same
"seed = index in the set" convention as `eval/prompts.py`. The seed is applied as `torch.manual_seed(seed)`,
`np.random.seed(seed)` and the model's `g_seed` (CUDA and MPS), or as `mx.random.key(seed)` (MLX).

## Generation settings

These are the existing benchmark configuration: the `cuda_fp16_half_offload` and `cuda_fp16_half_fastvar_offload`
variants in `results/cuda/bench.jsonl`, and the settings parity table in `cuda/README.md`.

* **Code.** Upstream `mit-han-lab/hart` @ `e28a41f` with its compiled CUDA kernels, and the official FastVAR fork @ `de2b489`. Both are unmodified, apart from blocking the flash-attn import in upstream runs (official HART has no flash-attn).
* **Checkpoint.** `hart-0.7b-1024px` @ `b1521ff`, EMA weights; text encoder Qwen2-VL-1.5B-Instruct. SHA-256 hashes are in `run.json`.
* **Precision.** FP16 weights with `torch.autocast(cuda, fp16)`. Attention: PyTorch SDPA for HART; flash-attn 2.6.3 for FastVAR, which requires it.
* **Sampling.** cfg 4.5, `more_smooth`, top-k 600/300, top-p 0, 8 diffusion steps, 300-token context with the LLM system prompt, batch 1.
* **Text encoder.** Its weights stay in pinned host memory and are copied to the GPU for each prompt, because the 8 GB GPU cannot hold them next to HART. The copy is timed as `text_load`.

## Latency (median over the ten prompts)

| seconds | text_load | text | AR loop (scales 1–48) | final scale (64) | diffusion | decode | **total** | total − text_load |
|---|---|---|---|---|---|---|---|---|
| CUDA HART | 0.292 | 0.043 | 0.971 | 0.896 | 0.295 | 0.647 | **3.145** | 2.853 |
| CUDA HART + FastVAR | 0.288 | 0.044 | 0.816 | 0.314 | 0.291 | 0.649 | **2.401** | 2.113 |

* FastVAR is 1.31× faster end to end and 2.85× faster at the final scale.
* Protocol: 2 warm-up generations, then 3 timed generations per prompt with a device sync at every stage boundary, then 1 untimed generation. Untimed totals: 3.142 s and 2.402 s.
* Per-image numbers, per-scale times and peak memory (5.78 GB and 6.18 GB allocated) are in `latency.md` and `latency.csv`, with full detail in `run.json`.
* Each configuration's 4 runs of a prompt (3 timed, 1 untimed) produced bit-identical images, for every prompt in both configurations.

## Reading the comparison

* **Same seed, different device, different image.** The same seed gives different images on CUDA, MPS and MLX, because each device has its own random number streams (see `cuda/README.md`). Compare across devices visually and on latency. For numerical parity, use the teacher-forced reference dumps in `results/dumps/cuda_*`.
* **The two CUDA columns share a composition.** They use the same seed on the same GPU, and FastVAR only changes the 48×48 and 64×64 scales. Differences are therefore fine detail. In the dark, flat sky of 12-2, FastVAR shows faint vertical streaks.
* **The paper's panels** come from an unknown seed and machine, so they are a style reference, not a pixel target.

## Adding the Mac configurations

1. Copy this whole folder (about 37 MB) into the Mac checkout at the same path, `results/paper_figs/`. The `paper_figs/` code is part of the repository.
2. On the Mac, generate the same ten prompts and seeds with the existing configurations. They are written into sibling folders with the same `<id>.png` + `run.json` layout and protocol:

   ```bash
   .venv-ref/bin/python -m paper_figs.generate_mac --variant torch_mps_fp16           # PyTorch MPS (bench_torch.py default)
   .venv-ref/bin/python -m paper_figs.generate_mac --variant torch_mps_fp16_fastvar   #   + reference/mps_opts FastVAR
   .venv/bin/python     -m paper_figs.generate_mac --variant mlx_fp16                 # MLX (bench/bench.py VARIANTS)
   .venv/bin/python     -m paper_figs.generate_mac --variant mlx_fp16_fastvar
   .venv-ref/bin/python -m paper_figs.make_figure && .venv-ref/bin/python -m paper_figs.summarize
   ```

   `make_figure` then adds the Mac columns after the CUDA ones, and `summarize` adds them to the latency tables.
   The Mac script reuses the existing Mac code paths unchanged: `mlx_hart.pipeline` with the `bench/bench.py`
   VARIANTS for MLX, and `reference/upstream_shim` + `reference/mps_opts` exactly as in `bench/bench_torch.py` for
   MPS.

   The script was written and smoke-tested on Linux: the PyTorch path on CPU worked end to end, with a correct
   `run.json` and bit-identical repeats. It has not yet run on Apple hardware.
3. Mac rows keep the text encoder resident, so compare their `total` with the CUDA `total − text_load`.

## Reproduce (CUDA)

```bash
.venv-cuda/bin/python -m paper_figs.extract_paper     # paper panels (needs poppler's pdfimages)
paper_figs/run_cuda.sh                                # both CUDA configurations
.venv-cuda/bin/python -m paper_figs.make_figure && .venv-cuda/bin/python -m paper_figs.summarize
```
