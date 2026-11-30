# tinyHART: HART on Apple Silicon (MLX and PyTorch MPS)

[HART](https://github.com/mit-han-lab/hart) is a 732M-parameter hybrid autoregressive text-to-image model (1024×1024)
whose released implementation targets NVIDIA GPUs. This repository runs HART on Apple Silicon in two ways:

- **`mlx_hart/`**: a native [MLX](https://github.com/ml-explore/mlx) implementation (fastest, smallest memory).
- **`reference/`**: the *unmodified* upstream PyTorch code on MPS, through runtime patches (no upstream file is edited).

Both are validated stage by stage against the official CUDA implementation. The repository also includes
benchmarks, image-quality evaluation (MJHQ-30K: FID/KID/CLIP with paired bootstrap intervals), the FastVAR and
quantization optimizations, and the full report: [`report/main.pdf`](report/main.pdf).

<table>
<tr>
<td width="36%" align="center"><img src="assets/hero_melting_apple.jpg" width="100%"></td>
<td width="64%" align="center"><img src="assets/paper_fig12.jpg" width="100%"></td>
</tr>
<tr>
<td align="center"><sub><i>"A melting apple"</i>: MLX fp16, 1024×1024, 9.0 s and 9.9 GB on an M4 Pro.<br>
<code>python -m mlx_hart.cli "A melting apple" --seed 8</code></sub></td>
<td align="center"><sub>The HART paper's Figure 12 prompts across platforms: the paper's image, official CUDA HART
(± FastVAR), PyTorch MPS (± FastVAR) and four MLX configurations. Tiles show the measured latency.</sub></td>
</tr>
</table>

## Install

Requirements: an Apple Silicon Mac (tested on an M4 Pro, macOS 27.2), about 15 GB of free disk (about 22 GB with the
evaluation data), and [uv](https://docs.astral.sh/uv/getting-started/installation/):
`curl -LsSf https://astral.sh/uv/install.sh | sh` (or `brew install uv`).

```bash
git clone https://github.com/NIcolasp14/tinyhart.git && cd tinyhart
scripts/setup.sh            # environments + pinned checkpoints + MLX weight conversion (one command)
scripts/setup.sh --eval     # ... plus MJHQ-30K for the quality evaluation (~7 GB more)
```

`scripts/setup.sh` does the following:
1. Creates two pinned environments (`requirements/`): `.venv` (MLX; mlx-lm needs transformers ≥ 5.7) and `.venv-ref`
   (upstream PyTorch; HART pins transformers 4.42.2).
2. Clones upstream HART at `e28a41f` into `../hart`. This is needed only for the PyTorch/MPS path and for validation.
3. Downloads HART 0.7B 1024px (EMA weights) and the Qwen2 text encoder at pinned revisions (`scripts/download.py`).
4. Converts the weights to MLX (`python -m mlx_hart.convert`, with a SHA-256 manifest).

## Generate

**MLX**:

```bash
.venv/bin/python -m mlx_hart.cli "a lighthouse in a giant wave, origami style" -o out.png       # fp16, ~10 GB
.venv/bin/python -m mlx_hart.cli "a melting apple" --preset fast_lowmem --seed 8 -o apple.png    # FastVAR + W4 text
.venv/bin/python -m mlx_hart.cli "prompt one" "prompt two" -o batch.png                          # one image per prompt
```

**PyTorch MPS** (upstream HART through `reference/upstream_shim.py`):

```bash
.venv-ref/bin/python -m reference.generate "a lighthouse in a giant wave, origami style" -o out.png
.venv-ref/bin/python -m reference.generate "a melting apple" --half --fastvar --seed 8 -o apple.png
```

The same prompt and seed give the same image on every run of a given configuration. Across MLX, MPS and CUDA they
give different images, because each platform has its own random streams.

## Recommended configurations

The table gives the median latency per 1024² image and the peak process footprint, **both measured on an M4 Pro
(48 GB)**. The memory tiers are estimates from those footprints: none of these configurations has been run yet on a
16 GB or 24 GB Mac (`scripts/run_team_bench.sh` does that in one command). The quality column reports paired tests
against fp16 on MJHQ-30K prompts. The CLI's default preset is `default_lowmem`.

| Mac memory | MLX preset | Latency | Footprint | Quality |
|---|---|---|---|---|
| 16 GB, best quality | `lowmem` (fp16 + 4-bit text encoder) | 8.9 s | 8.4 GB | no significant KID/CLIP change detected (N=150) |
| 16 GB, fastest | **`fast_lowmem`** (FastVAR + 4-bit text encoder) | 5.5 s | 9.3 GB | no significant KID/CLIP change detected (N=500); FastVAR artifacts* |
| 16 GB, smallest | `smallest` (FastVAR + 4-bit text + 4-bit transformer) | 5.5 s | 8.3 GB | −0.4 CLIP (significant, N=500); FastVAR artifacts* |
| ≥ 24 GB, full fidelity | **`default_lowmem`** (fp16; CLI default) | 8.9 s | 10.4 GB | images bit-identical to `default` |
| ≥ 24 GB, fastest | `fast_lowmem_fp16text` (FastVAR) | 5.4 s | 11.5 GB | images bit-identical to `fast`; FastVAR artifacts* |
| ≥ 48 GB | `exact` (fp32) | 11.4 s | 38.6 GB | matches official fp32 HART to rounding |

`default` and `fast` produce the same images as their `_lowmem` versions, but let MLX keep freed buffers: about
38 GB footprint, for about a 2% speed gain (8.78 vs. 8.93 s in the same session).

For PyTorch on MPS, use `--half --fastvar` for the fastest configuration (6.6 s, about 18 GB). The default is
upstream's fp32 weights + fp16 autocast (9.8 s, about 22 GB). 8-bit weights on MPS are slower and save no memory.

\*FastVAR is 1.35–1.66× faster and shows no significant KID/CLIP change. However, it produces visible blocky or
streaky texture in smooth regions (flat backgrounds, skies, skin, faces) on roughly a quarter to two thirds of
prompts. This happens on every platform, including the official FastVAR code on CUDA ([`assets/fastvar.jpg`](assets/fastvar.jpg),
[`assets/faces.jpg`](assets/faces.jpg)). Review images before using FastVAR for graphics, logos or portraits.

## Key results

From [`report/main.pdf`](report/main.pdf), where every number is generated from `results/`.

| Implementation | Latency (s) ↓ | Peak memory (GB) ↓ | FID ↓ | KID ×10³ ↓ | CLIP ↑ |
|---|---|---|---|---|---|
| CUDA FP16 | 2.86 | 5.8† | 151.6 | 3.68 | 26.21 |
| CUDA FastVAR | 2.12 | 6.2† | 152.3 | 2.51 | 25.93 |
| MPS FP16 | 9.84 | 22.1 | 152.6 | 3.56 | 26.26 |
| MPS FastVAR (fp16 weights) | 6.58 | 18.2 | 153.3 | 2.46 | 26.26 |
| MLX FP16 | 8.70 | 38.5 (10.4 low-mem.) | 150.7 | 3.55 | 26.01 |
| MLX FastVAR | 5.23 | 38.6 (11.5 low-mem.) | 151.3 | 2.60 | 25.96 |
| MLX FastVAR + W4 text | 5.46 | 9.3 | 153.8 | 2.69 | 25.90 |
| MLX FastVAR + both W4 | 5.45 | 8.3 | 155.9 | 3.40 | 25.81 |
| Core ML SDXL (1024², 20 steps) | 49.52 | 4.2‡ | N/A | N/A | N/A |
| MLX FLUX.1-schnell (1024², 4 steps) | 68.44 | 42.0 | N/A | N/A | N/A |
| SDXL-Turbo (512², 1 step) | 0.64 | 25.2 | 155.6 | 3.44 | 26.88 |

<sub>Generated by `scripts/readme_table.py` from the result files.
**Latency:** median per image, batch 1, 1024² (SDXL-Turbo: 512²). Mac rows are on an M4 Pro (48 GB). CUDA rows are on
an RTX 4070 Laptop GPU (8 GB), measured with the text encoder offloaded and its per-prompt weight-transfer time
subtracted. The SDXL-Turbo latency is a first-round measurement (AC power).
**Memory is not directly comparable across platforms:** †CUDA is PyTorch's peak allocated memory on a discrete 8 GB GPU
(device total 7.1 / 7.9 GB). Mac rows are the peak physical footprint of the whole process in unified memory, including
the text encoder and CPU-side buffers. ‡Core ML maps its weights from files, so its footprint is under-counted.
"low-mem." is the same configuration with MLX's memory options, producing bit-identical images.
**Quality:** every row uses the same 150 MJHQ-30K prompts and seeds, scored with one metric stack. FID is against all
30k MJHQ images, and at N = 150 it is dominated by estimator bias (the real MJHQ images themselves score 149.2), so
differences of a few FID points are noise. KID uses a fixed 2,000-image reference subsample. Paired tests on these
prompts detect no statistically significant difference between platforms, or from FastVAR. At N = 500 (MLX), two
effects become significant: "both W4" costs 0.4 CLIP, and FastVAR lowers KID. The lower KID is a shift in
Inception-feature statistics that coincides with FastVAR's visible artifacts, not a quality gain. None of these metrics captures FastVAR's visible artifacts (see
below). N/A = not measured.</sub>

Highlights:

- **Correctness against official CUDA HART** (strict teacher forcing, every random draw injected):
  - MLX and MPS reproduce official fp32 to rounding (logit KL ≤ 2×10⁻⁸, image ≥ 80 dB), with and without FastVAR.
  - In fp16 both are within the official CUDA fp16 error budget.
  - Exception: MLX's fp16 FastVAR, whose token selection at the two pruned scales flips more tokens. An opt-in
    `fastvar_fp32_residual` option closes this at no measurable cost.
- **No statistically significant difference** between the CUDA, MPS and MLX image distributions on 150 shared
  MJHQ-30K prompts (paired KID/CLIP, 95% intervals).
- **Latency per 1024² image**, fp16:
  - M4 Pro: MLX 8.70 s, PyTorch MPS 9.84 s.
  - RTX 4070 Laptop (8 GB): 2.86 s, measured with the text encoder offloaded and its weight-transfer time subtracted.
- **FastVAR speed-up:** 1.66× MLX, 1.50× MPS, 1.35× CUDA.
- **Against diffusion models:** HART with FastVAR is 9.1× faster than Core ML SDXL (20 steps) and 12.6× faster than
  FLUX.1-schnell (4 steps) at 1024² on the M4 Pro. This is a speed comparison only: we did not measure the image
  quality of Core ML SDXL or FLUX, so it does not show that they produce equivalent images. The only diffusion model
  scored on our prompts, SDXL-Turbo at 512², matches HART's KID with a higher CLIP score.
- **Bottleneck:** HART at 1024² is compute-bound on Apple Silicon, so weight-only quantization saves memory but not
  time.
- **Negative results:**
  - Prompt-padding trimming discards conditioning information.
  - Inference-time stage-sparse attention removes attention-sink tokens.
  - AWQ gives no gain over round-to-nearest for the text encoder.
- **Bugs found and fixed:**
  - Upstream's fp32 regions under autocast (RoPE tables, quantizer) are no-ops on MPS. Fixed in the shim.
  - A rare fp16 overflow in the residual diffusion blanked whole images. Guarded.

<p align="center"><img src="assets/stages.jpg" width="80%"><br><sub>Where the time goes on each platform.</sub></p>

<p align="center"><img src="assets/roofline.jpg" width="85%"><br>
<sub><b>Roofline</b> of the 14 transformer scales on the M4 Pro GPU (MLX). The roofs are the <i>measured</i> fp16 matmul
peak (7.5 TFLOPS) and copy bandwidth (207 GB/s). Each point's FLOPs come from the analytic model; its throughput uses
the measured latency of that scale. Bytes are a lower bound (weights plus KV cache; activations are ignored), so the
true intensities are somewhat lower. That doesn't change the picture: the large scales, which take most of the time,
run at about 85% of peak, far right of the ridge. 4-bit weights (orange) raise the intensity but not the throughput,
because the large scales are compute-bound, so weight-only quantization saves memory but not time.
<code>scripts/roofline.py</code></sub></p>

| | | | |
|---|---|---|---|
| ![](assets/samples/mlx_fp16_big_sur.jpg) | ![](assets/samples/mlx_fp16_alpaca.jpg) | ![](assets/samples/mlx_fast_lowmem_apple.jpg) | ![](assets/samples/mlx_fp16_portrait.jpg) |

<sub>MLX samples (HART paper prompts). The third is `fast_lowmem`; the others are fp16. More: `assets/paper_fig11.jpg`, `assets/paper_fig12.jpg`.</sub>

## Benchmarks and evaluation

```bash
.venv/bin/python -m bench.bench --variant mlx_fp16 --runs 6        # any key of bench/bench.py VARIANTS
.venv-ref/bin/python -m bench.bench_torch --device mps --autocast fp16 --half --fastvar
scripts/run_team_bench.sh                                          # core set on any Mac (memory-aware)
scripts/run_bench_all.sh 6 1                                       # full latency/memory matrix
scripts/run_paper_figs_mac.sh                                      # HART Fig. 11-12 prompts, 9 configurations
scripts/run_quality.sh 15                                          # MJHQ-30K quality sets (needs --eval data)
.venv-ref/bin/python -m eval.metrics score results/images/<variant> && .venv-ref/bin/python -m eval.stats
```

Every benchmark record stores the chip, memory, macOS version, power and thermal state. Results are in `results/`.
The experiment logs, with commands, are in `results/v2/EXPERIMENTS.md` and `results/v3/EXPERIMENTS.md`.

## Validation

```bash
.venv-ref/bin/python reference/dump_reference.py --device cpu --n 4                  # upstream reference dumps
.venv/bin/python -m mlx_hart.validate --dtype float32 --strict                       # MLX vs. reference
cuda/mac_validation.sh                       # MLX + MPS vs. official CUDA dumps (needs results/dumps/cuda_*)
```

The reference dumps are not in this repository (about 9 GB). To get them:

- **Mac CPU reference** (upstream fp32, the reference of `mlx_hart.validate`): `reference/dump_reference.py --device cpu --n 4`
  writes `results/dumps/cpu_fp32/` on any Mac in a few minutes.
- **Official CUDA references** (`results/dumps/cuda_{fp32,fp16}[_fastvar]/`): regenerate them on a Linux machine with an
  NVIDIA GPU (8 GB is enough):
  ```bash
  git clone https://github.com/mit-han-lab/hart.git ../hart && git -C ../hart checkout e28a41f
  git clone https://github.com/csguoh/FastVAR.git baselines/FastVAR && git -C baselines/FastVAR checkout de2b489
  cuda/setup_env.sh      # Linux environments; lock files in cuda/env/
  cuda/run_dumps.sh      # 4 prompts x 4 references, 114 arrays each
  ```
  Then copy `results/dumps/cuda_*` to the Mac and run `cuda/mac_validation.sh`. The dumps we validated against were
  produced exactly this way; `cuda/README.md` documents every setting.

## Repository layout

| Path | Contents |
|---|---|
| `mlx_hart/` | MLX model, pipeline (FastVAR, quantization, memory options), weight conversion, CLI, validation |
| `reference/` | Upstream runtime shim (CPU/MPS), MPS optimizations (`mps_opts.py`), reference dumps, MPS CLI |
| `bench/` | Latency/memory benchmarks (MLX, PyTorch, Core ML SDXL, FLUX, SDXL-Turbo), roofline tools |
| `eval/` | MJHQ-30K prompt sets, generation, FID/KID/CLIP, bootstrap statistics |
| `cuda/`, `paper_figs/` | NVIDIA reference track and HART Fig. 11–12 reproduction (from the CUDA side of the project) |
| `experiments/` | Diagnostics behind the report (padding trim, sparse attention, quantization, MPS precision) |
| `scripts/` | Setup, download, run queues, report generation |
| `report/` | LaTeX sources and the compiled report |
| `results/` | Benchmark records, statistics and logs (large image sets and dumps excluded) |

## License and acknowledgements

Our code is released under the MIT License ([`LICENSE`](LICENSE)). This project builds on others' work:

- **HART**, MIT HAN Lab ([mit-han-lab/hart](https://github.com/mit-han-lab/hart), MIT License). The model
  architecture and weights are theirs. `mlx_hart/` re-implements their inference in MLX, and `reference/` runs their
  code unmodified.
- **FastVAR**, Hang Guo et al. ([csguoh/FastVAR](https://github.com/csguoh/FastVAR), MIT License). Our FastVAR in
  `mlx_hart/pipeline.py` and `reference/mps_opts.py` re-implements their published HART configuration. The CUDA track
  ran their official code unmodified.
- **Qwen2-VL-1.5B-Instruct** text encoder (as redistributed by MIT HAN Lab), **MLX** and **mlx-lm** (Apple,
  MIT License), **clean-fid** (Parmar et al.), **OpenCLIP**, and **MJHQ-30K** (Playground AI).
- **Baselines** (benchmarked, not redistributed): Apple's
  [ml-stable-diffusion](https://github.com/apple/ml-stable-diffusion) (Core ML SDXL),
  [mlx-examples](https://github.com/ml-explore/mlx-examples) (SDXL-Turbo) and Argmax DiffusionKit (FLUX.1-schnell).

Model weights and datasets are not included. They are downloaded from their original sources under their own
licenses.

Citation: H. Tang et al., *HART: Efficient Visual Generation with Hybrid Autoregressive Transformer*, ICLR 2025
(arXiv:2410.10812); H. Guo et al., *FastVAR: Linear Visual Autoregressive Modeling via Cached Token Pruning*,
ICCV 2025.

Authors: Ian Henriques, Sasha Ronaghi, Nicolas Pigadas, Kaylynn Chen, Sophia Torrellas (MIT 6.5940 final project).
