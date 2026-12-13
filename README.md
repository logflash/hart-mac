# HART on Apple Silicon

[HART](https://github.com/mit-han-lab/hart) is a text-to-image model that combines an autoregressive transformer with a
small residual diffusion module. Its original code needs an NVIDIA GPU. This repository runs it on the GPU of a Mac, in
two ways:

- **PyTorch MPS**: the original code, adapted to Apple's MPS backend (it also runs on the CPU).
- **MLX**: a new implementation in Apple's MLX framework ([`hart/mlx_inference.py`](hart/mlx_inference.py)).

Both ports are validated against the original on NVIDIA GPUs with teacher forcing. The repository also contains the
optimizations (FastVAR token pruning, 8- and 4-bit weights, guidance cutoff, Metal kernels, lower memory use) and all
evaluation tools. The README of the original project is in [`HART_OG_README.md`](HART_OG_README.md).

![Teacher-forced replay of two images on the Mac, next to three diffusion models](docs/figures/replay.jpg)

*Left: both ports replay the same NVIDIA run. In strict mode they reproduce the original image; in accumulated mode
the composition stays and details change, except with 4-bit weights (W4). Right: diffusion models on the same prompts,
on an M4 Pro.*

**Contents:** [Run all experiments](#run-all-experiments) · [Results](#results) · [Setup](#setup) · [Generate images](#generate-images) ·
[Reproduce the report](#reproduce-the-report) · [More tools](#more-tools) · [Repository layout](#repository-layout)

## Run all experiments

One script runs the Mac experiments of the report. Follow [Setup](#setup) first, connect power and close other apps:

```bash
python scripts/run_all.py --quick
python scripts/run_all.py
```

`--quick` runs a few images per step to check that everything works. Without it, the script runs every step in full,
which can take hours. Results, images and logs go to `results/run_all/`, with one table in `summary.md`. If the script is
interrupted, run it again and it continues where it stopped.

To run only some steps, name them, for example `python scripts/run_all.py profile benchmark`. Add `--dry-run` to print
the commands without running them.

| Step | What it runs | Details |
|---|---|---|
| `check` | Recomputes the report's numbers from the committed results, without a GPU or the models | [Check](#check-the-numbers-without-a-gpu) |
| `profile` | Time and memory per stage, MAC count, compute and bandwidth limits | [2](#2-profile-and-roofline) |
| `benchmark` | Latency, memory, CLIP and LPIPS of 14 MPS and MLX configurations on 16 prompts | [3](#3-latency-memory-and-clip-score), [5](#5-swap-on-a-16-gb-mac), [6](#6-guidance-cutoff-and-metal-kernels) |
| `stages` | Time per stage with FastVAR and the guidance cutoff | [6](#6-guidance-cutoff-and-metal-kernels) |
| `swap` | Time, memory and swap per stage | [5](#5-swap-on-a-16-gb-mac) |
| `replay` | Teacher forcing; skipped without the CUDA traces (`--traces` sets their folder) | [1](#1-validation-with-teacher-forcing) |
| `clip150` | CLIP score of FastVAR over 150 prompts; skipped without MJHQ-30K | [4](#4-clip-score-over-150-prompts) |

The script uses the current code, so its MLX numbers include the Metal kernels
([section 6](#6-guidance-cutoff-and-metal-kernels) explains how to measure without them). The LPIPS in `summary.md`
compares each configuration with the unoptimized run of the same backend, not with the NVIDIA images. The
[diffusion models](#7-diffusion-models) and the [smaller experiments](#8-smaller-experiments) need other environments
and are not included.

## Results

One 1024×1024 image, batch size 1, averaged over 16 prompts from the HART paper. Memory is the peak of the whole
process.

| Configuration | M5 Max, 128 GB | | | Mac mini M4, 16 GB | | |
|---|---|---|---|---|---|---|
| | **Latency (s)** | **Memory (GB)** | **CLIP** | **Latency (s)** | **Memory (GB)** | **CLIP** |
| MPS | 1.89 | 19.0 | 28.29 | 84.61 | 18.9 | 28.00 |
| MPS, reduced memory | | | | 20.5 | 13.9 | 27.94 |
| MPS + FastVAR | 1.57 | 22.1 | 27.31 | 110.79 | 21.8 | 27.34 |
| MLX | 1.95 | 13.0 | 28.39 | 18.40 | 12.9 | 28.44 |
| MLX + W8 | 1.96 | 12.4 | 27.96 | 19.27 | 12.4 | 28.06 |
| MLX + FastVAR | 1.63 | 13.0 | 28.12 | 11.84 | 12.8 | 27.77 |
| MLX + FastVAR + Metal kernels + guidance cutoff at 64×64 | | | | **9.29** | **10.1** | 27.97 |

For reference, the original code on an NVIDIA RTX A6000 takes 1.29 s, with a CLIP score of 28.08.

- **The ports are correct.** In strict replay, they differ from the original only by normal rounding.
- **When the model fits in memory, computation is the limit.** On an M4 Pro, the largest scale reaches 87% of the
  measured compute limit, so pruning tokens lowers latency and smaller weights do not.
- **On a 16 GB Mac, memory is the limit for MPS.** Freeing memory stops the swapping and makes it 4.1× faster.
- **FastVAR has a visible cost.** It leaves blocks in smooth regions such as skies, also with the original FastVAR code.

![Two prompts with every configuration, in ordinary generation and in teacher-forced replay](docs/figures/variants.jpg)

## Setup

You need a Mac with Apple Silicon and Python 3.12.

```bash
git clone https://github.com/logflash/hart-mac.git
cd hart-mac
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e '.[mlx,evaluation]'
```

Activate the environment (`source .venv/bin/activate`) in every new terminal, and run all commands from the root of the
repository. Then download the models:

```bash
hf download mit-han-lab/hart-0.7b-1024px --revision b1521ff1449d6817c685b08614c554e7a5b5b8eb --local-dir models/hart-0.7b-1024px
hf download mit-han-lab/Qwen2-VL-1.5B-Instruct --revision 6e5b5399a390528a3b2c9f5109fb795553d3db71 --local-dir models/Qwen2-VL-1.5B-Instruct
```

`sample.py` also checks prompts with ShieldGemma. Request access to
[`google/shieldgemma-2b`](https://huggingface.co/google/shieldgemma-2b), then:

```bash
hf auth login
hf download google/shieldgemma-2b --local-dir models/shieldgemma-2b
```

The FID and CLIP scores also need the prompts and images of MJHQ-30K (about 7 GB):

```bash
python scripts/download.py mjhq
```

## Generate images

```bash
python sample.py --backend mlx \
  --model_path models/hart-0.7b-1024px/llm \
  --text_model_path models/Qwen2-VL-1.5B-Instruct \
  --shield_model_path models/shieldgemma-2b \
  --prompt "A lighthouse in a giant wave, origami style." \
  --seed 1 --sample_folder_dir samples/ --store_seperately
```

Use `--backend mps` for PyTorch, and add `--fastvar` for FastVAR. The same prompt and seed give a different image on
each backend, because their random numbers differ.

### Local MLX demo

The Gradio demo provides two modes: native MLX with FastVAR and 8-bit
transformer weights, and the unoptimized native MLX FP16 baseline. It does not
use ShieldGemma or send prompts and images to an external service.

```bash
python app.py \
  --model-path models/hart-0.7b-1024px/llm \
  --text-model-path models/Qwen2-VL-1.5B-Instruct
```

Open `http://127.0.0.1:7860`, enter a prompt and seed, select a mode, and choose
**Generate image**. The first request cold-loads the selected pipeline and
reports loading and generation time separately; later requests reuse it.
Switching modes releases the current pipeline before loading the other one, and
requests are serialized to avoid competing unified-memory allocations.

The server listens only on the local machine by default. Use `--server-name
0.0.0.0` on a trusted local network or `--share` to explicitly request a
temporary public Gradio URL. MLX's reusable-buffer cache is capped at 2 GB by
default and can be changed with `--mlx-cache-limit-gb`.

## Reproduce the report

### Check the numbers without a GPU

The raw measurements of the validation, the M4 Pro, the Mac mini and the RTX 4070 are in [`results/`](results). This
recomputes the report's numbers for the validation, the M4 Pro and the RTX 4070, with no model, GPU or CUDA trace:

```bash
python scripts/check_report.py
python scripts/report_figures.py
```

The second command redraws the error and roofline figures (it needs `pip install matplotlib`).

To measure again, use [`scripts/run_all.py`](#run-all-experiments) or the single commands below. Connect power and close
other apps first. Latency depends on the Mac.

| Result | Section | Runs on |
|---|---|---|
| Correctness of the ports (strict and accumulated replay) | [1](#1-validation-with-teacher-forcing) | Mac + CUDA traces |
| Time and memory per stage, roofline, MAC count | [2](#2-profile-and-roofline) | Mac |
| Latency, memory and CLIP on 16 prompts; FastVAR, W8, W4 | [3](#3-latency-memory-and-clip-score) | Mac |
| FastVAR over 150 MJHQ-30K prompts | [4](#4-clip-score-over-150-prompts) | Mac |
| Swapping on a 16 GB Mac | [5](#5-swap-on-a-16-gb-mac) | Mac with 16 GB |
| Guidance cutoff and Metal kernels | [6](#6-guidance-cutoff-and-metal-kernels) | Mac |
| SDXL, FLUX and SDXL-Turbo | [7](#7-diffusion-models) | Mac |
| AWQ, prompt padding and other small changes | [8](#8-smaller-experiments) | Mac, branch `mlx_mps_alt` |

### 1. Validation with teacher forcing

The same seed gives different images on two GPUs, so we record every random choice of an NVIDIA run and replay it on
the Mac. Strict mode restarts each scale from the recorded values; accumulated mode does not.

![Relative error of the logits at each scale](docs/figures/error_per_scale.png)

**Record the traces** on Linux with an NVIDIA GPU (8 GB is enough), `uv` and `conda`. The models must also be in
`models/` on that machine. The traces are not in the repository, because each of the four sets is about 1.5 GB.
`HART_UPSTREAM` selects the original HART code instead of our port:

```bash
git clone https://github.com/mit-han-lab/hart.git ../hart
git -C ../hart checkout e28a41f
git clone https://github.com/csguoh/FastVAR.git baselines/FastVAR
git -C baselines/FastVAR checkout de2b489
export HART_UPSTREAM="$PWD/../hart"
cuda/setup_env.sh
cuda/run_dumps.sh
```

Copy `results/dumps/cuda_fp32`, `cuda_fp16`, `cuda_fp32_fastvar` and `cuda_fp16_fastvar` to the same folder on the Mac.

**Replay them on the Mac.** This is the fp16 strict run of MPS:

```bash
python -m eval.teacher_forcing --backend mps --strict \
  --ref results/dumps/cuda_fp16 \
  --model_path models/hart-0.7b-1024px/llm \
  --text_model_path models/Qwen2-VL-1.5B-Instruct \
  --out results/replay/cuda_fp16
```

For the other rows, change these options:

| Run | Options |
|---|---|
| MLX | `--backend mlx` |
| MLX W8, W4 | `--backend mlx --quant_bits 8`, or `4` |
| FastVAR, MPS or MLX | `--fastvar --ref results/dumps/cuda_fp16_fastvar` |
| Accumulated mode | leave out `--strict` |

Each run writes an image and a JSON file per prompt, with the KL divergence, relative error, top-1 agreement, PSNR and
LPIPS. Add `--no-lpips` to skip LPIPS.

The fp32 run of MPS, and the rounding budgets on the NVIDIA machine (the CPU reference comes first):

```bash
python -m cuda.crosscheck --device mps --ref results/dumps/cuda_fp32 --impl upstream --precision fp32 --strict
```

```bash
.venv-cuda/bin/python reference/dump_reference.py --device cpu --n 4
cuda/run_crosscheck.sh
```

Committed results: [`results/m4pro/teacher_forcing/`](results/m4pro/teacher_forcing) and
[`results/cuda/crosscheck/`](results/cuda/crosscheck). Details: [validation guide](docs/3.1_reference_implementation.md),
[CUDA guide](cuda/README.md).

### 2. Profile and roofline

![Roofline of the transformer on the M4 Pro](docs/figures/roofline_report.png)

```bash
python -m bench.profile_mlx --variant fp16
python -m bench.macs
python -m bench.matmul_peak
```

These print the time and memory of every stage, the multiply-accumulate operations per image, and the compute and
bandwidth limits of the Mac. `bench.matmul_peak` overwrites `results/matmul_peak.json`, our M4 Pro measurement.
The report's M4 Pro profile was measured before the Metal kernels were added; see
[section 6](#6-guidance-cutoff-and-metal-kernels) for how to repeat it.

Committed results: [`results/m4pro/profile/`](results/m4pro/profile), `results/matmul_peak.json` and
`results/v2/bench_repro.jsonl`.

### 3. Latency, memory and CLIP score

This runs one configuration on the 16 prompts from the HART paper, after two warm-up images, and writes
`summary.json`:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 python -m eval.quality_benchmark \
  --backend mps --mode all --n 16 \
  --prompts eval/hart_paper_prompts_16.json \
  --output-dir results/benchmark/mps
```

| Configuration | Options |
|---|---|
| MLX | `--backend mlx --output-dir results/benchmark/mlx` |
| CPU | `--backend cpu --output-dir results/benchmark/cpu` |
| With FastVAR | add `--fastvar`, with another `--output-dir` |
| MLX W8 or W4 | add `--quant-bits 8` or `--quant-bits 4` |
| Latency and memory only (no MJHQ-30K needed) | `--mode generate` |

The MLX rows in the results table above, except the last one, were measured before the Metal kernels were added. To
repeat them, run `git checkout 7793fe2` first ([section 6](#6-guidance-cutoff-and-metal-kernels)). The raw results of
the Mac mini are in [`results/m4mini/latency/`](results/m4mini/latency) and
[`results/m4mini/quality/`](results/m4mini/quality). The CLIP score of 27.77 for MLX + FastVAR on the Mac mini includes
one black image; with the fix of section 6 it is 28.20.

On an NVIDIA GPU, run `--backend cuda --mode generate`, copy the output folder to the Mac and run the same command there
with `--mode score`, so that the same machine scores every backend.

**Weight quantization (MLX).** The unified benchmark can measure quality,
latency and peak memory for W8 or W4, alone or together with FastVAR:

```bash
python -m eval.quality_benchmark --backend mlx --fastvar --quant-bits 8 \
  --mode all --n 16 --prompts eval/hart_paper_prompts_16.json \
  --output-dir results/benchmark/mlx_fastvar_w8
```

For the standalone latency and memory benchmark of W8, W4 and FastVAR + W8 on
the same prompts:

```bash
python -m eval.latency_memory --variants fp16 fastvar w8 w4 fastvar_w8 \
  --prompts eval/hart_paper_prompts_16.json --cache_limit_gb 2 --repeats 1
```

Without options, `python -m eval.latency_memory` repeats the M4 Pro benchmark of fp16, FastVAR and W8
([`results/m4pro/latency/`](results/m4pro/latency)), which was also measured before the Metal kernels were added.

**FastVAR and W8 on MPS**, per stage, with fp16 weights (leave out `--fastvar` or use `--w8`):

```bash
python -m bench.bench_torch --device mps --autocast fp16 --half --fastvar --runs 4 --warmup 1
```

**LPIPS against the NVIDIA images** comes from the accumulated replay of section 1. The report uses traces of the 16
prompts from an RTX A6000, which are not in the repository; the recorder above covers the four validation prompts. The
Mac mini replays two of the 16 traces (the cactus and the astronaut on the moon), and the JSON files of these replays
are in [`results/m4mini/teacher_forcing/`](results/m4mini/teacher_forcing).

### 4. CLIP score over 150 prompts

The effect of FastVAR on MPS over 150 MJHQ-30K prompts, with a 95% confidence interval:

```bash
python -m eval.generate_torch --per_category 15
python -m eval.generate_torch --per_category 15 --half --fastvar
python -m eval.metrics ref
python -m eval.metrics score results/images/torch_mps_fp16 results/images/torch_mps_fp16_half_fastvar
python -m eval.stats --base torch_mps_fp16 --only torch_mps_fp16_half_fastvar --out quality_stats_fastvar.json
```

Committed results: [`results/m4pro/quality/`](results/m4pro/quality). Details: [evaluation guide](docs/3.5_evaluation.md).

![The same prompts with and without FastVAR on each platform](docs/figures/fastvar.jpg)

### 5. Swap on a 16 GB Mac

On a 16 GB Mac, the unmodified MPS port does not fit in memory and swaps during every image. `eval.swap_trace` records
the time, memory and swap of every stage, for three images after one warm-up image:

```bash
python -m eval.swap_trace --backend mps --out results/swap/mps
python -m eval.swap_trace --backend mps --mps-trim-memory --out results/swap/mps_release
python -m eval.swap_trace --backend mps --mps-trim-memory --mps-fp16-text --out results/swap/mps_release_fp16
python -m eval.swap_trace --backend mlx --out results/swap/mlx
python -m eval.swap_trace_report results/swap/mps
```

The last command prints the table of one trace. MLX traces cover the whole image and not single stages, because MLX
evaluates lazily; section 6 has a profiler for its stages. The swap counters belong to the whole system, so close other
apps first.

`--mps-trim-memory` frees PyTorch's cache before each image and drops a mask that only training uses, which does not
change the images. `--mps-fp16-text` loads the text encoder in fp16, which does. Both also work with the 16-prompt
benchmark:

```bash
python -m eval.quality_benchmark --backend mps --mode all --n 16 \
  --prompts eval/hart_paper_prompts_16.json --mps-trim-memory --mps-fp16-text \
  --output-dir results/benchmark/mps_reduced
```

For the control experiment, hold 3 GB of memory in a second terminal while the MLX trace runs, and stop it with Ctrl-C:

```bash
python -m eval.hold_memory 3
```

The control runs in the report (17.6, 21.7 and 25.9 s with 0, 3 and 4.5 GB held) used an earlier version of the Metal
kernels that needed more memory. To repeat them, run `git checkout 8ba34a4` first. With the current code, MLX no longer
swaps with 3 GB held: it takes 18.0 s with and without the held memory.

| Configuration on the Mac mini | Swap read per image (GB) | Latency, 3 images (s) | Latency, 16 prompts (s) |
|---|---|---|---|
| MPS | 8.59 | 58.8 | 84.6 |
| MPS, `--mps-trim-memory` | 2.98 | 28.7 | 28.5 |
| MPS, `--mps-trim-memory --mps-fp16-text` | 0.07 | 20.0 | 20.5 |

Committed results: [`results/m4mini/swap/`](results/m4mini/swap).

### 6. Guidance cutoff and Metal kernels

HART runs every scale twice, with and without the prompt. `--cfg-cutoff 64` drops the run without the prompt from the
64×64 scale on, which halves the work of that scale and of the residual diffusion. Use `48` or `36` for an earlier
cutoff, and leave out `--fastvar` for the cutoff alone. Only the MLX port has this option.

```bash
python -m eval.quality_benchmark --backend mlx --mode all --n 16 \
  --prompts eval/hart_paper_prompts_16.json --fastvar --cfg-cutoff 64 \
  --output-dir results/benchmark/mlx_fastvar_cutoff64
```

The MLX port always uses two Metal kernels for the group normalization of the image decoder. They make it faster and
lower its peak memory, and the images match the earlier decoder at 54 dB PSNR or better. The port also limits the input
of the residual diffusion before the fp16 cast, which fixes a rare overflow that turned one MLX + FastVAR image black.
To measure the MLX port without these changes, as in the baseline rows of the report, use the last commit before them:

```bash
git checkout 7793fe2
```

Run the MLX command of [section 3](#3-latency-memory-and-clip-score) there with
`--output-dir results/benchmark/mlx_baseline`, then run `git switch main` to come back.

Mac mini M4, 16 GB, 16 prompts. LPIPS is measured against the images of the MLX baseline:

| Configuration | Latency (s) | Speedup | Memory (GB) | CLIP | LPIPS |
|---|---|---|---|---|---|
| MLX baseline (`7793fe2`) | 18.40 | 1.00× | 12.9 | 28.44 | 0 |
| MLX | 17.58 | 1.05× | 10.3 | 28.47 | 0.0001 |
| `--cfg-cutoff 36` | 11.08 | 1.66× | 10.1 | 28.18 | 0.089 |
| `--fastvar` | 10.97 | 1.68× | 10.1 | 28.18 | 0.234 |
| `--fastvar --cfg-cutoff 64` | 9.29 | 1.98× | 10.1 | 27.97 | 0.226 |
| `--fastvar --cfg-cutoff 48` | 8.39 | 2.19× | 10.1 | 27.86 | 0.225 |
| `--fastvar --cfg-cutoff 36` | 7.60 | 2.42× | 10.1 | 27.89 | 0.232 |

The two earlier cutoffs with FastVAR add visible changes to some images, so the report recommends 64. Latency rises by
up to 0.7 s as the Mac mini warms up: a second MLX run on an already warm Mac took 18.0 s.

**Time per stage**, for three images after two warm-up images, with the same two options:

```bash
python -m eval.profile_mlx_stages --fastvar --cfg-cutoff 64 --out results/profile/mlx_fastvar_cutoff64.json
```

**Compare the images of two or more benchmark runs.** This prints the speedup, the paired CLIP difference with its 95%
confidence interval and the LPIPS of every run against a reference run:

```bash
python -m eval.compare_runs results/benchmark/mlx_fastvar_cutoff64 --reference results/benchmark/mlx_baseline
```

Committed results: [`results/m4mini/latency/`](results/m4mini/latency), [`results/m4mini/profile/`](results/m4mini/profile)
and [`results/m4mini/quality/`](results/m4mini/quality).

### 7. Diffusion models

The report compares HART with SDXL, FLUX and SDXL-Turbo on an M4 Pro. Our measurements are in
[`results/m4pro/latency/diffusion_baselines.jsonl`](results/m4pro/latency/diffusion_baselines.jsonl). The report uses
SDXL-Turbo at 1024×1024 with 4 steps; the file also has its native setting, 512×512 with 1 step. To repeat them (about
55 GB of downloads; FLUX uses 42 GB of memory):

```bash
git clone https://github.com/apple/ml-stable-diffusion.git baselines/ml-stable-diffusion
git -C baselines/ml-stable-diffusion checkout ea2805dc1945be20561c77e5f6d1d9a5a637cda2
swift build -c release --package-path baselines/ml-stable-diffusion --product StableDiffusionSample
hf download apple/coreml-stable-diffusion-xl-base --revision 2027f2c8d5ced83ce5726ff66e00da53a9ef163d --include 'compiled/*' --local-dir baselines/coreml/sdxl-base
python -m bench.bench_coreml --runs 3
```

```bash
python3.12 -m venv .venv-flux
.venv-flux/bin/pip install diffusionkit==0.5.2 mlx==0.17.3
.venv-flux/bin/python -m bench.bench_flux --runs 3
```

```bash
git clone https://github.com/ml-explore/mlx-examples.git baselines/mlx-examples
git -C baselines/mlx-examples checkout 796f5b53cab69a3d48a44233ce21aae889e94a08
mkdir -p results/smoke
python -m bench.bench_sdxl --runs 6
```

### 8. Smaller experiments

AWQ for the text encoder, prompt padding, GPU synchronization, buffer reuse and `mx.compile` were tested in a separate
MLX implementation, on the `mlx_mps_alt` branch (`experiments/awq_text.py` and `bench/bench.py`). Their results are in
[`results/m4pro/ablations/`](results/m4pro/ablations) and `results/quality_stats.json`, and `scripts/check_report.py`
prints them. Profiling, optimization results and negative results are described in the
[optimization guide](docs/3.4_optimization.md).

### What is not included

- The traces of the 16 prompts on the RTX A6000, and so the LPIPS of the M5 Max in the main results table.
- The raw results of the M5 Max, and the generated images of the Mac mini.

## More tools

**Compare the kernels and one full generation with CUDA.** On the NVIDIA machine, in the original HART repository:

```bash
python <path>/eval/compare_kernels_cuda_mps.py --mode reference --out hart_kernels_cuda.pt
python <path>/eval/compare_cuda_mps.py --mode record --out hart_cuda_reference.pt \
  --model_path <...>/hart-0.7b-1024px/llm --text_model_path <...>/Qwen2-VL-1.5B-Instruct
```

On the Mac, in this repository:

```bash
python eval/compare_kernels_cuda_mps.py --mode compare --ref hart_kernels_cuda.pt
python eval/compare_cuda_mps.py --mode replay --ref hart_cuda_reference.pt \
  --model_path models/hart-0.7b-1024px/llm --text_model_path models/Qwen2-VL-1.5B-Instruct
```

**Compare the text encoders.** Both compute Qwen's rotary embeddings in fp32. This compares MPS and MLX, over all hidden
states, prompt tokens and padding, with a default threshold of 1% relative error:

```bash
python eval/compare_qwen_mlx.py --text_model_path models/Qwen2-VL-1.5B-Instruct
```

**Quick latency check** of MPS or MLX with built-in prompts (not comparable with the benchmark above):

```bash
python latency_profile.py --backend mlx \
  --model_path models/hart-0.7b-1024px/llm \
  --text_model_path models/Qwen2-VL-1.5B-Instruct \
  --batch_size 1 --warmup_iter 2 --profile_iter 5 \
  --sample_folder_dir samples/mlx
```

**Benchmark on MJHQ-30K prompts.** Without `--prompts`, the benchmark draws a set that is balanced over the categories:

```bash
python -m eval.quality_benchmark --backend mlx --n 128 --mode all --mjhq-root models/MJHQ-30K
```

### How we measure

- **Latency** covers text encoding, all scales, residual diffusion and image decoding, after warm-up and with GPU
  synchronization. Loading the model, the metrics and writing files are not included. Run each configuration in a new
  process.
- **Memory on a Mac** is the peak physical footprint of the process. MLX keeps freed buffers, so the benchmark limits
  this cache to 2 GB (`--mlx-cache-limit-gb`); otherwise the footprint depends on the memory of the Mac.
- **Memory on CUDA** is the memory of the process plus its GPU memory from NVML, sampled together.
- **CLIP score** is the cosine similarity of image and prompt in CLIP ViT-L/14, times 100. **FID** is strongly biased
  for a few hundred images, so the report does not use it.

### How the optimizations work

- **FastVAR** (`--fastvar`) stores the attention and feed-forward outputs of every block at the 36×36 scale. At 48×48
  and 64×64, it processes only the 50% and 25% of the tokens that differ most from the average token, and fills in the
  rest from the stored outputs. This is the published configuration of [FastVAR](https://github.com/csguoh/FastVAR) for
  HART.
- **W8 and W4** (`quant_bits`) quantize the linear layers of the transformer in MLX, in groups of 64 weights. The text
  encoder, diffusion module and decoder stay in fp16.
- **Guidance cutoff** (`--cfg-cutoff`), **Metal kernels** and the **MPS memory options** (`--mps-trim-memory`,
  `--mps-fp16-text`) are described in sections [5](#5-swap-on-a-16-gb-mac) and
  [6](#6-guidance-cutoff-and-metal-kernels).

## Repository layout

| Path | Contents |
|---|---|
| `hart/` | The model: PyTorch code for CPU and MPS, `mlx_inference.py` (MLX port), `fastvar.py` (FastVAR for PyTorch) |
| `sample.py`, `app.py`, `latency_profile.py` | Command line, web demo, quick latency check |
| `eval/` | Teacher-forced replay, 16-prompt benchmark, latency and memory benchmark, swap tracing, MLX stage profile, CLIP/FID/KID and confidence intervals |
| `bench/` | Profile per stage, MAC count, compute and bandwidth limits, MPS benchmark, diffusion models |
| `cuda/`, `reference/` | Trace recorder, cross-checks and benchmarks with the original CUDA code |
| `paper_figs/`, `experiments/` | Images for the HART paper's prompts, precision and quantization tests |
| `scripts/` | Single script for all experiments (`run_all.py`), number check, figures, roofline, downloads |
| `results/`, `docs/` | Committed measurements; guides and figures |

## Acknowledgments

This project builds on [HART](https://github.com/mit-han-lab/hart) (MIT License, see [`LICENSE`](LICENSE)) and on the
method of [FastVAR](https://github.com/csguoh/FastVAR). It is a course project for MIT 6.5940.
