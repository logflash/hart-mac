# One time Setup
Make sure your Hugging Face account has access to `google/shieldgemma-2b` 
For setting up the repo/venv
```bash
git clone https://github.com/logflash/hart-mac.git --> switch to mps branch 
cd hart-mac
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
```
### Every time you want to run the code, you need to activate the virtual environment first. 
For downloading models
```bash
hf auth login
hf download mit-han-lab/hart-0.7b-1024px --local-dir models/hart-0.7b-1024px
hf download mit-han-lab/Qwen2-VL-1.5B-Instruct --local-dir models/Qwen2-VL-1.5B-Instruct
hf download google/shieldgemma-2b --local-dir models/shieldgemma-2b
```

# Generate sample image

```bash
python sample.py \
  --model_path models/hart-0.7b-1024px/llm \
  --text_model_path models/Qwen2-VL-1.5B-Instruct \
  --shield_model_path models/shieldgemma-2b \
  --prompt "[YOUR PROMPT]" \
  --seed 1 \
  --sample_folder_dir samples/ --store_seperately
```

# Run the latency experiment

The unified evaluation runner measures one backend at a time; CUDA is not
required. It fixes the batch size at one, performs untimed warmup generations,
and then measures one complete generation per prompt, including text encoding,
autoregressive generation, residual diffusion, and image decoding. Model loading,
metric calculation, and writing PNG files are outside the timed interval.

Run each backend in a fresh process from the repository root. Use the same model
checkpoints, prompt file, and warmup count for every backend. On a Mac, connect
power and avoid other memory- or GPU-intensive work during the experiment.

Install MLX when measuring that backend:

```bash
pip install -e '.[mlx]'
```

## Basic local latency check

For a quick test with five fixed prompts, run only the backend you care about.
For example, test PyTorch MPS with:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 python -m eval.quality_benchmark \
  --backend mps --mode generate --n 5 \
  --prompts eval/hart_paper_prompts_16.json --warmup 2 \
  --model-path models/hart-0.7b-1024px/llm \
  --text-model-path models/Qwen2-VL-1.5B-Instruct \
  --output-dir results/latency/mps_basic
```

Change `--backend mps` to `--backend mlx` or `--backend cpu` to test either of
those backends instead. For MLX, also pass `--mlx-cache-limit-gb 2`. The result
is written to `summary.json`; `mean_warm_latency_s` is the mean latency and
`raw_warm_latencies_s` contains all five measurements. This test is complete on
its own and does not require a CUDA run. After the HART and Qwen checkpoints
have been downloaded, it does not use a CUDA reference dump, CUDA toolkit,
NVML/NVIDIA Python package, MJHQ reference images, or a network connection.

## Matched backend comparison

For the final comparison, run the three Mac backends with all 16 fixed prompts
from the HART paper:

```bash
python -m eval.quality_benchmark --backend cpu --mode generate --n 16 \
  --prompts eval/hart_paper_prompts_16.json --warmup 2 \
  --model-path models/hart-0.7b-1024px/llm \
  --text-model-path models/Qwen2-VL-1.5B-Instruct \
  --output-dir results/latency/cpu

PYTORCH_ENABLE_MPS_FALLBACK=0 python -m eval.quality_benchmark \
  --backend mps --mode generate --n 16 \
  --prompts eval/hart_paper_prompts_16.json --warmup 2 \
  --model-path models/hart-0.7b-1024px/llm \
  --text-model-path models/Qwen2-VL-1.5B-Instruct \
  --output-dir results/latency/mps

python -m eval.quality_benchmark --backend mlx --mode generate --n 16 \
  --prompts eval/hart_paper_prompts_16.json --warmup 2 \
  --model-path models/hart-0.7b-1024px/llm \
  --text-model-path models/Qwen2-VL-1.5B-Instruct \
  --mlx-cache-limit-gb 2 --output-dir results/latency/mlx
```

Optionally, run CUDA from the same commit on the NVIDIA machine:

```bash
python -m eval.quality_benchmark --backend cuda --mode generate --n 16 \
  --prompts eval/hart_paper_prompts_16.json --warmup 2 \
  --model-path models/hart-0.7b-1024px/llm \
  --text-model-path models/Qwen2-VL-1.5B-Instruct \
  --output-dir results/latency/cuda
```

Each output directory contains `summary.json`. Report `mean_warm_latency_s`, and
retain `raw_warm_latencies_s` so the distribution can be inspected. The prompt
records in `manifest.json` use seed 0, making the inputs reproducible across
backends. For the unoptimized baseline, do not enable any optional optimization.
When testing one, change only that option and use a separate output directory.

For a quick MPS-versus-MLX development check, `latency_profile.py` remains
available, but it does not support CPU or CUDA and should not be mixed with the
unified-runner numbers in the final comparison.

# Demo 
```bash
python app.py \
  --model_path models/hart-0.7b-1024px/llm \
  --text_model_path models/Qwen2-VL-1.5B-Instruct \
  --shield_model_path models/shieldgemma-2b
```

# Comparison w NVIDIA GPUs 
On an NVIDIA GPU, in the original HART repo:
```bash
    python <path>/eval/compare_kernels_cuda_mps.py --mode reference --out hart_kernels_cuda.pt
    python <path>/eval/compare_cuda_mps.py --mode record --out hart_cuda_reference.pt \
      --model_path <...>/hart-0.7b-1024px/llm --text_model_path <...>/Qwen2-VL-1.5B-Instruct
```
On the Mac, in this repo:
```bash
    python eval/compare_kernels_cuda_mps.py --mode compare --ref hart_kernels_cuda.pt
    python eval/compare_cuda_mps.py --mode replay --ref hart_cuda_reference.pt \
      --model_path models/hart-0.7b-1024px/llm --text_model_path models/Qwen2-VL-1.5B-Instruct
```
## MLX on Apple Silicon

Install the optional dependency in the same environment with `pip install -e '.[mlx]'`.
Add `--backend mlx` to the sample or latency command above. The MLX path uses the
local 1024px HART and Qwen2 checkpoints, including the tokenizer directory next to
`llm`. It converts inference weights in memory during startup. Text encoding,
autoregressive sampling, residual diffusion, and pixel decoding run in MLX.
The sample command uses the same PyTorch ShieldGemma prompt check for both backends.

For a local generation check with the benchmark's built-in prompts:

```bash
python latency_profile.py --backend mlx \
  --model_path models/hart-0.7b-1024px/llm \
  --text_model_path models/Qwen2-VL-1.5B-Instruct \
  --batch_size 1 --warmup_iter 2 --profile_iter 5 \
  --sample_folder_dir samples/mlx
```

The MPS and MLX text encoders compute Qwen’s rotary angles, sine, and cosine in FP32.
To compare their prompt conditioning under mixed precision:

```bash
python eval/compare_qwen_mlx.py --text_model_path models/Qwen2-VL-1.5B-Instruct
```

The check compares position IDs exactly and reports relative L2 error over all
hidden states, valid prompt tokens, and padding separately. Its default 1%
regression threshold applies to these fixtures with the system prompt on and off.

## Teacher-forced replay

Replay a standard HART dump from Nicolas’ CUDA recorder on the Mac. The reference
directory must contain its `manifest.json` and a per-prompt `.npz` for each seed
listed in the manifest. From the repository root, run:

```bash
python -m eval.teacher_forcing --backend mps --strict \
  --ref samples/cuda-reference/gpu10_fp16 \
  --model_path models/hart-0.7b-1024px/llm \
  --text_model_path models/Qwen2-VL-1.5B-Instruct \
  --out samples/teacher-forcing/gpu10_fp16
```

Use `--backend cpu` for PyTorch CPU in FP32 or `--backend mlx` for native MLX.
All three backends compare their own Qwen outputs,
then generate with the recorded text states, token IDs, Gumbel draws, and diffusion
noise. With `--strict`, each scale's latent and next input are measured before
being replaced with the recorded values. Omit `--strict` to carry the computed
values forward. Each run writes a decoded PNG and a JSON report. Decoder-only
PSNR uses the recorded final latent as input. By default, the report also
includes LPIPS v0.1 with an AlexNet backbone for both the accumulated replay
image and the decoder-only image. LPIPS is evaluated on CPU after the same
8-bit RGB conversion used for the saved PNGs. Install `.[evaluation]`, or pass
`--no-lpips` when only the numerical replay metrics are needed.

The MLX backend also replays FastVAR and quantized runs: add `--fastvar` with a CUDA
FastVAR trace, or `--quant_bits 8` with a standard trace.

## Warm latency and peak memory (MLX)

The MLX pipeline has two optional speed-ups, both off by default:

- **FastVAR** (`fastvar=True`): caches each block's attention and FFN outputs at the 36×36 grid,
  then runs only the 50% (48×48) and 25% (64×64) of tokens that deviate most from the grid mean,
  as in the published HART configuration of FastVAR.
- **W8** (`quant_bits=8`): 8-bit weights for the transformer blocks' linear layers (MLX affine
  quantization, groups of 64). The text encoder, diffusion head and decoder stay in float16.

To time fp16, FastVAR and W8 on 16 fixed prompts (`eval/latency_prompts.json`: the 10 HART paper
prompts and 6 MJHQ-30K prompts, with the seeds of the official CUDA runs), run from the repository
root, plugged in, with other apps closed:

```bash
python -m eval.latency_memory
```

Each variant runs in its own process: 2 warm-ups, then 3 timed runs per prompt. The script writes
`results/latency_memory/<chip>_<ram>gb.json` and prints a table. `mlx_peak_gb` is MLX's peak of
live buffers and is comparable across machines. `footprint_peak_gb` is the process footprint, which
also counts MLX's buffer cache and so grows with the machine's RAM. Images go to
`samples/latency_memory/`. Options: `--variants fp16 fastvar w8 fastvar_w8 w4`, `--repeats`,
`--cache_limit_gb`, `--no_images`.

## Quality, latency, and memory benchmark

Install the metric dependencies (and MLX when needed):

```bash
pip install -e '.[evaluation,mlx]'
```

Download MJHQ-30K's prompt metadata and reference images once, then extract the
reference set used by FID:

```bash
hf download playgroundai/MJHQ-30K --repo-type dataset \
  --revision 15b0a659e066e763d0e9a6cd8f00e25f8af5e084 \
  --include meta_data.json mjhq30k_imgs.zip --local-dir models/MJHQ-30K
python -m zipfile -e models/MJHQ-30K/mjhq30k_imgs.zip models/MJHQ-30K/mjhq30k_imgs
```

The unified benchmark accepts PyTorch CUDA, CPU, MPS, or native MLX. It draws an
exactly sized, category-balanced MJHQ-30K prompt set unless `--prompts` supplies
a TXT, JSON, or JSONL set. The output contains the generated images, prompt
manifest, FID, mean CLIP score, mean warm latency, peak memory, JSON, and CSV:

```bash
python -m eval.quality_benchmark --backend mlx --n 128 --mode all \
  --mjhq-root models/MJHQ-30K
```

MLX retains reusable Metal buffers by default, which can make its process
footprint depend strongly on the amount of memory installed in the Mac. The
benchmark caps that free-buffer cache at 2 GB for reproducible comparisons.
Use `--mlx-cache-limit-gb` to change the cap; active model tensors and temporary
buffers are not constrained by this setting.

### FastVAR token pruning

Pass `--fastvar` to `sample.py`, `latency_profile.py`, or the unified benchmark
to enable the same FastVAR policy for PyTorch MPS and native MLX:

```bash
python -m eval.quality_benchmark --backend mlx --fastvar --n 16 --mode all \
  --prompts eval/hart_paper_prompts_16.json
python -m eval.quality_benchmark --backend mps --fastvar --n 16 --mode all \
  --prompts eval/hart_paper_prompts_16.json
```

The implementation caches each transformer's attention and feed-forward outputs
at the 36x36 scale. At 48x48 it evaluates the 50% most salient positions, and at
64x64 the 25% most salient positions; skipped positions are restored from an
area-resized cache. Salience is the squared deviation from the current scale's
token mean. This follows the policy in
[FastVAR](https://github.com/csguoh/FastVAR) and applies it consistently to both
backends.

On the fixed 16 HART-paper prompts on this Mac, FastVAR reduced mean warm latency
from 1.887 to 1.571 seconds for MPS (1.20x) and from 1.946 to 1.517 seconds for
MLX (1.28x). Mean CLIP score fell from 28.291 to 27.312 for MPS and from 28.390
to 27.723 for MLX. Whole-process peak memory changed from 19.927 to 22.065 GB
for MPS and from 13.020 to 12.786 GB for MLX (with MLX's 2 GB cache cap).
Generated images also show visible block and streak artifacts in some smooth
regions, so FastVAR should be reported as a speed-quality tradeoff rather than a
quality-preserving optimization. These 16-image results are preliminary.

For the fixed 16-prompt set printed in HART paper Figures 2, 3, 11, and 12:

```bash
python -m eval.quality_benchmark --backend mlx --n 16 --mode all \
  --prompts eval/hart_paper_prompts_16.json \
  --reference-dir models/MJHQ-30K/mjhq30k_imgs
```

Replace `mlx` with `mps` or `cpu` on the Mac. For CUDA, generate on the NVIDIA
host, copy the complete output directory back to the Mac, and score it there:

```bash
# gpu10
python -m eval.quality_benchmark --backend cuda --n 128 --mode generate \
  --mjhq-root models/MJHQ-30K --output-dir results/quality_benchmark/cuda_n128

# Mac, after copying that output directory
python -m eval.quality_benchmark --backend cuda --n 128 --mode score \
  --mjhq-root models/MJHQ-30K --output-dir results/quality_benchmark/cuda_n128
```

Scoring every backend on the same machine avoids treating small device-dependent
Inception or CLIP differences as generator differences. Mac peak memory is the
whole-process physical footprint in unified memory. CUDA peak memory is host RSS
plus the process's resident VRAM from NVML, sampled simultaneously. PyTorch's
allocated and reserved CUDA counters are also retained as diagnostics. FID from
only 128 or 256 generated images is strongly finite-sample biased and should be
treated as exploratory; use the same prompt count for every backend and rely more
heavily on paired CLIP comparisons or a larger image set for quality conclusions.

# Reproducing the report

The measurements behind the validation, profiling and M4 Pro results are committed, so their numbers can be
checked without a GPU, models or CUDA traces:

```bash
python scripts/check_report.py       # recomputes the numbers from results/ (only needs Python)
python scripts/report_figures.py     # redraws the two appendix figures (needs numpy and matplotlib)
```

To measure them again, use the environment above with `pip install -e '.[mlx,evaluation]'` and the models in
`models/`:

| Result in the report | Command | Committed data |
|---|---|---|
| Strict and accumulated replay, MPS and MLX | `python -m eval.teacher_forcing` (see "Teacher-forced replay") with `--ref results/dumps/cuda_fp16` or `cuda_fp16_fastvar` | `results/m4pro/teacher_forcing/` |
| Replay in fp32, and the NVIDIA and CPU budgets | `python -m cuda.crosscheck --device mps --ref results/dumps/cuda_fp32 --impl upstream --precision fp32 --strict`; `cuda/run_crosscheck.sh` on the NVIDIA machine | `results/cuda/crosscheck/` |
| Time and memory per stage, MLX on the M4 Pro | `python -m bench.profile_mlx --variant fp16` | `results/m4pro/profile/` |
| Compute limit, memory bandwidth, MAC count | `python -m bench.matmul_peak`; `python -m bench.macs` | `results/matmul_peak.json`, `results/v2/bench_repro.jsonl` |
| FastVAR and W8 latency, MLX on the M4 Pro | `python -m eval.latency_memory` | `results/m4pro/latency/` |
| FastVAR and W8 on MPS, M4 Pro | `python -m bench.bench_torch --device mps --autocast fp16 --half --fastvar --runs 4 --warmup 1` (or `--w8`) | `results/v3/bench_mps_fixed.jsonl` |
| CLIP score over 150 MJHQ-30K prompts | `python -m eval.generate_torch --per_category 15`, then `eval.metrics` and `eval.stats` ([guide](docs/3.5_evaluation.md)) | `results/m4pro/quality/` |
| AWQ, prompt padding and other small changes | `experiments/` and `bench/bench.py` on the `mlx_mps_alt` branch | `results/m4pro/ablations/`, `results/quality_stats.json` |
| Swap usage, Metal kernels, guidance cutoff | `eval/swap_trace.py` and `eval/quality_benchmark.py` on the `ar-swap-optimization` branch | |

**CUDA traces.** The replay needs traces recorded on an NVIDIA GPU. They are too large for the repository (about
1.5 GB per configuration), so only their manifests are included, in `results/dumps/`. To record the four validation
prompts again, run `cuda/setup_env.sh` and `cuda/run_dumps.sh` on Linux and copy `results/dumps/` to the Mac
([guide](docs/3.1_reference_implementation.md)).

More detail: [validation](docs/3.1_reference_implementation.md), [optimization](docs/3.4_optimization.md),
[evaluation](docs/3.5_evaluation.md), [CUDA scripts](cuda/README.md).
