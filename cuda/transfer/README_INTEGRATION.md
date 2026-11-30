# cuda_transfer: NVIDIA CUDA reference track → Mac project

This package carries everything the NVIDIA (CUDA) side of the project produced:
- the four official-CUDA reference folders for teacher-forced validation;
- the scripts that validate MPS and MLX against them;
- the complete NVIDIA results (benchmarks, cross-checks, quality metrics, MJHQ images, FastVAR diagnostics);
- the HART paper Figure 11–12 reproductions;
- insertion-ready LaTeX sections.

It adds files only. No existing Mac file is replaced, and `install.sh` refuses to overwrite anything.

## 1. What is where

The `tinyhart/` folder of the package mirrors your project root `tinyhart/`. Every file goes to the same relative
path. All of these directories are new in the Mac project.

| package path → project path | contents |
|---|---|
| `tinyhart/results/dumps/cuda_fp32/` | official CUDA HART, strict fp32 (TF32 off): `000–003.npz` (114 arrays each, same format as `results/dumps/cpu_fp32`), PNGs, `manifest.json` |
| `tinyhart/results/dumps/cuda_fp16/` | official CUDA HART, upstream `sample.py` precision (fp32 weights + fp16 autocast) |
| `tinyhart/results/dumps/cuda_fp32_fastvar/` | official FastVAR fork, fp32 (in-memory one-token fix of the fork's SDPA branch; recorded in the manifest) |
| `tinyhart/results/dumps/cuda_fp16_fastvar/` | official FastVAR fork, fp32 weights + fp16 autocast, flash-attn |
| `tinyhart/cuda/` | CUDA-track code. Mac-side: `mac_validation.sh`, `crosscheck.py` (+ `common.py`, `dump_cuda.py`), `summarize_mac.py`, `make_latex.py`, `fastvar_selection_diag.py`. NVIDIA-side (for reproducibility): `setup_env.sh`, `dump_cuda.py`, `bench_cuda.py`, `generate_cuda.py`, `score_cuda.py`, `run_*.sh`, `summarize.py`, `prompt_manifest.py`, `build_transfer.py`, `managed_alloc.cpp`. Docs: `cuda/README.md` |
| `tinyhart/paper_figs/` | Figure 11–12 code: `prompts.py`, `generate_cuda.py`, `generate_mac.py`, `extract_paper.py`, `make_figure.py`, `summarize.py` |
| `tinyhart/results/cuda/` | NVIDIA results (see §5) |
| `tinyhart/results/paper_figs/` | Figure 11–12 outputs: `prompts.json`, CUDA images + `run.json`, the paper's panels, `comparison*.png`, `latency.md/.csv`, `README.md` |
| `tinyhart/report/cuda/` | LaTeX sections, `generated/` tables and macros, `figures/` (see §4) |

Package root:
- `MANIFEST.json`: every file with size and SHA-256; repository commits; checkpoint revisions and hashes; environments; experiment configurations; hashes of the Mac files the scripts use.
- `SHA256SUMS`: the same checksums in `shasum` format.
- `env/`: Linux lock files, the kernel build record, and the Mac environment requirements.
- `install.sh` and `verify_package.py`: installation and verification.

Not included: model checkpoints, datasets, virtual environments, compiled binaries, and any existing Mac file.

## 2. Requirements on the Mac

Everything below already exists in the Mac project. Nothing new needs to be installed.

* **Environments.** `.venv` (MLX) and `.venv-ref` (PyTorch 2.15 + transformers 4.42.2); see `env/mac_environments.md`.
* **Checkpoints.** `checkpoints/` (`hart-0.7b-1024px`, `Qwen2-VL-1.5B-Instruct`, `mlx/`, `MJHQ-30K/meta_data.json`). `MANIFEST.json` lists their SHA-256 hashes.
* **Upstream HART.** The checkout at `../hart` (`mit-han-lab/hart` @ `e28a41f`), as the runtime shim already expects.

## 3. Install and verify

```bash
tar xzf cuda_transfer.tar.gz && cd cuda_transfer
shasum -a 256 -c SHA256SUMS --quiet          # archive transferred intact
python3 verify_package.py                    # package complete (dumps, results, images, LaTeX, scripts)
./install.sh ~/path/to/tinyhart --dry-run    # lists new / identical / conflicting files; copies nothing
./install.sh ~/path/to/tinyhart              # copies, never overwrites, then runs verify_package.py --project
```

`verify_package.py --project` checks the installed copy, then the dependencies:
- the Mac files the scripts import (and whether they are the versions the results were produced against);
- `../hart` and the checkpoints;
- that `.venv` and `.venv-ref` import every module the scripts need, and that the entry points start.

## 4. Report integration (LaTeX)

The sections live in `report/cuda/` and compile with the existing preamble: booktabs, graphicx, xcolor, listings,
`\code`, and the existing bibliography keys. This was checked by building `main.tex` with tectonic 0.17.0 and the
sections inserted. To include everything, add one line to `report/main.tex`, for example before
`\section{Discussion}`:

```latex
\input{cuda/cuda_all}
```

That gives `\section{NVIDIA CUDA reference track}` with six subsections. Each file can also be `\input` on its own
inside an existing section. Each one starts at `\subsection` level and loads its own macros (`\providecommand`,
prefix `\Cuda…`, no clashes with `generated/macros.tex`).

| file | subsection | label |
|---|---|---|
| `hardware_software.tex` | NVIDIA reference platform, software and text-encoder offloading | `sec:cuda-platform` |
| `cuda_validation.tex` | CUDA reference and numerical agreement | `sec:cuda-validation` |
| `cuda_performance.tex` | CUDA latency and memory: HART and FastVAR | `sec:cuda-perf` |
| `quality_cross_platform.tex` | Image quality across CUDA, MPS and MLX | `sec:cuda-quality` |
| `paper_prompts.tex` | Reproducing the HART paper's Figure 11–12 prompts | `sec:cuda-paper` |
| `apple_gpu_validation.tex` | Remaining direct Apple-GPU validation | `sec:cuda-apple` |

Every number comes from `report/cuda/generated/`, which `python -m cuda.make_latex` writes from the raw results.
The sections refer to the existing `sec:validation` and `sec:quality` labels.

After the Mac runs (§6, §7), regenerate from the project root:
```bash
.venv-ref/bin/python -m cuda.summarize_mac   # -> report/cuda/generated/apple_validation_table.tex (replaces "pending")
.venv-ref/bin/python -m cuda.make_latex      # tables/figures pick up MPS and MLX paper-prompt columns
```

## 5. NVIDIA results included (`results/cuda/`, `results/paper_figs/`)

| file / folder | contents |
|---|---|
| `SUMMARY.md` | every table in one place (machine, dumps, cross-checks, latency, memory, OOMs, quality, paired CIs, drift) |
| `bench.jsonl` | raw benchmark records: stage medians/p10/p90, per-scale times, peak memory per phase and stage (PyTorch allocated / reserved, NVML), load and first generation, cached-prompt and untimed passes, machine and GPU state, OOM records |
| `logs/` | raw console logs of every queue (dumps, cross-checks, benchmarks, quality). `mlx_validate.log` is an aborted attempt to run the MLX validation on Linux (out of host RAM); it produced no results |
| `crosscheck/*.json` | teacher-forced, stage-by-stage agreement per prompt (`<reference>__<device>_<config>[_strict]`) |
| `fastvar_diag/` | FastVAR pivotal-token selections (masks and boundary score gaps) of the official fork and the Mac re-implementation, plus their comparison |
| `images/<config>/` + `<config>.json` | generated MJHQ-30K quality sets (3 × 150 PNG) and their generation settings |
| `quality.jsonl`, `quality_stats.json`, `metric_drift.json`, `clip_scores/`, `features/` | FID/KID/CLIP, KID CIs and paired ΔKID/ΔCLIP CIs against the Mac sets, metric device drift, per-image CLIP, Inception features |
| `mjhq_prompts.json` | MJHQ prompt manifest: the 10 validation prompts (dumps, benchmarks) and 150 quality prompts with ids, categories, seeds, selection rule and all generation settings |
| `samples/`, `generation_times.jsonl`, `checksums.json` | first image of each benchmark variant, generation times, checkpoint hashes |
| `APPLE_VALIDATION.md` | Apple-GPU validation table (all "pending" until §6 has run) |
| `results/paper_figs/` | Figure 11–12 prompts (`prompts.json`: full texts, figure/example ids, seeds), CUDA images, the paper's panels, comparison figures, latency |

## 6. Strict teacher-forced validation on the Apple GPU (MPS and MLX vs. CUDA)

One command runs all eight checks (fp32 and fp16, each with and without FastVAR, MLX and MPS), then tabulates them:

```bash
cuda/mac_validation.sh            # or: cuda/mac_validation.sh mlx | mps
```

These are the exact commands it runs, from the project root:

```bash
# MLX on the Apple GPU (unmodified mlx_hart/validate.py)
.venv/bin/python -m mlx_hart.validate --ref results/dumps/cuda_fp32 --dtype float32 --strict
.venv/bin/python -m mlx_hart.validate --ref results/dumps/cuda_fp16 --dtype float16 --strict
.venv/bin/python -m mlx_hart.validate --ref results/dumps/cuda_fp32_fastvar --dtype float32 --fastvar --strict
.venv/bin/python -m mlx_hart.validate --ref results/dumps/cuda_fp16_fastvar --dtype float16 --fastvar --strict
# upstream PyTorch on MPS through the existing runtime shim (Mac FastVAR = reference/mps_opts.py)
.venv-ref/bin/python -m cuda.crosscheck --device mps --ref results/dumps/cuda_fp32 --impl upstream --precision fp32 --strict
.venv-ref/bin/python -m cuda.crosscheck --device mps --ref results/dumps/cuda_fp16 --impl upstream --precision fp16 --strict
.venv-ref/bin/python -m cuda.crosscheck --device mps --ref results/dumps/cuda_fp32_fastvar --impl macfastvar --precision fp32 --strict
.venv-ref/bin/python -m cuda.crosscheck --device mps --ref results/dumps/cuda_fp16_fastvar --impl macfastvar --precision fp16 --strict
.venv-ref/bin/python -m cuda.summarize_mac
```

**Outputs.** All outputs use new names, so nothing existing is overwritten:
- MLX: `results/parity_cuda_*_mlx_*_strict.json`, plus `mlx_<dtype>_<seed>.png` written into each dump folder;
- MPS: `results/cuda/crosscheck/cuda_*__mps_*_strict.json`;
- summary: `results/cuda/APPLE_VALIDATION.md` and `report/cuda/generated/apple_validation_table.tex`;
- log: `results/cuda/logs/mac_validation.log`.

**Acceptance criteria.** These are the NVIDIA-side strict budgets, the difference between two correct runs. The
summary table shows them next to each result.
* **fp32.** Logit relative error ≈ 7e-5 (official CPU vs. CUDA), KL ≪ 1e-6, image PSNR ≳ 80 dB.
* **fp16.** Within the official fp16 budget: logit ≈ 3.9e-2, KL ≈ 4.9e-3, image 37–43 dB.
* **FastVAR.** Judge sampling calls 0–11 (the table splits them out). The two pruned scales can show isolated
  pivotal-token flips at rounding-level score ties, and many in fp16.
  * NVIDIA side: one flip at a 6.4e-7 relative gap made calls 12–13 reach 3.8e-2.
  * To confirm a flip on the Mac:
    `.venv-ref/bin/python -m cuda.fastvar_selection_diag --impl macfastvar --device mps --ref results/dumps/cuda_fp32_fastvar --seed <s>`.
  * Then compare against the same seed of the official fork, recorded on CUDA in `results/cuda/fastvar_diag/`.

## 7. Paper-prompt comparison on the Mac

```bash
.venv-ref/bin/python -m paper_figs.generate_mac --variant torch_mps_fp16
.venv-ref/bin/python -m paper_figs.generate_mac --variant torch_mps_fp16_fastvar
.venv/bin/python     -m paper_figs.generate_mac --variant mlx_fp16
.venv/bin/python     -m paper_figs.generate_mac --variant mlx_fp16_fastvar
.venv-ref/bin/python -m paper_figs.make_figure && .venv-ref/bin/python -m paper_figs.summarize
```

**Protocol.** These run the same ten prompts and seeds as the CUDA runs: 2 warm-ups, 3 timed runs per prompt, 1
untimed run, and a determinism check. The outputs go to sibling folders (`results/paper_figs/<variant>/`), and the
figure and latency tables pick them up automatically.

**Status.** `generate_mac.py` was smoke-tested on Linux, where its PyTorch path ran end to end on CPU. It has not yet
run on Apple hardware.

**Comparing latency.** Mac rows keep the text encoder resident. Compare them with the CUDA `total − text_load`.

## 8. Things to know when comparing

* **8 GB GPU.** No configuration fits on the 8 GB RTX 4070 Laptop GPU with the text encoder resident next to HART.
  The OOM records are in `bench.jsonl`. The CUDA benchmarks therefore copy the text-encoder weights to the GPU per
  prompt (`text_load`, 0.30 s), which is included in the totals and also reported separately.
* **Managed memory.** The fp32 references were recorded on CUDA managed memory because the working set (~9.5 GB)
  exceeds 8 GB. Their outputs are bit-identical to the plain allocator's.
* **FastVAR attention.** The official FastVAR fork requires flash-attn; official HART uses PyTorch SDPA. Standard HART
  runs at the same speed on either backend.
* **Seeds across devices.** The same seed gives different images on CUDA, MPS and MLX, because each device has its
  own random streams. Image comparisons across devices are distributional; numerical parity uses the
  teacher-forced dumps.
* **Free-running vs. strict.** Free-running (non-strict) parity amplifies rounding by about 2.7× per scale, through
  HART's low-temperature Gumbel-softmax. Use `--strict`.
* **Reproducing the NVIDIA side.** See `cuda/README.md`, `cuda/setup_env.sh` and the `env/` lock files. The NVIDIA
  scripts need an NVIDIA GPU and are not meant to run on the Mac.
