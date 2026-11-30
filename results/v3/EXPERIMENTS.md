# Round 3 (29–30 Nov 2026): NVIDIA integration, cross-platform validation, consolidation

All runs on the Apple M4 Pro (48 GB). NVIDIA results come from `cuda_transfer/` (RTX 4070 Laptop GPU, 8 GB). Commands are
given from the project root.

## 0. Package integration
- `shasum -a 256 -c SHA256SUMS`: the first copy of `results/dumps/cuda_fp32_fastvar/003.npz` had the right size but a
  zero-filled tail (truncated transfer). It was replaced by the user; after that, all 672 checksums passed.
- `python3 verify_package.py`: 16/16 checks passed.
- `./install.sh ../tinyhart`: 664 new files, 0 conflicts; `verify_package.py --project`: 27 checks, 0 failed,
  1 expected warning (Mac files changed since the NVIDIA snapshot: round-2 fixes).
- Before running anything we read the Mac-side scripts: `mac_validation.sh`, `crosscheck.py`, `common.py`,
  `generate_mac.py`, `make_figure.py`. On the Mac they run only upstream HART (`../hart`) and our `reference/mps_opts.py`;
  the third-party FastVAR fork is CUDA-only (`common.setup` asserts it).

## 1. Strict teacher-forced validation against official CUDA (`cuda/mac_validation.sh`, log `results/cuda/logs/mac_validation.log`)
Summary in `results/cuda/APPLE_VALIDATION.md` and in report Table `tab:xplat-validation`.
- **fp32.** MLX and MPS match official CUDA fp32 to rounding: KL ≤ 2e-8 and image ≥ 80 dB, the same as official CUDA vs
  upstream on the Mac CPU. With FastVAR: KL ≤ 9e-9, image ≥ 86 dB. Our FastVAR selects the official fork's tokens.
- **MLX fp16.** Within the official fp16 budget: logit rel 0.033/0.039 vs 0.033/0.039, KL 4.7e-3 vs 4.9e-3.
- **MPS fp16 (before fix): OUTSIDE budget.** Logit rel 0.152/0.181, KL 0.124, top-1 0.614, 33.7 dB. Pre-fix files are in
  `results/v3/mps_prefix/`.
  - The per-call profile matches the budget up to scale ~6, then grows ~4× faster.
  - `experiments/mps_fp16_ops.py` (random inputs) and `experiments/mps_fp16_attn_real.py` (real q/k/v captured on MPS,
    logits up to 1,213): MPS fp16 SDPA and matmul are as accurate as CPU fp16 (2e-4).
  - `experiments/mps_autocast_policy.py`: MPS autocast's op policy matches CUDA's.
  - **Cause.** Upstream's fp32 guards do not apply on MPS:
    - The RoPE classes (`FusedLlamaRotaryEmbedding2DWithPos`, `LlamaRotaryEmbedding1D`, `LlamaRotaryEmbedding`) map
      device type "mps" to "cpu" in `torch.autocast(device_type, enabled=False)`, so MPS autocast stays on and
      `inv_freq @ positions` runs in fp16.
    - `torch.cuda.amp.autocast(enabled=False)` (quantizer, context embedding) only disables CUDA autocast.
  - **Fix.** `reference/upstream_shim.py`, patch (d): wrap the RoPE forwards in `torch.autocast("mps", enabled=False)`,
    map `torch.cuda.amp.autocast(enabled=False)` to the MPS equivalent, and run the shim's area-interpolation matmul
    outside autocast. Applies to MPS only; fp32 is unaffected (re-run identical).
- **MPS after the fix** (re-run; summary regenerated):

  | check | rel 0–11 | rel 12–13 | KL | top-1 | PSNR min |
  |---|---|---|---|---|---|
  | fp16 autocast | 0.031 | 0.036 | 3.9e-3 | 0.875 | 38.5 |
  | fp16 weights | 0.041 | – | 5.6e-3 | 0.896 | 37.5 |
  | fp16 + FastVAR | 0.031 | 0.247 | 0.089 | 0.808 | 32.6 |

  The budgets are 0.033/0.039 and KL 4.9e-3 (fp16), and KL 0.30 / top-1 0.707 (FastVAR fp16).
- **MLX fp16 FastVAR: outside budget at the pruned scales** (KL 2.6, top-1 0.25), equally far from the official *fp32*
  FastVAR (`results/v3/parity_cuda_fp32_fastvar_mlx_float16_fastvar_strict.json`). Calls 0–11 are within budget.
  - Cause: MLX keeps the residual stream in fp16, so the top-K selection score is computed in fp16 and many boundary
    tokens flip. Upstream autocast keeps it in fp32.
  - Diagnostic option `Options.fastvar_fp32_residual` (off by default; validate flag `--fastvar_fp32_residual`) gives
    KL ≤ 0.33 vs official fp32 FastVAR and ≤ 0.21 vs official fp16 FastVAR. That is within budget.
  - Not adopted. The MLX FastVAR quality sets are statistically indistinguishable from the official FastVAR's (§3), and
    adopting it would invalidate all of them. Latency cost: §6.

## 2. MPS after the fix: benchmarks and quality sets (`scripts/run_mps_after_fix.sh`)
- Benchmarks (`results/v3/bench_mps_fixed.jsonl`, 4 runs + 1 warm-up):

  | config | after | before |
  |---|---|---|
  | fp16 | 9.84 s | 9.93 s |
  | fp16 weights | 9.51 s | 9.61 s |
  | fp16 weights + FastVAR | 6.58 s | 6.63 s |
  | W8 | 9.86 s | 10.00 s |
  | FastVAR + W8 | 6.78 s | 6.85 s |

  Pre-fix values are the last records in `v2/bench_mps.jsonl`.

  Unchanged within noise.
- `torch_mps_fp16` and `torch_mps_fp16_half_fastvar` quality sets regenerated (150 prompts each). Pre-fix images are in
  `results/v3/mps_prefix_images/`.

## 3. Cross-platform quality (`scripts/crossplatform_quality.py` -> `results/crossplatform_quality.json`)
- The CUDA sets are scored with the Mac metric code. Their features are moved to `results/v3/xplat_features/`, so that
  `eval/stats.py` (which bootstraps every set in `results/features` in sorted order) keeps reproducing the report's
  intervals. Mac-scored CUDA numbers match the NVIDIA side's (FID 151.60 vs 151.62; CLIP 26.214 vs 26.214).

## 4. FastVAR visual review across platforms (`results/fastvar_visual_crossplatform.json`)
- Protocol: 40 prompts sampled with `random.seed(7)` from the 150-prompt set. Each platform's baseline vs its own FastVAR,
  same seed, 360 px side by side. One session, one criterion, one unblinded rater.
- Clear artifacts: official CUDA 25/40, MLX 18/40, MPS 26/40. The MPS sets were regenerated after the fix and
  rated in a second pass; the pre-fix MPS images were rated 22/40, which indicates rater variability of about ±4.
- 23 of the 26 MPS "clear" prompts are also "clear" for the official code.
- 17 of the 18 MLX "clear" prompts are also "clear" for the official code.
- The round-2 count (10/40 on other prompts) used a stricter "clear".

## 5. Paper Figures 11–12 prompts (`scripts/run_paper_figs_mac.sh`)
- Configurations: torch_mps_fp16, torch_mps_fp16_half_fastvar, mlx_fp16, mlx_fp16_lowmem, mlx_fp16_fastvar,
  mlx_fast_lowmem, mlx_fast_lowmem_textw4, mlx_best_textfp16, mlx_best.
- Same protocol as CUDA: 2 warm-ups, 3 timed + 1 untimed run per prompt, bit-identity check.

## 6. fp32-residual FastVAR latency (`results/v3/bench_fp32res.jsonl`, same session, 6 runs)
- `mlx_fp16_fastvar`: 5.331 s. `mlx_fp16_fastvar_fp32res`: 5.339 s. No measurable cost.
- Recommended as the default for future work, once the MLX FastVAR quality sets are regenerated with it. Not adopted
  in this report (see §1).

## 7. Paper-prompt runs: throttling and contention
- During the first queue the battery reached 3%. macOS throttled the machine: MPS FastVAR went from 6.55 to 10.3 s
  from prompt 4 on, and MLX fp16 ran at about 15 s. The queue was stopped and the throttled runs were moved to
  `results/v3/throttled/`.
- `scripts/run_paper_figs_resume.sh` gates on AC power and ≥ 25% battery. Every resumed run is within noise of its
  benchmark, except MLX fp16, where decode doubled (likely background `mediaanalysisd`). It was re-run alone
  (pixel-identical). One prompt (fig11-4) was re-timed with `--ids` and merged, with a note in `run.json`.
- Final medians (s): CUDA 2.85 / FastVAR 2.11; MPS 9.82 / FastVAR 6.62; MLX fp16 8.78, low-mem 8.93, FastVAR 5.33,
  FastVAR low-mem 5.44, + W4 text 5.42, + W4 transformer 5.60, + both 5.57.
- All runs are bit-identical across repeats. The low-memory MLX configurations are pixel-identical to the defaults on
  all 10 prompts (fp16 and FastVAR).
- Visual: FastVAR artifacts on the curated paper prompts on every platform (flat backgrounds; close-up faces, see
  report Figure `fig:xplat-faces`). The NVIDIA package's text claiming only one faint artifact (fig12-2) is
  contradicted by the CUDA images themselves and was not carried into the report.

## 8. Figure 8
- Rebuilt by `scripts/make_report_assets.py` (`samples_figure`). Its picks are the first prompt of 5 categories in
  the intersection of all columns' image sets, so every cell is filled with a matched prompt and seed. It is split
  into recommended configurations (CUDA, MPS, MLX) and MLX ablations.

## 9. Report integration
- Report section 10 (`report/crossplatform.tex`; generated tables `report/generated/xplat_*.tex` and figures
  `report/figures/xplat_*.pdf` from `scripts/report_crossplatform.py`), Appendix A (NVIDIA tables, unchanged from
  `report/cuda/generated/`) and Appendix B (proposal audit). Final PDF: `report/main.pdf`, 33 pages, clean tectonic
  build (no undefined references, no overfull boxes), every page visually inspected.
- The NVIDIA-supplied sections (`report/cuda/*.tex`) are kept in the tree but superseded, not `\input`.
  - `apple_gpu_validation.tex` said "pending".
  - `quality_cross_platform.tex` said "FastVAR costs no measurable quality" without the visual evidence.
  - `paper_prompts.tex` claimed only one faint FastVAR artifact.
  - Its "Comparison with the Mac" used older Mac numbers.
- Corrections found during the final read-through:
  - The round-2 KID verdict wrongly said "every FastVAR configuration in both frameworks"; the post-fix MPS interval
    includes zero. It is now data-driven.
  - "Every stage faster on CUDA, token generation most" → 1.1× (decode) to 5× (text encoder).
  - Figure 8 / paper-figure captions now match their images.
  - The W8 excursion is labelled as chance, not a gain.

## 10. Proposal audit (report Appendix B)
Genuinely outstanding: benchmarks on the three team MacBooks (`scripts/run_team_bench.sh`), AWQ for the transformer,
the poster.
