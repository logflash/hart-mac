# Experiment log — round 2 (2026-11-29, afternoon)

Hardware: Apple M4 Pro MacBook Pro, 48 GB, 20-core GPU, macOS 27.2.1, **on battery** (Low Power Mode off,
no thermal warnings; every benchmark record stores power/thermal state). mlx 0.32.5, torch 2.15.0.
Code snapshot before this round: `results/v2/model.py.before`, `results/v2/pipeline.py.before`.

Prompt / seed sets
- Strict teacher-forced diagnostics: the 4 upstream fp32 reference dumps (`results/dumps/cpu_fp32/00{0..3}.npz`,
  validation prompts 0–3, seeds 0–3), MLX in fp32, every random draw and previous-scale latent injected.
- Visual iteration: the 10 validation prompts (one per MJHQ category, seeds 0–9), `experiments/side_by_side.py`.
- Paired quality: the MJHQ quality subset (15/category = 150, seeds = index), extended to 50/category = 500 for
  the key configurations.

## 0. Reproduction of reported results (`bench/bench.py --runs 6 --warmup 1`, `results/v2/bench_repro.jsonl`)
| variant | original (AC) | today (battery) | ratio vs fp16 today |
|---|---|---|---|
| fp16 | 8.81 s | 8.70 s | 1.000 |
| FastVAR | 5.34 s | 5.23 s | 0.601 |
| naive padding trim | 8.47 s | 8.33 s | 0.958 |
| stage-sparse F3L2 ≥27 | 8.12 s | 7.97 s | 0.916 |
| W8 | 9.14 s | 9.01 s | 1.035 |
| W4 | 9.12 s | 8.98 s | 1.032 |
All within 1.5 % absolute; all ratios within 0.5 pp. Default fp16 and FastVAR images are bit-identical to the
morning's quality-set images after all code changes below (3 prompts each checked).

## 1. Padding trim (`experiments/strict_diag.py --set trim`, `results/v2/diag_trim.json`)
New off-by-default options: `pad_keep` (keep real tokens + K evenly spaced pads incl. the last), `pad_bias`
(log-multiplicity key bias via `model.ATTN_KBIAS`; exact for the 300 identical unconditional tokens),
`head_full_max` (head condition = max over all 300 states). Sanity: keep-all + bias + head is bit-identical to base.
- Pad states are not duplicates: cosine to their mean 0.71–0.78 on average, min 0.17 (`ctx_states` of the dumps).
- Cause of the failure: **the padding states are informative conditioning tokens**, not filler. Restoring the head's
  full max changes nothing; keeping the last pad (the scale-0 sampling position) changes nothing; KL falls only as
  more pads are kept (max KL: K=0 8.9, K=1 7.1, K=8 2.0, K=32 0.49, K=64 0.066; fp16 precision noise ≈ 5.7e-3).
- K=64 / K=128 with bias: 8.80 / 8.79 s vs fp16 8.70 s (slower: the additive mask moves attention off the fastest
  unmasked SDPA path, +0.11 s at the final scale). **Verdict: no correct and faster trim exists; disabled.**

## 2. Stage-sparse attention (`--set sparse`, `--set sparse_scan`, `--set sparse_drop1`; `experiments/attn_mass.py`)
New off-by-default options: `sparse_first`, `sparse_local` (defaults reproduce the reported F3L2 pattern exactly),
`sparse_drop` (diagnostic single-stage drop).
- Every F/L/threshold variant: final-scale KL ≥ 0.71 (F8L3 ≥64) up to 10 (F3L4 ≥64); fp16 noise ≈ 3.6e-3.
- Non-monotone in the local window (L=10 dropping only the 16 tokens of the 4×4 stage: KL 15.5).
- Attention mass at the final scale (4 prompts, 24 layers, 512 queries): text 23 %, current 50 %, previous 19 %,
  middle stages 8 % total; per-token mass highest on the early image stages (attention sinks).
- Single-stage drops at the final scale: 2×2 0.013, **4×4 15.5**, 7×7 0.32, 12×12 0.20, 21×21 0.055,
  27×27 0.089, 36×36 0.13. The cheapest-per-key drop (21×21, 4.5 % of keys) saves < 1 % of time at 15× fp16 noise.
- **Verdict: not salvageable by pattern/threshold without fine-tuning; disabled. No new paired-quality run (no
  variant was promising); the reported F3L2 result stands (ΔKID +7.1e-3, ΔCLIP −1.28, CIs exclude 0).**

## 3. Weight-only quantization (`experiments/quant_microbench.py`, `results/v2/quant_microbench.json`)
- Quantized GEMM vs fp16 at HART's shapes: 0–30 % faster for ≤ 288 rows (bandwidth-bound early scales),
  6–10 % slower for ≥ 512 rows (compute-bound, dequantization inside the kernel); W8 ≈ W4 → dequant, not bits.
- One-off dequantization of a layer's four weights ≈ 1.1 ms, vs a 5.7 ms/layer quantized-GEMM penalty at 8,192 rows.
- New opt-in `quant_jit_rows=512` (`JITDequantLinear`): int4 weights resident; quantized GEMM below 512 rows,
  just-in-time dequantized weight + fp16 GEMM above. Images bit-identical to W4.
- Result: 8.80 s (W4 8.98 s, fp16 8.70 s); MLX peak 11.85 GB (fp16 12.83 GB). **W4 memory at ≈ fp16 speed (+1.1 %).**
  It cannot be faster than fp16: the large scales are compute-bound in fp16 already.

## 4. Best configuration per framework vs its fp16 baseline (same session, battery; `bench_repro.jsonl`, `bench_mps.jsonl`)
| framework | configuration | latency | footprint |
|---|---|---|---|
| MLX | fp16 baseline | 8.70 s | 38.5 GB |
| MLX | FastVAR + low-memory (`mlx_fast_lowmem`) | 5.38 s (1.62×) | 11.5 GB |
| MLX | + W4 transformer (JIT dequant) + W4 text (`mlx_best`) | 5.45 s (1.60×) | 8.3 GB |
| PyTorch MPS | fp16 autocast, fp32 weights (upstream CUDA recipe) | 9.93 s | 22.1 GB |
| PyTorch MPS | fp16 weights | 9.61 s | 17.9 GB |
| PyTorch MPS | fp16 weights + FastVAR (`reference/mps_opts.py`) | 6.63 s (1.50×) | 21.2 GB |
| PyTorch MPS | fp16 weights + W8 (int8pack_mm) | 10.00 s | 19.1 GB (no saving) |
| PyTorch MPS | fp16 weights + FastVAR + W8 | 6.85 s | 19.1 GB |
FastVAR cross-check: the PyTorch patch (CPU fp32 dump `results/dumps/cpu_fp32_fastvar`) vs MLX FastVAR, strict:
prompts 1, 3 KL ≈ 3e-9; prompts 0, 2 KL 1.6e-4 / 6.7e-3 at the pruned scales only (near-tied pruning scores
select a few different tokens), top-1 ≥ 99.4 %. Running the published FastVAR code itself was not permitted in
this session (sandbox policy), so the diff against csguoh/FastVAR remains open.

## 5. Diffusion baselines (`bench_baselines.jsonl`)
| model | setting | latency | footprint |
|---|---|---|---|
| Core ML SDXL base (Apple precompiled, Swift CLI) | 1024², 20 steps, cpuAndGPU | 49.5 s | 4.2 GB* |
| Core ML SDXL base | 1024², 20 steps, all (ANE allowed) | 49.1 s | 4.2 GB* |
| FLUX.1-schnell (DiffusionKit 0.5.2, mlx 0.17.3, bf16) | 1024², 4 steps | 68.4 s | 42.0 GB |
| FLUX.1-schnell | 512², 4 steps | 34.6 s | 38.7 GB |
*Core ML maps weights from files; file-backed pages are not in the process physical footprint (under-count).

## 6. AWQ for the text encoder (`experiments/awq_text.py`, `awq_text.json`)
mlx-lm AWQ (W4, group 64), calibrated on 80 HART-shaped prompts disjoint from the eval sets, vs RTN W4:
real-token cosine min 0.869 (AWQ) vs 0.884 (RTN); scale-1 KL 0.45 vs 0.44; later scales slightly worse.
**AWQ gives no fidelity gain over RTN here.** fp16 text encoder: KL ≤ 3.2e-4.
AWQ for the HART transformer was not attempted: one RMSNorm weight feeds both the attention and the MLP (scales
cannot be folded per branch), RTN-W4 already shows no measurable quality change, and W4 brings no speed gain.

## 7. Image quality at larger N (`eval.generate`, `eval.generate_torch`, `eval.metrics score`, `eval.stats`)
Prompt/seed set: `eval.prompts.quality_set(per_category)`, the first N per MJHQ category; per-prompt seed = prompt index,
identical for all variants. KID against a fixed 2,000-image MJHQ reference subsample (seed 0), paired bootstrap
(1,000 draws) over prompts; CLIP ViT-L/14 paired per prompt.

MPS best vs MPS fp16-autocast baseline (N = 150; `results/quality_stats_mps.json`):
```
.venv-ref/bin/python -m eval.generate_torch --per_category 15 --half --fastvar
.venv-ref/bin/python -m eval.metrics score results/images/torch_mps_fp16_half_fastvar
.venv-ref/bin/python -m eval.stats --base torch_mps_fp16 --out quality_stats_mps.json --only torch_mps_fp16_half_fastvar
```
| config | N | ΔKID×10³ [95% CI] | ΔCLIP [95% CI] |
|---|---|---|---|
| MPS fp16 weights + FastVAR | 150 | −1.14 [−2.22, −0.05] | +0.01 [−0.33, +0.36] |
No degradation detected. KID is lower, with an interval whose upper edge (−0.05) barely excludes zero. With
about ten simultaneous comparisons this is not claimed as an improvement; MLX FastVAR points the same way
(−0.95 [−2.16, +0.25]).

Seed-noise calibration for the per-prompt "failure" ranking: a pure seed change (`mlx_fp16_seedoff1000` vs `mlx_fp16`,
N = 150) gives paired per-prompt ΔCLIP with sd 2.5, worst −8.3, and 2.7 % of prompts below −5. Large single-prompt CLIP
drops are therefore expected from sample variance alone; failure cases are judged visually.

MLX at N = 500 (`eval.generate --variant <v> --per_category 50`, then `eval.metrics score`, `eval.stats`;
`results/quality_stats.json`, base `mlx_fp16`):
| config | N | latency | footprint | ΔKID×10³ [95% CI] | ΔCLIP [95% CI] |
|---|---|---|---|---|---|
| FastVAR (= FastVAR + low-mem images) | 500 | 5.38 s | 11.5 GB | −1.29 [−1.89, −0.67]* | −0.04 [−0.21, +0.12] |
| + W4-JIT transformer (`mlx_best_textfp16`) | 500 | 5.50 s | 10.5 GB | −1.30 [−2.21, −0.38]* | −0.14 [−0.40, +0.09] |
| + W4 text encoder (`mlx_fast_lowmem_textw4`) | 500 | 5.46 s | 9.3 GB | −1.43 [−2.12, −0.64]* | −0.19 [−0.43, +0.06] |
| + both (`mlx_best`) | 500 | 5.45 s | 8.3 GB | −1.28 [−2.30, −0.22]* | −0.44 [−0.70, −0.16]* |
Latencies: `bench_repro.jsonl` (FastVAR + low-mem, both) and `bench_ablation.jsonl` (the two ablations; "both" = 5.49 s
there). The two ablation variants were added to `bench/bench.py` for this test.
**Neither 4-bit component alone changes CLIP detectably; together they cost ~0.4 CLIP (CI excludes 0).** Recommended
16 GB configuration: FastVAR + low-mem + W4 text (9.3 GB). KID is lower for every FastVAR configuration (both
frameworks); see §9: this coincides with visible artifacts and is not read as an improvement.

## 8. fp16 overflow in the residual diffusion → all-black images (found and fixed)
Found by scanning every image set for constant images: `mlx_fp16_fastvar` logo/ef146576… (1/500) and
`torch_mps_fp16_half_fastvar` plants/2322961d… (1/150). No other set (14 sets, ~3,900 images) had one.
Trace (record dict of `Pipeline.generate`, probes on `DiffMLP`): all scales and the diffusion conditioning are finite.
At the 7th of 8 IDDPM steps the variance-interpolation output v is up to 10.9 (expected [−1, 1]), so
log σ² = f·max + (1−f)·min with f = (v+1)/2 extrapolates to ≈ +32, and the noise term reaches ≈ 1e7. The next MLP input
`x.astype(float16)` overflows (max |x| 64,736 → inf in `input_proj`) → NaN eps → NaN tokens → the VAE spreads NaN → black.
fp32 is unaffected (the last step clips x0 to [−1, 1] and adds no noise).
Fix: clamp only the MLP input to ±1e3 in fp16 (`mlx_hart/pipeline.py::_diffuse`; `reference/mps_opts.py::_clamp_diffusion_input`,
installed by default). The sampler keeps its fp32 x, so outputs are bit-identical whenever |x| ≤ 1e3 (verified on 3 stored
FastVAR images; typical |x| < 10). A clamp at 6e4 was insufficient (the overflow happens inside `input_proj`).
Both images were regenerated (resumable generators) and the sets re-scored; the black originals are in
`results/v2/nan_quarantine/`.
Second bug found on the way: `eval/metrics.py` cached Inception features keyed on file names only, so the regenerated
image kept its stale features; the cache now also checks modification times.

## 9. Visual review
* FastVAR, random prompts (`results/v2/fastvar_visual_count.json`): 40 prompts drawn with `random.seed(7)` from
  `quality_set(50)`; fp16 vs FastVAR side by side at 300 px plus full-res spot checks; one unblinded rater (Claude).
  10/40 clear artifacts (25 %, Wilson 95 % CI 14–40 %), 6 mild, 24 none. Artifacts: blocky/streaky texture in smooth
  regions (white or flat backgrounds, skin, uniform areas). Textured photographic scenes are unaffected.
  Our MLX FastVAR was re-read against `baselines/FastVAR/HART/hart/modules/networks/fastvar_{utils,basic}.py` (read, not
  executed): same score (squared deviation from the scale mean), per-branch re-selection, scale-36 attention/FFN cache
  restored with area interpolation, 50 %/75 % at 48/64. The independent PyTorch version shows the same artifacts.
  Report figure: `report/figures/fastvar_artifacts.pdf` (random.seed(1), art/fashion/logo/indoor).
* Smallest configuration (FastVAR + both W4): worst paired-CLIP prompts in `report/figures/failures.pdf`. Seed-noise
  calibration: per-prompt ΔCLIP sd 3.1 and 6.8 % < −5 (vs 2.5 and 2.7 % for a pure seed change). The images show lost
  prompt elements (maple leaf and golfer; the lemon's leaf) from the W4 text encoding, plus FastVAR texture artifacts.

## 10. Team benchmark script, end to end on this machine (`zsh scripts/run_team_bench.sh 6`)
First attempt (`results/v2/team_bench_firstattempt.jsonl`) exposed two bugs: zsh dropped the empty "" element of the
MPS flag array (the MPS baseline never ran), and `--cache_limit_gb 2` overrode the low-memory variants' own limit of 0
(mlx_best footprint 10.3 GB instead of 8.3 GB). Fixed: quoted array expansion; `bench.py --cache_limit_gb` is now a cap
(min with the variant's own limit). Also added `mlx_fast_lowmem_textw4`. Rerun (`results/machines/Mac-127_Apple_M4_Pro.jsonl`):
| variant | latency | earlier | Δ | footprint | earlier |
|---|---|---|---|---|---|
| mlx_fp16 | 8.97 | 8.70 | +3.1 % | 14.9* | 38.5 |
| mlx_fp16_fastvar | 5.47 | 5.23 | +4.6 % | 15.0* | 38.6 |
| mlx_fast_lowmem | 5.51 | 5.46 | +1.0 % | 11.5 | 11.5 |
| mlx_fast_lowmem_textw4 | 5.40 | 5.46 | −1.1 % | 9.3 | 9.3 |
| mlx_best | 5.43 | 5.49 | −1.2 % | 8.3 | 8.3 |
| torch_mps_fp16 | 9.87 | 9.93 | −0.5 % | 21.1 | 22.1 |
| torch_mps_fp16_half_fastvar | 6.60 | 6.63 | −0.4 % | 20.9 | 21.2 |
*capped MLX cache (2 GB) by design on the team script; latency unaffected. Battery power throughout.
Not run: CUDA reference (no NVIDIA GPU), other team MacBooks (not accessible from this session).
