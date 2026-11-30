"""Consolidated results table for the README (markdown), from existing result files only.

Quality uses the same 150 MJHQ-30K prompts for every row (the CUDA sets have 150; MLX sets with 500 images are
restricted to these 150), all scored by the Mac metric code: FID (clean-fid features vs. all 30k MJHQ images), KID
(unbiased, fixed 2,000-image reference subsample, as eval/stats.py), CLIP (ViT-L/14).

  .venv-ref/bin/python scripts/readme_table.py
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from crossplatform_quality import SETS, load_feats  # noqa: E402

R = os.path.join(ROOT, "results")


def jl(p):
    out = {}
    for line in open(p):
        if line.strip():
            r = json.loads(line)
            if "stages" in r:
                out[r["variant"]] = r
    return out


def fid150(key, common, ref_mu, ref_cov):
    from cleanfid.fid import frechet_distance
    f = load_feats(SETS[key][0])
    X = np.stack([f[i] for i in sorted(set(f) & common)])
    return frechet_distance(X.mean(0), np.cov(X, rowvar=False), ref_mu, ref_cov), len(X)


def main():
    q = json.load(open(os.path.join(R, "crossplatform_quality.json")))["sets"]
    common = set(load_feats("cuda__images__cuda_fp16_half"))
    ref = np.load(os.path.join(R, "features", "mjhq30k_all.npz"), allow_pickle=True)["feats"]
    mu, cov = ref.mean(0), np.cov(ref, rowvar=False)
    cu = jl(os.path.join(R, "cuda", "bench.jsonl"))
    mps = jl(os.path.join(R, "v3", "bench_mps_fixed.jsonl"))
    rep = jl(os.path.join(R, "v2", "bench_repro.jsonl"))
    abl = jl(os.path.join(R, "v2", "bench_ablation.jsonl"))
    base = jl(os.path.join(R, "v2", "bench_baselines.jsonl"))
    orig = jl(os.path.join(R, "bench.jsonl"))
    t = lambda r: r["stages"]["total"]["median"]
    cudat = lambda r: t(r) - r["stages"]["text_load"]["median"]
    rows = [
        ("CUDA FP16", cudat(cu["cuda_fp16_half_offload"]), f"{cu['cuda_fp16_half_offload']['torch_peak_allocated_gb']:.1f}†", "cuda_fp16"),
        ("CUDA FastVAR", cudat(cu["cuda_fp16_half_fastvar_offload"]), f"{cu['cuda_fp16_half_fastvar_offload']['torch_peak_allocated_gb']:.1f}†", "cuda_fastvar"),
        ("MPS FP16", t(mps["torch_mps_fp16"]), f"{mps['torch_mps_fp16']['footprint_peak_gb']:.1f}", "mps_fp16"),
        ("MPS FastVAR (fp16 weights)", t(mps["torch_mps_fp16_half_fastvar"]), f"{mps['torch_mps_fp16_half_fastvar']['footprint_peak_gb']:.1f}", "mps_half_fastvar"),
        ("MLX FP16", t(rep["mlx_fp16"]), f"{rep['mlx_fp16']['footprint_peak_gb']:.1f} (10.4 low-mem.)", "mlx_fp16"),
        ("MLX FastVAR", t(rep["mlx_fp16_fastvar"]), f"{rep['mlx_fp16_fastvar']['footprint_peak_gb']:.1f} ({rep['mlx_fast_lowmem']['footprint_peak_gb']:.1f} low-mem.)", "mlx_fastvar"),
        ("MLX FastVAR + W4 text", t(abl["mlx_fast_lowmem_textw4"]), f"{abl['mlx_fast_lowmem_textw4']['footprint_peak_gb']:.1f}", "mlx_fastvar_textw4"),
        ("MLX FastVAR + both W4", t(rep["mlx_best"]), f"{rep['mlx_best']['footprint_peak_gb']:.1f}", "mlx_fastvar_bothw4"),
        ("Core ML SDXL (1024², 20 steps)", t(base["coreml_sdxl_base_1024_20step_cpuAndGPU"]), f"{base['coreml_sdxl_base_1024_20step_cpuAndGPU']['footprint_peak_gb']:.1f}‡", None),
        ("MLX FLUX.1-schnell (1024², 4 steps)", t(base["flux_schnell_1024_4step"]), f"{base['flux_schnell_1024_4step']['footprint_peak_gb']:.1f}", None),
        ("SDXL-Turbo (512², 1 step)", t(orig["sdxl_turbo_512_1step"]), f"{orig['sdxl_turbo_512_1step']['footprint_peak_gb']:.1f}", "sdxl_turbo"),
    ]
    print("| Implementation | Latency (s) ↓ | Peak memory (GB) ↓ | FID ↓ | KID ×10³ ↓ | CLIP ↑ |")
    print("|---|---|---|---|---|---|")
    for lab, lat, mem, k in rows:
        if k:
            fid, n = fid150(k, common, mu, cov)
            assert n == 150 and q[k]["n"] == 150, (k, n)
            qual = f"{fid:.1f} | {1e3 * q[k]['kid']:.2f} | {q[k]['clip']:.2f}"
        else:
            qual = "N/A | N/A | N/A"
        print(f"| {lab} | {lat:.2f} | {mem} | {qual} |")


if __name__ == "__main__":
    main()
