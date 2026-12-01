"""Unified image-quality table across NVIDIA CUDA, PyTorch MPS and MLX (one metric stack, one reference subset).

Every set is scored by the Mac metric code (eval/metrics.py: clean-fid Inception features, OpenAI CLIP ViT-L/14), so
CUDA, MPS and MLX numbers come from identical code and package versions. KID uses the same fixed 2,000-image MJHQ-30K
reference subsample as eval/stats.py (default_rng(0).choice, first draw). All comparisons are restricted to the
prompts the two sets share (the 150-prompt quality set unless stated) and are paired by prompt.

  .venv-ref/bin/python -m eval.metrics score results/cuda/images/cuda_fp16_half ...   # once, caches features/CLIP
  mv results/features/cuda__* results/v3/xplat_features/features/; mv results/clip_scores/cuda__* .../clip_scores/
  .venv-ref/bin/python scripts/crossplatform_quality.py                               # -> results/crossplatform_quality.json
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from eval.stats import KID  # noqa: E402

R = os.path.join(ROOT, "results")
# CUDA sets are featurized by eval/metrics.py like any other set, then moved here so that eval/stats.py (which
# bootstraps every set in results/features in sorted order) keeps reproducing the existing report numbers.
XDIR = os.path.join(R, "v3", "xplat_features")


def _find(sub, name, ext):
    for base in (os.path.join(R, sub), os.path.join(XDIR, sub)):
        p = os.path.join(base, f"{name}.{ext}")
        if os.path.exists(p):
            return p
    return None


def load_feats(name):
    z = np.load(_find("features", name, "npz"), allow_pickle=True)
    ids = [os.path.splitext(os.path.basename(f))[0] for f in z["files"]]
    return dict(zip(ids, z["feats"]))
B = 1000

# set name -> (features / clip-score name, platform, label)
SETS = {
    "cuda_fp16": ("cuda__images__cuda_fp16_half", "CUDA", "official HART, fp16 weights (SDPA)"),
    "cuda_fp16_flash": ("cuda__images__cuda_fp16_half_flash", "CUDA", "official HART, fp16 weights (flash-attn)"),
    "cuda_fastvar": ("cuda__images__cuda_fp16_half_fastvar", "CUDA", "official FastVAR fork, fp16 weights"),
    "mps_fp16": ("images__torch_mps_fp16", "MPS", "upstream on MPS, fp16 autocast"),
    "mps_half_fastvar": ("images__torch_mps_fp16_half_fastvar", "MPS", "fp16 weights + FastVAR"),
    "mlx_fp16": ("images__mlx_fp16", "MLX", "MLX fp16"),
    "mlx_fp32": ("images__mlx_fp32", "MLX", "MLX fp32"),
    "mlx_bf16": ("images__mlx_bf16", "MLX", "MLX bf16"),
    "mlx_fastvar": ("images__mlx_fp16_fastvar", "MLX", "MLX FastVAR"),
    "mlx_fastvar_textw4": ("images__mlx_fast_lowmem_textw4", "MLX", "FastVAR + W4 text encoder"),
    "mlx_fastvar_w4": ("images__mlx_best_textfp16", "MLX", "FastVAR + W4 transformer"),
    "mlx_fastvar_bothw4": ("images__mlx_best", "MLX", "FastVAR + both W4"),
    "mlx_w4": ("images__mlx_fp16_w4", "MLX", "W4 transformer"),
    "mlx_w8": ("images__mlx_fp16_w8", "MLX", "W8 transformer"),
    "mlx_textw4": ("images__mlx_fp16_textw4", "MLX", "W4 text encoder"),
    "mlx_sparse": ("images__mlx_fp16_sparse", "MLX", "stage-sparse attention"),
    "mlx_seedoff": ("images__mlx_fp16_seedoff1000", "MLX", "fp16, other seeds (seed noise)"),
    "sdxl_turbo": ("images__sdxl_turbo_512_1step", "other", "SDXL-Turbo 512^2, 1 step"),
}
# (variant, baseline): each platform's optimizations vs its own baseline, then platform vs platform
PAIRS = [("cuda_fastvar", "cuda_fp16"), ("cuda_fp16_flash", "cuda_fp16"),
         ("mps_half_fastvar", "mps_fp16"),
         ("mlx_fastvar", "mlx_fp16"), ("mlx_fastvar_textw4", "mlx_fp16"), ("mlx_fastvar_w4", "mlx_fp16"),
         ("mlx_fastvar_bothw4", "mlx_fp16"), ("mlx_w4", "mlx_fp16"), ("mlx_w8", "mlx_fp16"),
         ("mlx_textw4", "mlx_fp16"), ("mlx_bf16", "mlx_fp16"), ("mlx_fp32", "mlx_fp16"), ("mlx_sparse", "mlx_fp16"),
         ("mlx_seedoff", "mlx_fp16"),
         ("cuda_fp16", "mlx_fp16"), ("mps_fp16", "mlx_fp16"), ("cuda_fp16", "mps_fp16"),
         ("cuda_fastvar", "mlx_fastvar"), ("mps_half_fastvar", "mlx_fastvar"), ("cuda_fastvar", "mps_half_fastvar")]


def clip_of(name):
    p = _find("clip_scores", name, "json")
    return json.load(open(p)) if p else {}


def main():
    rng = np.random.default_rng(0)
    ref = np.load(os.path.join(R, "features", "mjhq30k_all.npz"), allow_pickle=True)["feats"]
    kid = KID(ref[rng.choice(len(ref), 2000, replace=False)])  # == eval/stats.py's reference subset
    common = set(load_feats("cuda__images__cuda_fp16_half"))  # the 150-prompt quality set
    F, C = {}, {}
    for k, (n, _, _) in SETS.items():
        if _find("features", n, "npz"):
            F[k], C[k] = load_feats(n), clip_of(n)
    out = {"n_common": len(common), "sets": {}, "pairs": {}}
    brng = np.random.default_rng(1)
    for k, f in F.items():
        ids = sorted(set(f) & common)
        P = kid.prep(np.stack([f[i] for i in ids]))
        full = np.arange(len(ids))
        ks = [kid.value(P, brng.integers(0, len(ids), len(ids))) for _ in range(B)]
        out["sets"][k] = {"name": SETS[k][0], "platform": SETS[k][1], "label": SETS[k][2], "n": len(ids),
                          "kid": float(kid.value(P, full)), "kid_ci": [float(np.percentile(ks, q)) for q in (2.5, 97.5)],
                          "clip": float(np.mean([C[k][i] for i in ids])) if C[k] else None}
    for v, b in PAIRS:
        if v not in F or b not in F:
            continue
        ids = sorted(set(F[v]) & set(F[b]) & common)
        Pv, Pb = kid.prep(np.stack([F[v][i] for i in ids])), kid.prep(np.stack([F[b][i] for i in ids]))
        full = np.arange(len(ids))
        draws = [brng.integers(0, len(ids), len(ids)) for _ in range(B)]
        dk = np.array([kid.value(Pv, d) - kid.value(Pb, d) for d in draws])
        d = np.array([C[v][i] - C[b][i] for i in ids])
        dc = np.array([d[x].mean() for x in draws])
        r = {"n": len(ids), "dkid": float(kid.value(Pv, full) - kid.value(Pb, full)),
             "dkid_ci": [float(np.percentile(dk, q)) for q in (2.5, 97.5)],
             "dclip": float(d.mean()), "dclip_ci": [float(np.percentile(dc, q)) for q in (2.5, 97.5)]}
        out["pairs"][f"{v}__vs__{b}"] = r
        print(f"{v:22s} vs {b:16s} n={r['n']} dKIDx1e3={1e3 * r['dkid']:+.2f} [{1e3 * r['dkid_ci'][0]:+.2f},"
              f"{1e3 * r['dkid_ci'][1]:+.2f}]  dCLIP={r['dclip']:+.2f} [{r['dclip_ci'][0]:+.2f},{r['dclip_ci'][1]:+.2f}]")
    for k, s in out["sets"].items():
        print(f"{k:22s} n={s['n']} KIDx1e3={1e3 * s['kid']:.2f} [{1e3 * s['kid_ci'][0]:.2f},{1e3 * s['kid_ci'][1]:.2f}]"
              f" CLIP={s['clip']:.2f}")
    json.dump(out, open(os.path.join(R, "crossplatform_quality.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
