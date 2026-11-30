"""Strict teacher-forced deviation of approximations (padding trim, sparse attention, ...) from upstream.

Every random draw and every previous-scale latent comes from the upstream fp32 reference dumps, so the per-scale
logit KL / top-1 agreement measure only the change the approximation itself makes to HART's conditional
distribution at that scale. fp32 is used so that precision noise (~1e-9 KL) does not mask small effects.

  .venv/bin/python -m experiments.strict_diag --set trim --out results/v2/diag_trim.json
"""
import argparse
import glob
import json
import os
import time

import mlx.core as mx
import numpy as np

from mlx_hart.pipeline import Options, Pipeline
from mlx_hart.validate import logit_stats, npf, psnr, stats

SETS = {
    "sparse_drop1": {f"drop_stage{i}_pn{pn}_at64": dict(sparse_attn_from=64, sparse_drop=(i,))
                     for i, pn in [(1, 2), (3, 4), (5, 7), (7, 12), (9, 21), (10, 27), (11, 36)]},
    "sparse_scan": {f"F3L{L}_from64": dict(sparse_attn_from=64, sparse_first=3, sparse_local=L)
                    for L in (11, 10, 8, 6, 4, 3, 2)},
    "trim": {
        "base": {},
        "sanity_keep_all_bias_head": dict(pad_keep=300, pad_bias=True, head_full_max=True),
        "naive_drop_all": dict(pad_keep=0),
        "drop_all+head": dict(pad_keep=0, head_full_max=True),
        "drop_all+head+bias": dict(pad_keep=0, head_full_max=True, pad_bias=True),
        "last_pad": dict(pad_keep=1),
        "last_pad+head": dict(pad_keep=1, head_full_max=True),
        "last_pad+head+bias": dict(pad_keep=1, head_full_max=True, pad_bias=True),
        "k8+head+bias": dict(pad_keep=8, head_full_max=True, pad_bias=True),
        "k32+head+bias": dict(pad_keep=32, head_full_max=True, pad_bias=True),
        "k64+head+bias": dict(pad_keep=64, head_full_max=True, pad_bias=True),
    },
    "sparse": {
        "base": {},
        "F3L2_from27 (reported)": dict(sparse_attn_from=27, sparse_first=3, sparse_local=2),
        "F3L2_from64": dict(sparse_attn_from=64, sparse_first=3, sparse_local=2),
        "F3L3_from27": dict(sparse_attn_from=27, sparse_first=3, sparse_local=3),
        "F3L3_from48": dict(sparse_attn_from=48, sparse_first=3, sparse_local=3),
        "F3L3_from64": dict(sparse_attn_from=64, sparse_first=3, sparse_local=3),
        "F3L4_from64": dict(sparse_attn_from=64, sparse_first=3, sparse_local=4),
        "F6L3_from64": dict(sparse_attn_from=64, sparse_first=6, sparse_local=3),
        "F8L3_from64": dict(sparse_attn_from=64, sparse_first=8, sparse_local=3),
    },
}


def run(pipe, refs, overrides):
    base_opt = dict(pipe.opt.__dict__)
    for k, v in overrides.items():
        setattr(pipe.opt, k, v)
    rows = []
    try:
        for path, ref in refs:
            ctx = (mx.array(ref["ctx_states"]), mx.array(ref["ctx_mask"].astype(bool)), mx.array(ref["ctx_pos"]))
            rec = {}
            img, _ = pipe.generate(ctx=ctx, force=ref, record=rec, seed=0, strict=True)
            ls = [logit_stats(npf(rec[f"logits_{k}"]), ref[f"logits_{k}"]) for k in range(14)]
            rows.append({"prompt": os.path.basename(path), "kl": [l["kl"] for l in ls], "top1": [l["top1"] for l in ls],
                         "diff_rel": stats(npf(rec["diff_out"]), ref["diff_out"])["rel"],
                         "psnr": psnr(npf(rec["image"])[0], ref["image"][0].transpose(1, 2, 0))})
    finally:
        for k, v in base_opt.items():
            setattr(pipe.opt, k, v)
    kl = np.array([r["kl"] for r in rows])
    top1 = np.array([r["top1"] for r in rows])
    return {"overrides": overrides, "rows": rows, "kl_mean_per_scale": kl.mean(0).tolist(),
            "kl_max": float(kl.max()), "kl_final": float(kl[:, -1].mean()), "top1_min": float(top1.min()),
            "top1_final": float(top1[:, -1].mean()), "psnr_min": float(min(r["psnr"] for r in rows)),
            "psnr_mean": float(np.mean([r["psnr"] for r in rows]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=list(SETS))
    ap.add_argument("--ref", default="results/dumps/cpu_fp32")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pipe = Pipeline(Options(dtype=a.dtype, text_dtype=a.dtype, vae_dtype=a.dtype), load_text=False)
    refs = [(p, dict(np.load(p))) for p in sorted(glob.glob(os.path.join(a.ref, "*.npz")))]
    out = {"dtype": a.dtype, "ref": a.ref, "n_prompts": len(refs), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
           "variants": {}}
    for name, ov in SETS[a.set].items():
        if a.only and name not in a.only:
            continue
        r = run(pipe, refs, ov)
        out["variants"][name] = r
        print(f"{name:28s} KLmax {r['kl_max']:.2e}  KLfinal {r['kl_final']:.2e}  top1min {r['top1_min']:.3f}  "
              f"top1final {r['top1_final']:.3f}  PSNR min/mean {r['psnr_min']:.1f}/{r['psnr_mean']:.1f}", flush=True)
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
