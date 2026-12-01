"""Diagnose FastVAR parity outliers: record every pivotal-token selection (kept index set + score margin at the
keep boundary) of one teacher-forced, strict generation, for the official FastVAR fork or the Mac re-implementation.

  .venv-cuda/bin/python -m cuda.fastvar_selection_diag --impl fastvar    --device cuda --ref results/dumps/cpu_fp32_fastvar --seed 2
  .venv-cuda/bin/python -m cuda.fastvar_selection_diag --impl macfastvar --device cpu  --ref results/dumps/cpu_fp32_fastvar --seed 2
  .venv-cuda/bin/python -m cuda.fastvar_selection_diag --compare A.npz B.npz

Each selection call (scale 48 / 64 x 24 blocks x {attention, FFN}) is recorded per batch row (cond, uncond): the
boolean keep-mask and the relative score gap between the last kept and first dropped token. A flip between two runs
whose boundary gap is at rounding level is a discontinuity of the method, not a difference in the algorithm.
"""
import argparse
import json
import os

import numpy as np
import torch

from cuda import common as C


def _record(store, t, keep):
    mean = t.float().mean(dim=1, keepdim=True)
    score = ((t.float() - mean) ** 2).sum(-1)  # (B, L)
    s, order = torch.sort(score, dim=1, descending=True)
    mask = torch.zeros_like(score, dtype=torch.bool).scatter_(1, order[:, :keep], True)
    gap = ((s[:, keep - 1] - s[:, keep]) / s[:, keep - 1].abs().clamp_min(1e-30))
    store.append({"mask": mask.cpu().numpy(), "gap": gap.cpu().numpy(), "L": t.shape[1], "keep": keep})


def install(impl, store):
    if impl == "fastvar":
        import hart.modules.networks.fastvar_utils as fu
        orig = fu.masked_previous_scale_cache

        def wrapped(cur_x, cur_scale, num_remain):
            _record(store, cur_x, num_remain)
            return orig(cur_x, cur_scale, num_remain)
        fu.masked_previous_scale_cache = wrapped
    else:
        from reference import mps_opts
        orig = mps_opts._select

        def wrapped(t, keep):
            _record(store, t, keep)
            return orig(t, keep)
        mps_opts._select = wrapped


def run(a):
    if a.device == "cuda":
        C.use_managed_memory()
    dev = C.setup(a.impl, a.device, None, "fp32")
    if a.device == "cuda":
        C.set_math_flags("fp32")
    from reference.dump_reference import Recorder
    from cuda.crosscheck import _t, install_forcing, stats
    import hart.modules.models.transformer.hart_transformer_t2i as T

    model = C.load_hart("fp32", dev, a.impl)
    store = []
    install(a.impl, store)
    ref = dict(np.load(os.path.join(a.ref, f"{a.seed:03d}.npz")))
    rec = Recorder()
    install_forcing(model, T, ref, rec, strict=True)
    ctx = (_t(ref["ctx_tokens"]).to(dev), _t(ref["ctx_mask"]).bool().to(dev),
           _t(ref["ctx_pos"]).to(dev), _t(ref["ctx_states"]).to(dev))
    C.generate(model, ctx, a.seed, "fp32", a.device)
    out = a.out or os.path.join(C.RESULTS, "fastvar_diag", f"{os.path.basename(a.ref)}_s{a.seed}_{a.impl}_{a.device}.npz")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out, **{f"mask_{i}": s["mask"] for i, s in enumerate(store)}, gaps=np.stack([s["gap"] for s in store]),
             L=np.array([s["L"] for s in store]), keep=np.array([s["keep"] for s in store]),
             logits_rel=np.array([stats(rec.d[f"logits_{k}"], ref[f"logits_{k}"])["rel"] for k in range(14)]))
    print("wrote", out, "selections:", len(store))


def compare(pa, pb):
    A, B = np.load(pa), np.load(pb)
    assert (A["L"] == B["L"]).all() and (A["keep"] == B["keep"]).all()
    rows = []
    for i in range(len(A["L"])):
        diff = (A[f"mask_{i}"] != B[f"mask_{i}"]).sum(-1) // 2  # swapped tokens per batch row
        blk, br = (i // 2) % 24, ("attn", "ffn")[i % 2]
        rows.append({"call": i, "scale": int(np.sqrt(A["L"][i])), "block": int(blk), "branch": br,
                     "swapped_cond": int(diff[0]), "swapped_uncond": int(diff[1]),
                     "gap_a": [float(g) for g in A["gaps"][i]], "gap_b": [float(g) for g in B["gaps"][i]]})
    first = next((r for r in rows if r["swapped_cond"] or r["swapped_uncond"]), None)
    res = {"a": pa, "b": pb, "calls": len(rows),
           "calls_with_swaps": sum(1 for r in rows if r["swapped_cond"] or r["swapped_uncond"]),
           "first_swap": first, "min_gap_a": float(A["gaps"].min()), "median_gap_a": float(np.median(A["gaps"])),
           "logits_rel_a": A["logits_rel"].tolist(), "logits_rel_b": B["logits_rel"].tolist()}
    out = os.path.join(os.path.dirname(pa), "compare_" + os.path.basename(pa)[:-4] + "__" + os.path.basename(pb))
    json.dump({**res, "rows": rows}, open(out[:-4] + ".json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", choices=["fastvar", "macfastvar"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ref")
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--out")
    ap.add_argument("--compare", nargs=2)
    a = ap.parse_args()
    compare(*a.compare) if a.compare else run(a)
