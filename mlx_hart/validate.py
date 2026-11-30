"""Stage-by-stage parity of the MLX port against the upstream reference dumps.

  .venv/bin/python -m mlx_hart.validate --ref results/dumps/cpu_fp32 --dtype float32

Every random draw (sampled token ids, Gumbel noise, diffusion noise) is injected from the dump
(teacher forcing), so any difference is numerical, not stochastic.
"""
import argparse
import glob
import json
import os

import mlx.core as mx
import numpy as np

from .pipeline import Options, Pipeline


def npf(x):
    return np.array(x.astype(mx.float32)) if isinstance(x, mx.array) else np.asarray(x)


def stats(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    d = np.abs(a - b)
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
    return {"max_abs": float(d.max()), "mean_abs": float(d.mean()),
            "rel": float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30)), "cos": cos}


def logit_stats(ours, ref):
    """KL(ref || ours) per token (mean), top-1 agreement, over the finite support."""
    o = np.asarray(ours, np.float64).reshape(-1, ours.shape[-1])
    r = np.asarray(ref, np.float64).reshape(-1, ref.shape[-1])
    lo = o - o.max(-1, keepdims=True)
    lr = r - r.max(-1, keepdims=True)
    lo = lo - np.log(np.exp(lo).sum(-1, keepdims=True))
    lr = lr - np.log(np.exp(lr).sum(-1, keepdims=True))
    kl = (np.exp(lr) * (lr - lo)).sum(-1).mean()
    agree = (o.argmax(-1) == r.argmax(-1)).mean()
    return {"kl": float(kl), "top1": float(agree), **stats(ours, ref)}


def psnr(a, b):
    mse = np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2)
    return float(10 * np.log10(1.0 / max(mse, 1e-20)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="results/dumps/cpu_fp32")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--text_dtype", default=None)
    ap.add_argument("--vae_dtype", default=None)
    ap.add_argument("--n", type=int, default=99)
    ap.add_argument("--out", default=None)
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--fastvar", action="store_true")
    ap.add_argument("--fastvar_fp32_residual", action="store_true", help="diagnostic (see Options)")
    a = ap.parse_args()
    opt = Options(dtype=a.dtype, text_dtype=a.text_dtype or a.dtype, vae_dtype=a.vae_dtype or a.dtype, fastvar=a.fastvar,
                  fastvar_fp32_residual=a.fastvar_fp32_residual)
    pipe = Pipeline(opt)
    from eval.prompts import validation_set

    prompts = {p["seed"]: p for p in validation_set()}
    report = []
    for path in sorted(glob.glob(os.path.join(a.ref, "*.npz")))[: a.n]:
        ref = dict(np.load(path))
        seed = int(os.path.basename(path)[:3])
        p = prompts[seed]
        row = {"seed": seed, "category": p["category"]}
        # --- text encoder (own inputs; checks tokenizer + Qwen2 forward) ---
        states, mask, pos = pipe.encode(p["prompt"])
        ids, _, _ = pipe.text.tokenize(p["prompt"])
        row["tokens_equal"] = bool((ids == ref["ctx_tokens"][0]).all())
        row["mask_equal"] = bool((np.array(mask[0]) == ref["ctx_mask"][0].astype(bool)).all())
        st = npf(states[0])
        per_pos = [stats(st[i], ref["ctx_states"][0, i])["cos"] for i in range(st.shape[0])]
        row["text"] = {**stats(st, ref["ctx_states"][0]), "min_pos_cos": float(min(per_pos))}
        # --- generation, teacher-forced from the reference ctx states ---
        ctx = (mx.array(ref["ctx_states"]), mx.array(ref["ctx_mask"].astype(bool)), mx.array(ref["ctx_pos"]))
        rec = {}
        img, T = pipe.generate(ctx=ctx, force=ref, record=rec, seed=seed, strict=a.strict)
        row["logits"] = [logit_stats(npf(rec[f"logits_{k}"]), ref[f"logits_{k}"]) for k in range(14)]
        row["fhat"] = [stats(npf(rec[f"fhat_{si}"]).transpose(0, 3, 1, 2), ref[f"fhat_{si}"])["rel"] for si in range(13)]
        row["diff_z"] = stats(npf(rec["diff_z"]), ref["diff_z"])
        row["diff_out"] = stats(npf(rec["diff_out"]), ref["diff_out"])
        row["fhat_final"] = stats(npf(rec["fhat_final"]).transpose(0, 3, 1, 2), ref["fhat_final"])
        ours = npf(rec["image"])[0]
        theirs = ref["image"][0].transpose(1, 2, 0)
        row["image_psnr"] = psnr(ours, theirs)
        row["image_max_abs"] = float(np.abs(ours - theirs).max())
        # decoder alone on the reference latent
        dec = pipe.vae.decode(mx.array(ref["fhat_final"].transpose(0, 2, 3, 1)).astype(pipe.vae.post_quant_conv.weight.dtype))
        dec = (np.array(dec.astype(mx.float32))[0] + 1) * 0.5
        row["decoder_only_psnr"] = psnr(dec, theirs)
        row["timings"] = T
        report.append(row)
        worst = max(range(14), key=lambda k: row["logits"][k]["kl"])
        print(json.dumps({"seed": seed, "tokens_equal": row["tokens_equal"],
                          "text_cos_min": round(row["text"]["min_pos_cos"], 6),
                          "text_max_abs": row["text"]["max_abs"],
                          "logit_kl_max": row["logits"][worst]["kl"], "worst_call": worst,
                          "top1_min": min(l["top1"] for l in row["logits"]),
                          "fhat_rel_max": max(row["fhat"]), "diff_out_rel": row["diff_out"]["rel"],
                          "decoder_psnr": round(row["decoder_only_psnr"], 2),
                          "image_psnr": round(row["image_psnr"], 2)}), flush=True)
        from PIL import Image
        Image.fromarray(img).save(os.path.join(a.ref, f"mlx_{a.dtype}_{seed:03d}.png"))
    out = a.out or os.path.join("results", f"parity_{os.path.basename(a.ref)}_mlx_{a.dtype}{'_fastvar' if a.fastvar else ''}{'_strict' if a.strict else ''}.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
