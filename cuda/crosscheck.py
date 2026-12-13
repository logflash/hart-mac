"""Teacher-forced, stage-by-stage comparison of a PyTorch HART run against a reference dump -- the PyTorch
counterpart of mlx_hart/validate.py (same forcing, same metrics, same report rows).

Every random draw is injected from the reference (sampled token ids, Gumbel noise, diffusion noise) and HART is
fed the reference text states (the text encoder is compared separately on its own inputs), so any difference is
numerical or algorithmic, never stochastic. --strict additionally continues every scale from the reference
f_hat / next-scale input, so each scale's error is measured in isolation.

  # official CUDA code vs. the Mac CPU reference that the MLX port was validated against
  .venv-cuda/bin/python -m cuda.crosscheck --ref results/dumps/cpu_fp32 --impl upstream --precision fp32
  # official FastVAR vs. the Mac FastVAR re-implementation's reference (reference/mps_opts.py on CPU)
  .venv-cuda/bin/python -m cuda.crosscheck --ref results/dumps/cpu_fp32_fastvar --impl fastvar --precision fp32
  # fp16 error budget of the official code (fp16 autocast vs. the fp32 CUDA reference, identical draws)
  .venv-cuda/bin/python -m cuda.crosscheck --ref results/dumps/cuda_fp32 --impl upstream --precision fp16
  # the MPS port (upstream + runtime shim, on a Mac) against the CUDA references
  .venv-ref/bin/python -m cuda.crosscheck --device mps --ref results/dumps/cuda_fp16 --precision fp16

Output: results/cuda/crosscheck/<ref>__<device>_<variant>[_strict].json (one row per prompt, validate.py layout).
"""
import argparse
import gc
import glob
import json
import os
import time

import numpy as np
import torch

from cuda import common as C


# ----------------------------------------------------------------------------- metrics (as mlx_hart/validate.py)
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


# ----------------------------------------------------------------------------- forcing
def _t(a):
    """Tensor COPY of a reference array. torch.from_numpy shares memory and .to('cpu') does not copy, so on cpu
    upstream's in-place updates (f_hat.add_) would otherwise write into the reference being compared against."""
    return torch.from_numpy(np.array(a, copy=True))


def install_forcing(model, T, ref, rec, strict):
    """Replace every random draw by the reference's and record our intermediates under the dump's names."""
    quant, vae = model.vae_quant_proxy[0], model.vae_proxy[0]
    orig_sample, orig_next = T.sample_with_top_k_top_p_, quant.get_next_autoregressive_input
    orig_diff, orig_dec = model.diffloss.sample, vae.fhat_to_img
    n_noise = len([k for k in ref if k.startswith("diff_noise_")])
    st = {"k": 0, "fhat_dtype": None}

    def sample_forced(logits_BlV, top_k=0, top_p=0.0, rng=None, num_samples=1):
        k = st["k"]
        rec.put(f"logits_{k}", logits_BlV)
        # upstream masks the logits to the top-k IN PLACE here, and the Gumbel path below reads them: keep that
        # side effect by running the original, then discard its draw
        orig_sample(logits_BlV, top_k=top_k, top_p=top_p, rng=rng, num_samples=num_samples)
        idx = _t(np.asarray(ref[f"idx_{k}"]).astype(np.int64)).to(logits_BlV.device)
        rec.put(f"idx_{k}", idx)
        return idx[..., None]

    def gumbel_forced(logits, tau=1, hard=False, eps=1e-10, dim=-1, rng=None):
        assert not hard
        g = _t(ref[f"gumbel_{st['k']}"]).to(logits.device, logits.dtype)
        st["k"] += 1
        return ((logits + g) / tau).softmax(dim)  # upstream gumbel_softmax_with_rng(hard=False) given the noise

    def next_forced(si, SN, f_hat, h_BChw, patch_nums=None):
        f_hat, nxt = orig_next(si, SN, f_hat, h_BChw, patch_nums=patch_nums)
        rec.put(f"fhat_{si}", f_hat)
        rec.put(f"next_{si}", nxt)
        st["fhat_dtype"] = f_hat.dtype
        if strict:
            f_hat = _t(ref[f"fhat_{si}"]).to(f_hat.device, f_hat.dtype)
            nxt = _t(ref[f"next_{si}"]).to(nxt.device, nxt.dtype)
        return f_hat, nxt

    def diff_forced(z, temperature=1.0, cfg=1.5, sampler=None):
        rec.put("diff_z", z)
        noises = iter([_t(ref[f"diff_noise_{j}"]) for j in range(n_noise)])
        rn, rnl = torch.randn, torch.randn_like

        def rr(*size, **kw):
            n = next(noises)
            shape = tuple(size[0]) if len(size) == 1 and isinstance(size[0], (tuple, list, torch.Size)) else size
            assert tuple(n.shape) == tuple(shape), (n.shape, shape)
            return n.to(device=kw.get("device") or "cpu", dtype=kw.get("dtype") or torch.get_default_dtype())

        def rrl(x, *a, **kw):
            n = next(noises)
            assert tuple(n.shape) == tuple(x.shape)
            return n.to(device=x.device, dtype=kw.get("dtype") or x.dtype)

        torch.randn, torch.randn_like = rr, rrl
        try:
            out = orig_diff(z, temperature=temperature, cfg=cfg, sampler=sampler)
        finally:
            torch.randn, torch.randn_like = rn, rnl
        assert next(noises, None) is None, "not every reference diffusion noise was consumed"
        rec.put("diff_out", out)
        return out

    def dec_forced(f_hat):
        rec.put("fhat_final", f_hat)
        return orig_dec(f_hat)

    T.sample_with_top_k_top_p_ = sample_forced
    T.gumbel_softmax_with_rng = gumbel_forced
    quant.get_next_autoregressive_input = next_forced
    model.diffloss.sample = diff_forced
    vae.fhat_to_img = dec_forced
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--impl", default="upstream", choices=C.IMPLS)
    ap.add_argument("--precision", default="fp32", choices=C.PRECISIONS)
    ap.add_argument("--attn", default=None, choices=["sdpa", "flash"], help="default: the implementation's own")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--n", type=int, default=99)
    ap.add_argument("--skip-text", action="store_true")
    ap.add_argument("--no-managed", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    if a.device == "cuda" and not a.no_managed:
        C.use_managed_memory()  # fp32 working set > 8 GB; outputs are unaffected (see managed_alloc.cpp)
    dev = C.setup(a.impl, a.device, a.attn, a.precision)
    flags = C.set_math_flags(a.precision) if a.device == "cuda" else None
    from eval.prompts import validation_set
    from reference.dump_reference import Recorder
    from cuda.dump_cuda import snapshot
    import hart.modules.models.transformer.hart_transformer_t2i as T

    sync = torch.cuda.synchronize if dev.type == "cuda" else (torch.mps.synchronize if dev.type == "mps" else (lambda: None))
    prompts = {p["seed"]: p for p in validation_set()}
    paths = sorted(glob.glob(os.path.join(a.ref, "*.npz")))[: a.n]
    rows = {int(os.path.basename(p)[:3]): {"seed": int(os.path.basename(p)[:3])} for p in paths}

    # ---- text encoder on its own inputs ------------------------------------------------------------------------
    if not a.skip_text:
        tok, text = C.load_text(a.precision, dev)
        for path in paths:
            seed = int(os.path.basename(path)[:3])
            with np.load(path) as z:
                ref_tokens, ref_mask, ref_states = z["ctx_tokens"], z["ctx_mask"], z["ctx_states"]
            tokens, mask, pos, states = C.encode(text, tok, prompts[seed]["prompt"], a.precision, dev)
            st = states[0].float().cpu().numpy()
            m = ref_mask[0].astype(bool)
            per_pos = [stats(st[i], ref_states[0, i])["cos"] for i in range(st.shape[0])]
            rows[seed].update({
                "category": prompts[seed]["category"],
                "tokens_equal": bool((tokens.cpu().numpy() == ref_tokens).all()),
                "mask_equal": bool((mask.cpu().numpy().astype(bool) == ref_mask.astype(bool)).all()),
                "text": {**stats(st, ref_states[0]), "min_pos_cos": float(min(per_pos)),
                         "min_real_cos": float(min(c for c, r in zip(per_pos, m) if r)),
                         "real_rel": stats(st[m], ref_states[0][m])["rel"]}})
        del text
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # ---- HART, teacher-forced ----------------------------------------------------------------------------------
    model = C.load_hart(a.precision, dev, a.impl)
    restore = snapshot(model, T)
    for path in paths:
        seed = int(os.path.basename(path)[:3])
        ref = dict(np.load(path))
        row = rows[seed]
        rec = Recorder()
        st = install_forcing(model, T, ref, rec, a.strict)
        torch.manual_seed(seed)
        np.random.seed(seed)
        ctx = (_t(ref["ctx_tokens"]).to(dev), _t(ref["ctx_mask"]).bool().to(dev),
               _t(ref["ctx_pos"]).to(dev), _t(ref["ctx_states"]).to(dev))
        sync()
        t = time.time()
        img = C.generate(model, ctx, seed, a.precision, a.device)
        sync()
        row["t_gen"] = time.time() - t
        restore()
        rec.put("image", img)
        o = rec.d
        assert all(f"logits_{k}" in o for k in range(14)), sorted(o)
        row["logits"] = [logit_stats(o[f"logits_{k}"], ref[f"logits_{k}"]) for k in range(14)]
        row["idx_equal"] = all(np.array_equal(o[f"idx_{k}"], ref[f"idx_{k}"]) for k in range(14))
        row["fhat"] = [stats(o[f"fhat_{si}"], ref[f"fhat_{si}"])["rel"] for si in range(13)]
        row["diff_z"] = stats(o["diff_z"], ref["diff_z"])
        row["diff_out"] = stats(o["diff_out"], ref["diff_out"])
        row["fhat_final"] = stats(o["fhat_final"], ref["fhat_final"])
        row["image_psnr"] = psnr(o["image"], ref["image"])
        row["image_max_abs"] = float(np.abs(o["image"] - ref["image"]).max())
        row["bit_identical"] = all(np.array_equal(o[k], ref[k]) for k in o if k in ref and not k.startswith("idx_"))
        with torch.inference_mode(), C.autocast(a.precision, a.device):
            f = _t(ref["fhat_final"]).to(dev, st["fhat_dtype"])
            dec = model.vae_proxy[0].fhat_to_img(f).add_(1).mul_(0.5).float().cpu().numpy()
        row["decoder_only_psnr"] = psnr(dec, ref["image"])
        worst = max(range(14), key=lambda k: row["logits"][k]["kl"])
        print(json.dumps({"seed": seed, "tokens_equal": row.get("tokens_equal"),
                          "text_real_cos_min": round(row["text"]["min_real_cos"], 8) if "text" in row else None,
                          "logit_kl_max": row["logits"][worst]["kl"], "worst_call": worst,
                          "logit_rel_max": max(l["rel"] for l in row["logits"]),
                          "top1_min": min(l["top1"] for l in row["logits"]),
                          "fhat_rel_max": max(row["fhat"]), "diff_out_rel": row["diff_out"]["rel"],
                          "decoder_psnr": round(row["decoder_only_psnr"], 2),
                          "image_psnr": round(row["image_psnr"], 2), "bit_identical": row["bit_identical"]}),
              flush=True)
        del ref, rec, o, img
        gc.collect()

    name = (f"{os.path.basename(os.path.normpath(a.ref))}__{a.device}_{C.variant_name(a.impl, a.precision, a.attn)[5:]}"
            f"{'_strict' if a.strict else ''}")
    out = a.out or os.path.join(C.RESULTS, "crosscheck", name + ".json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump({"ref": a.ref, "device": a.device, "strict": a.strict, **C.run_config(a.impl, a.precision, a.attn),
                   "math": flags, "torch": torch.__version__, "rows": [rows[s] for s in sorted(rows)]}, f, indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
