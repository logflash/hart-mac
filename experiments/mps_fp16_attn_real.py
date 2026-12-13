"""Precision of fp16 attention on MPS with REAL HART activations (q, k, v captured from an fp16-autocast generation on
MPS, validation prompt 0), compared with fp64 on the same fp16 inputs. Explains why upstream on MPS exceeds the
official CUDA fp16 budget (results/cuda/APPLE_VALIDATION.md), while the same ops on random inputs are fine
(experiments/mps_fp16_ops.py).
  .venv-ref/bin/python experiments/mps_fp16_attn_real.py capture     # -> results/v3/attn_real.npz (+ torch numbers)
  .venv/bin/python     experiments/mps_fp16_attn_real.py mlx         # MLX fp16 SDPA on the same tensors
"""
import json, os, sys
import numpy as np

OUT = "results/v3/attn_real.npz"
WANT = {(256, 0), (256, 12), (1296, 0), (1296, 12), (1296, 23)}  # (query tokens per branch, block)


def capture():
    import torch, torch.nn.functional as F
    sys.path.insert(0, ".")
    from reference import upstream_shim
    dev = upstream_shim.install("mps")
    torch.set_grad_enabled(False)
    import hart.modules.networks.basic_hart as bh
    from hart.utils import encode_prompts, llm_system_prompt
    from reference.dump_reference import load_models
    from eval.prompts import validation_set
    model, tok, text = load_models(dev)
    orig, cnt, got = bh.slow_attn, {}, {}

    def hook(query, key, value, scale=None, attn_mask=None, dropout_p=0.0, **kw):
        L = query.shape[2]
        b = cnt.get(L, 0)
        cnt[L] = b + 1
        if (L, b) in WANT:
            got[f"L{L}_b{b}"] = {"q": query.float().cpu().numpy(), "k": key.float().cpu().numpy(),
                                 "v": value.float().cpu().numpy(), "scale": scale, "dtype": str(query.dtype),
                                 "mask": attn_mask is not None}
        return orig(query, key, value, scale=scale, attn_mask=attn_mask, dropout_p=dropout_p, **kw)
    bh.slow_attn = hook
    p = validation_set()[0]
    torch.manual_seed(0)
    with torch.inference_mode(), torch.autocast("mps", dtype=torch.float16):
        _, mask, pos, ctx = encode_prompts([p["prompt"]], text, tok, 300, llm_system_prompt, True)
        model.autoregressive_infer_cfg(B=1, label_B=ctx, cfg=4.5, g_seed=0, more_smooth=True,
                                       context_position_ids=pos, context_mask=mask)
    bh.slow_attn = orig
    res, arrays = {}, {}
    rel = lambda a, b: float(np.linalg.norm(a.astype(np.float64) - b) / np.linalg.norm(b))
    for name, d in sorted(got.items()):
        q, k, v, s = d["q"], d["k"], d["v"], d["scale"]
        arrays.update({f"{name}_q": q.astype(np.float16), f"{name}_k": k.astype(np.float16),
                       f"{name}_v": v.astype(np.float16), f"{name}_scale": np.array(s)})
        ref = F.scaled_dot_product_attention(*(torch.from_numpy(t).double() for t in (q, k, v)), scale=s).numpy()
        h = [torch.from_numpy(t).half() for t in (q, k, v)]
        logits = (torch.from_numpy(q).double() @ torch.from_numpy(k).double().transpose(-1, -2)) * s
        r = {"dtype": d["dtype"], "mask": d["mask"], "Lk": int(k.shape[2]),
             "max_abs_q": float(np.abs(q).max()), "max_abs_k": float(np.abs(k).max()),
             "max_logit": float(logits.max()), "logit_range_p99": float(torch.quantile(logits.flatten()[::97].float(), 0.99)),
             "mps_sdpa_fp16": rel(F.scaled_dot_product_attention(*(t.to(dev) for t in h), scale=s).float().cpu().numpy(), ref),
             "cpu_sdpa_fp16": rel(F.scaled_dot_product_attention(*h, scale=s).float().numpy(), ref),
             "mps_sdpa_fp32": rel(F.scaled_dot_product_attention(*(torch.from_numpy(t).to(dev) for t in (q, k, v)), scale=s).cpu().numpy(), ref)}
        a = ((h[0].to(dev) @ h[1].to(dev).transpose(-1, -2)).float() * s).softmax(-1)
        r["mps_fp16_matmul_fp32_softmax"] = rel((a.half() @ h[2].to(dev)).float().cpu().numpy(), ref)
        res[name] = r
        print(name, json.dumps({kk: (round(vv, 6) if isinstance(vv, float) else vv) for kk, vv in r.items()}), flush=True)
    os.makedirs("results/v3", exist_ok=True)
    np.savez(OUT, **arrays)
    json.dump({"torch": torch.__version__, "calls": res}, open("results/v3/attn_real_torch.json", "w"), indent=1)


def mlx():
    import mlx.core as mx
    z = np.load(OUT)
    names = sorted({k.rsplit("_", 1)[0] for k in z.files})
    res = {}
    for n in names:
        q, k, v, s = (z[f"{n}_{x}"] for x in "qkv"), None, None, float(z[f"{n}_scale"])
        q, k, v = (z[f"{n}_{x}"].astype(np.float64) for x in "qkv")
        lg = np.einsum("bhqd,bhkd->bhqk", q, k) * s
        lg -= lg.max(-1, keepdims=True)
        w = np.exp(lg)
        ref = np.einsum("bhqk,bhkd->bhqd", w / w.sum(-1, keepdims=True), v)
        o = mx.fast.scaled_dot_product_attention(*(mx.array(z[f"{n}_{x}"]) for x in "qkv"), scale=s)
        res[n] = float(np.linalg.norm(np.array(o.astype(mx.float32)) - ref) / np.linalg.norm(ref))
        print(n, "mlx_sdpa_fp16", f"{res[n]:.2e}", flush=True)
    json.dump({"mlx": mx.__version__, "calls": res}, open("results/v3/attn_real_mlx.json", "w"), indent=1)


if __name__ == "__main__":
    {"capture": capture, "mlx": mlx}[sys.argv[1]]()
