"""CUDA reference dumps from the official implementation, in the exact format of reference/dump_reference.py
(same Recorder / instrument code, same keys, shapes and file names), so mlx_hart.validate reads them unchanged.

  .venv-cuda/bin/python -m cuda.dump_cuda --precision fp32                   -> results/dumps/cuda_fp32
  .venv-cuda/bin/python -m cuda.dump_cuda --precision fp16                   -> results/dumps/cuda_fp16
  .venv-cuda/bin/python -m cuda.dump_cuda --precision fp32 --impl fastvar    -> results/dumps/cuda_fp32_fastvar

Then, on the Mac:
  .venv/bin/python -m mlx_hart.validate --ref results/dumps/cuda_fp32 --dtype float32 --strict
  .venv/bin/python -m mlx_hart.validate --ref results/dumps/cuda_fp16 --dtype float16 --strict
  .venv/bin/python -m mlx_hart.validate --ref results/dumps/cuda_fp32_fastvar --dtype float32 --fastvar --strict

Per prompt (npz): ctx_tokens/mask/pos/states, logits_k / idx_k / gumbel_k / topk_k / tau_k (k = 0..13), fhat_si /
next_si (si = 0..12), diff_z, diff_cfg, diff_noise_j (j = 0..8), diff_out, fhat_final, image.

Protocol (identical to the Mac reference): seed = prompt index; torch + numpy global RNGs seeded with it and
g_seed = seed; cfg 4.5, more_smooth, 300-token context with the system prompt. The text encoder runs first for all
prompts and is freed before HART is loaded (it consumes no RNG, so the RNG streams are unchanged); its outputs are
passed to HART bit-for-bit as encode_prompts returned them.

fp32 needs ~9.5 GB (fp32 weights + fp32 KV cache), more than the 8 GB GPU: by default dumps run on CUDA managed
memory (cuda/managed_alloc.cpp), which changes where pages live, not what the kernels compute. Timings in the
manifest are therefore not benchmarks.
"""
import argparse
import gc
import json
import os
import time

import numpy as np
import torch

from cuda import common as C


def snapshot(model, T):
    """Everything reference.dump_reference.instrument() patches, so it can be undone after each prompt
    (instrument() wraps whatever is currently installed; re-instrumenting would chain the recorders)."""
    quant, vae = model.vae_quant_proxy[0], model.vae_proxy[0]
    mod = {n: getattr(T, n) for n in ("sample_with_top_k_top_p_", "gumbel_softmax_with_rng")}
    inst = [(o, n, o.__dict__.get(n)) for o, n in ((quant, "get_next_autoregressive_input"),
                                                  (model.diffloss, "sample"), (vae, "fhat_to_img"))]

    def restore():
        for n, f in mod.items():
            setattr(T, n, f)
        for o, n, f in inst:
            if f is None:
                o.__dict__.pop(n, None)
            else:
                o.__dict__[n] = f
    return restore


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--precision", default="fp32", choices=C.PRECISIONS)
    ap.add_argument("--impl", default="upstream", choices=C.IMPLS)
    ap.add_argument("--attn", default=None, choices=["sdpa", "flash"], help="default: the implementation's own")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-managed", action="store_true", help="plain CUDA allocator (needs enough VRAM)")
    a = ap.parse_args()
    out = a.out or os.path.join("results", "dumps", C.variant_name(a.impl, a.precision, a.attn))
    os.makedirs(out, exist_ok=True)

    if not a.no_managed:
        C.use_managed_memory()
    dev = C.setup(a.impl, "cuda", a.attn, a.precision)
    flags = C.set_math_flags(a.precision)
    from eval.prompts import validation_set
    from reference.dump_reference import Recorder, instrument
    import hart.modules.models.transformer.hart_transformer_t2i as T

    prompts = validation_set()[: a.n]

    # ---- stage 1: text encoder alone on the GPU ------------------------------------------------------------------
    t0 = time.time()
    tok, text = C.load_text(a.precision, dev)
    print(f"text encoder loaded in {time.time() - t0:.1f}s ({next(text.parameters()).dtype})", flush=True)
    enc = []
    for p in prompts:
        torch.cuda.synchronize()
        t = time.time()
        ctx = C.encode(text, tok, p["prompt"], a.precision, dev)
        torch.cuda.synchronize()
        enc.append(([x.cpu() for x in ctx], time.time() - t))
    del text
    gc.collect()
    torch.cuda.empty_cache()

    # ---- stage 2: HART -----------------------------------------------------------------------------------------
    t0 = time.time()
    model = C.load_hart(a.precision, dev, a.impl)
    print(f"HART ({a.impl}) loaded in {time.time() - t0:.1f}s", flush=True)
    restore = snapshot(model, T)
    log = []
    for p, (ctx, t_text) in zip(prompts, enc):
        rec = Recorder()
        instrument(model, rec)
        torch.manual_seed(p["seed"])
        np.random.seed(p["seed"])
        tokens, mask, pos, states = [x.to(dev) for x in ctx]
        t1 = time.time()
        img = C.generate(model, (tokens, mask, pos, states), p["seed"], a.precision, dev)
        torch.cuda.synchronize()
        t2 = time.time()
        restore()
        rec.put("ctx_tokens", tokens.to(torch.int64))
        rec.put("ctx_mask", mask.to(torch.int64))
        rec.put("ctx_pos", pos.to(torch.int64))
        rec.put("ctx_states", states)
        rec.put("image", img)
        np.savez(os.path.join(out, f"{p['seed']:03d}.npz"), **rec.d)
        from PIL import Image
        Image.fromarray((img[0].permute(1, 2, 0).float().cpu().numpy() * 255).astype(np.uint8)).save(
            os.path.join(out, f"{p['seed']:03d}.png"))
        log.append({**p, "t_text": t_text, "t_gen": t2 - t1, "n_sample_calls": rec.k})
        print(json.dumps(log[-1]), flush=True)
        del rec, img
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump({"device": "cuda", "torch": torch.__version__, **C.run_config(a.impl, a.precision, a.attn),
                   "managed_memory": not a.no_managed, "math": flags, "checkpoints": C.checkpoint_hashes(), "machine": C.machine(), "runs": log}, f, indent=1)


if __name__ == "__main__":
    main()
