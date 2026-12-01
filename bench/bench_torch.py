"""Benchmark the *upstream PyTorch* HART on this Mac (MPS or CPU) via runtime shims.

  .venv-ref/bin/python -m bench.bench_torch --device mps --autocast fp16

This is the "minimal MPS port": upstream code untouched; the shims replace the CUDA RMSNorm
kernel, redirect .cuda(), and fix the three MPS gaps (area interpolation, float64, generator).
Stage times: text encoder, AR loop (+final scale) = generation - diffusion - decode, residual
diffusion (DiffLoss.sample), decode (fhat_to_img); each boundary synchronizes the device.
"""
import argparse
import json
import os
import statistics
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bench.common import FootprintSampler, machine, summarize  # noqa: E402
from reference import upstream_shim  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps")
    ap.add_argument("--autocast", default="fp16", choices=["none", "fp16"])
    ap.add_argument("--runs", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--out", default="results/bench.jsonl")
    ap.add_argument("--half", action="store_true", help="fp16 weights (with autocast)")
    ap.add_argument("--fastvar", action="store_true")
    ap.add_argument("--w8", action="store_true")
    a = ap.parse_args()
    dev = upstream_shim.install(a.device)
    torch.set_grad_enabled(False)
    from hart.utils import encode_prompts, llm_system_prompt
    from reference.dump_reference import load_models
    from eval.prompts import validation_set

    sync = (lambda: torch.mps.synchronize()) if dev.type == "mps" else (lambda: None)
    suffix = ("_half" if a.half else "") + ("_fastvar" if a.fastvar else "") + ("_w8" if a.w8 else "")
    info = {"variant": f"torch_{a.device}_{a.autocast}{suffix}", "machine": machine(),
            "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    t0 = time.perf_counter()
    with FootprintSampler() as fl:
        model, tok, text = load_models(dev)
        if a.half:
            model.half()
            text.half()
        from reference import mps_opts
        mps_opts.install(model, fastvar=a.fastvar, w8=a.w8)
        if dev.type == "mps":
            torch.mps.empty_cache()  # release the allocator's cached blocks of replaced (fp32/fp16) weights
        sync()
    info["load_s"] = time.perf_counter() - t0
    info["footprint_load_peak_gb"] = fl.peak / 1e9

    stage = {}

    def timed(obj, name, key):
        orig = getattr(obj, name)

        def f(*args, **kw):
            sync()
            t = time.perf_counter()
            out = orig(*args, **kw)
            sync()
            stage[key] = time.perf_counter() - t
            return out
        setattr(obj, name, f)

    timed(model.diffloss, "sample", "diffusion")
    timed(model.vae_proxy[0], "fhat_to_img", "decode")

    ac = (torch.autocast(dev.type, dtype=torch.float16) if a.autocast == "fp16"
          else torch.autocast(dev.type, enabled=False))

    def gen(p, seed):
        stage.clear()
        torch.manual_seed(seed)
        sync()
        t = time.perf_counter()
        with torch.inference_mode(), ac:
            _, mask, pos, ctx = encode_prompts([p], text, tok, 300, llm_system_prompt, True)
            sync()
            t1 = time.perf_counter()
            img = model.autoregressive_infer_cfg(B=1, label_B=ctx, cfg=4.5, g_seed=seed, more_smooth=True,
                                                 context_position_ids=pos, context_mask=mask)
            sync()
        t2 = time.perf_counter()
        T = {"text": t1 - t, "total": t2 - t, "diffusion": stage["diffusion"], "decode": stage["decode"]}
        T["ar_total"] = (t2 - t1) - T["diffusion"] - T["decode"]
        return img, T

    prompts = validation_set()
    img, T0 = gen(prompts[0]["prompt"], 0)
    info["first_gen_s"] = T0["total"]
    from PIL import Image
    os.makedirs("results/torch_samples", exist_ok=True)
    Image.fromarray((img[0].permute(1, 2, 0).float().cpu().numpy() * 255).astype(np.uint8)).save(
        f"results/torch_samples/{info['variant']}_000.png")
    for i in range(a.warmup):
        gen(prompts[i + 1]["prompt"], i + 1)
    rec = {k: [] for k in ["text", "ar_total", "diffusion", "decode", "total"]}
    peaks = []
    for r in range(a.runs):
        p = prompts[r % len(prompts)]
        with FootprintSampler() as fs:
            _, T = gen(p["prompt"], p["seed"])
        peaks.append(fs.peak / 1e9)
        for k in rec:
            rec[k].append(T[k])
    info["stages"] = {k: summarize(v) for k, v in rec.items()}
    info["footprint_peak_gb"] = max(peaks)
    if dev.type == "mps":
        info["mps_driver_gb"] = torch.mps.driver_allocated_memory() / 1e9
    with open(a.out, "a") as f:
        f.write(json.dumps(info) + "\n")
    print(json.dumps({"variant": info["variant"], "load_s": round(info["load_s"], 1),
                      "first_gen_s": round(info["first_gen_s"], 2),
                      **{k: round(v["median"], 3) for k, v in info["stages"].items()},
                      "footprint_gb": round(info["footprint_peak_gb"], 2)}))


if __name__ == "__main__":
    main()
