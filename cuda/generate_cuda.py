"""Generate the MJHQ-30K quality subset with an official CUDA implementation -- the CUDA counterpart of
eval/generate_torch.py / eval/generate.py: the same prompts (eval.prompts.quality_set(15): 15 per category x 10
categories = 150, disjoint from the validation prompts), seed = index in the set, cfg 4.5, more_smooth, 1024x1024.

  .venv-cuda/bin/python -m cuda.generate_cuda --impl upstream --precision fp16_half
  .venv-cuda/bin/python -m cuda.generate_cuda --impl fastvar  --precision fp16_half

Images: results/cuda/images/<variant>/<category>/<mjhq id>.png (resumable); timings (HART only, text encoded
beforehand): results/cuda/generation_times.jsonl -- not benchmarks, see bench_cuda.py.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from PIL import Image

from cuda import common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", default="upstream", choices=C.IMPLS)
    ap.add_argument("--precision", default="fp16_half", choices=C.PRECISIONS)
    ap.add_argument("--attn", default=None, choices=["sdpa", "flash"])
    ap.add_argument("--per_category", type=int, default=15)
    a = ap.parse_args()
    dev = C.setup(a.impl, "cuda", a.attn, a.precision)
    C.set_math_flags(a.precision)
    from eval.prompts import quality_set

    name = C.variant_name(a.impl, a.precision, a.attn)
    out = C.RESULTS / "images" / name
    todo = [p for p in quality_set(a.per_category) if not (out / p["category"] / f"{p['id']}.png").exists()]
    if not todo:
        print("nothing to do", name)
        return
    # two phases (text encoder, then HART), so that standard HART fits in 8 GB; same ops on the same tensors as a
    # resident run (the text encoder consumes no RNG), hence identical images
    tok, text = C.load_text(a.precision, dev)
    ctxs = [[x.cpu() for x in C.encode(text, tok, p["prompt"], a.precision)] for p in todo]
    del text
    torch.cuda.empty_cache()
    model = C.load_hart(a.precision, dev, a.impl)
    out.mkdir(parents=True, exist_ok=True)
    (out.parent / f"{name}.json").write_text(json.dumps({**C.run_config(a.impl, a.precision, a.attn),
                                                         "per_category": a.per_category}, indent=1))
    t0, times = time.time(), []
    for i, (p, ctx) in enumerate(zip(todo, ctxs)):
        torch.manual_seed(p["seed"])
        np.random.seed(p["seed"])
        torch.cuda.synchronize()
        t = time.perf_counter()
        img = C.generate(model, [x.to(dev) for x in ctx], p["seed"], a.precision)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
        (out / p["category"]).mkdir(parents=True, exist_ok=True)
        Image.fromarray((img[0].permute(1, 2, 0).float().cpu().numpy() * 255).astype(np.uint8)).save(
            out / p["category"] / f"{p['id']}.png")
        if i % 25 == 0:
            print(f"{name}: {i + 1}/{len(todo)}  {times[-1]:.2f}s/img  elapsed {time.time() - t0:.0f}s", flush=True)
    with open(C.RESULTS / "generation_times.jsonl", "a") as f:
        f.write(json.dumps({"variant": name, "n": len(todo), "mean_s": sum(times) / len(times),
                            "median_s": sorted(times)[len(times) // 2]}) + "\n")


if __name__ == "__main__":
    main()
