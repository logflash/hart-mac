"""Diffusion baseline: FLUX.1-schnell in MLX (Argmax DiffusionKit 0.5.2, its pinned mlx 0.17.3; run in .venv-flux).

  .venv-flux/bin/python -m bench.bench_flux --runs 3 [--quality 5 --quality_size 512]

Weights (ungated, Apache-2.0 transformer): argmaxinc/mlx-FLUX.1-schnell@3e96c55, text encoders (CLIP-L, T5-XXL)
argmaxinc/stable-diffusion@7b7a994. bf16 weights + bf16 activations (DiffusionKit w16/a16), 4 steps (schnell),
cfg 0, low_memory_mode off (models stay resident; the footprint is reported). Prompts are truncated to the
77-token CLIP / 256-token T5 limits. Same protocol as the other baselines: warm-up, median of timed runs.
"""
import argparse
import json
import os
import sys
import time

import mlx.core as mx
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bench.common import FootprintSampler, machine, summarize  # noqa: E402
from eval.prompts import quality_set, validation_set  # noqa: E402


def truncate(pipe, prompt):
    words = prompt.split()

    def fits(ws):
        t = " ".join(ws)
        return len(pipe.tokenizer_l.tokenize(t)) <= 77 and len(pipe.t5_tokenizer.tokenize(t)) <= 256

    while words and not fits(words):
        words = words[:-1]
    return " ".join(words)


def run(pipe, prompt, size, seed, steps=4):
    t0 = time.perf_counter()
    out = pipe.generate_image(truncate(pipe, prompt), num_steps=steps, cfg_weight=0.0,
                              latent_size=(size // 8, size // 8), seed=seed, verbose=False)
    img = out[0] if isinstance(out, tuple) else out
    arr = np.array(img)
    return arr, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--quality", type=int, default=0)
    ap.add_argument("--quality_size", type=int, default=512)
    ap.add_argument("--out", default="results/v2/bench_baselines.jsonl")
    a = ap.parse_args()
    from diffusionkit.mlx import FluxPipeline
    t = time.perf_counter()
    with FootprintSampler() as fl:
        pipe = FluxPipeline(model_version="argmaxinc/mlx-FLUX.1-schnell", low_memory_mode=False, w16=True, a16=True)
        pipe.ensure_models_are_loaded() if hasattr(pipe, "ensure_models_are_loaded") else None
    load = time.perf_counter() - t
    prompts = validation_set()
    os.makedirs("results/v2/baseline_samples", exist_ok=True)
    for size in (1024, 512):
        first = run(pipe, prompts[0]["prompt"], size, 0)[1]
        times, peaks = [], []
        for r in range(a.runs):
            p = prompts[r % len(prompts)]
            with FootprintSampler() as fs:
                img, dt = run(pipe, p["prompt"], size, p["seed"])
            times.append(dt)
            peaks.append(fs.peak / 1e9)
            Image.fromarray(img.squeeze()).save(f"results/v2/baseline_samples/flux_{size}_{p['seed']:03d}.png")
        rec = {"variant": f"flux_schnell_{size}_4step", "machine": machine(), "load_s": load, "first_gen_s": first,
               "stages": {"total": summarize(times)}, "footprint_peak_gb": max(peaks),
               "footprint_load_peak_gb": fl.peak / 1e9, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps({"variant": rec["variant"], "total": round(rec["stages"]["total"]["median"], 2),
                          "first": round(first, 1), "footprint_gb": round(max(peaks), 1)}), flush=True)
    if a.quality:
        out = f"results/images/flux_schnell_{a.quality_size}"
        for p in quality_set(a.quality):
            f = os.path.join(out, p["category"], p["id"] + ".png")
            if os.path.exists(f):
                continue
            os.makedirs(os.path.dirname(f), exist_ok=True)
            img, _ = run(pipe, p["prompt"], a.quality_size, p["seed"])
            Image.fromarray(img.squeeze()).save(f)


if __name__ == "__main__":
    main()
