"""Diffusion baseline: SDXL-Turbo via mlx-examples (pinned clone in baselines/mlx-examples), same protocol.

  .venv/bin/python -m bench.bench_sdxl [--quality 15]

Latency: batch 1, warm-up, median of timed runs, prompt -> decoded image, at
  512x512 / 1 step (SDXL-Turbo's native setting), 512x512 / 4 steps, and 1024x1024 / 4 steps
  (HART's resolution; outside SDXL-Turbo's training distribution, so latency only).
Quality (optional): the same MJHQ subset as HART at 512x512, 1 step.
(FLUX.1-schnell is gated on the Hub and SD-2.1-base was removed, so SDXL-Turbo is the available MLX baseline.)
"""
import argparse
import json
import os
import sys
import time

import mlx.core as mx
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "baselines", "mlx-examples", "stable_diffusion"))
from stable_diffusion import StableDiffusionXL  # noqa: E402

from bench.common import FootprintSampler, machine, summarize  # noqa: E402
from eval.prompts import quality_set, validation_set  # noqa: E402


def truncate(sd, prompt, max_tokens=77):
    """SDXL's CLIP text encoders take 77 tokens; diffusers truncates, mlx-examples does not (it crashes).
    Drop trailing words until both tokenizers fit."""
    words = prompt.split()
    while words and max(len(sd.tokenizer_1.tokenize(" ".join(words))),
                        len(sd.tokenizer_2.tokenize(" ".join(words)))) > max_tokens:
        words = words[:-1]
    return " ".join(words)


def run(sd, prompt, steps, size, seed):
    prompt = truncate(sd, prompt)
    t0 = time.perf_counter()
    lat = None
    for x in sd.generate_latents(prompt, n_images=1, cfg_weight=0.0, num_steps=steps, seed=seed,
                                 latent_size=(size // 8, size // 8)):
        mx.eval(x)
        lat = x
    img = sd.decode(lat)
    u8 = (mx.clip(img[0], 0, 1) * 255).astype(mx.uint8)
    mx.eval(u8)
    return np.array(u8), time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=6)
    ap.add_argument("--quality", type=int, default=0, help="per-category quality images (0 = skip)")
    a = ap.parse_args()
    t = time.perf_counter()
    sd = StableDiffusionXL("stabilityai/sdxl-turbo", float16=True)
    sd.ensure_models_are_loaded()
    load = time.perf_counter() - t
    prompts = validation_set()
    for cfg_name, steps, size in [("sdxl_turbo_512_1step", 1, 512), ("sdxl_turbo_512_4step", 4, 512),
                                  ("sdxl_turbo_1024_4step", 4, 1024)]:
        first = run(sd, prompts[0]["prompt"], steps, size, 0)[1]
        run(sd, prompts[1]["prompt"], steps, size, 1)
        times, peaks, mpeaks = [], [], []
        for r in range(a.runs):
            p = prompts[r % len(prompts)]
            mx.reset_peak_memory()
            with FootprintSampler() as fs:
                img, dt = run(sd, p["prompt"], steps, size, p["seed"])
            times.append(dt)
            peaks.append(fs.peak / 1e9)
            mpeaks.append(mx.get_peak_memory() / 1e9)
        Image.fromarray(img).save(f"results/smoke/{cfg_name}.png")
        rec = {"variant": cfg_name, "machine": machine(), "load_s": load, "first_gen_s": first,
               "stages": {"total": summarize(times)}, "footprint_peak_gb": max(peaks), "mlx_peak_gb": max(mpeaks),
               "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        with open("results/bench.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps({"variant": cfg_name, "total": round(rec["stages"]["total"]["median"], 3),
                          "first": round(first, 2), "footprint_gb": round(max(peaks), 2),
                          "mlx_peak_gb": round(max(mpeaks), 2)}), flush=True)
    if a.quality:
        out = "results/images/sdxl_turbo_512_1step"
        ts = []
        for p in quality_set(a.quality):
            f = os.path.join(out, p["category"], p["id"] + ".png")
            if os.path.exists(f):
                continue
            os.makedirs(os.path.dirname(f), exist_ok=True)
            img, dt = run(sd, p["prompt"], 1, 512, p["seed"])
            Image.fromarray(img).save(f)
            ts.append(dt)
        if ts:
            with open("results/generation_times.jsonl", "a") as fh:
                fh.write(json.dumps({"variant": "sdxl_turbo_512_1step", "n": len(ts), "mean_s": sum(ts) / len(ts)}) + "\n")


if __name__ == "__main__":
    main()
