"""Generate the fixed MJHQ-30K quality subset with one MLX variant (resumable).

  .venv/bin/python -m eval.generate --variant mlx_fp16 --per_category 20

Images: results/images/<variant>[_seedoff<k>]/<category>/<mjhq id>.png ; seed = index in the set
(+ seed_offset, used to estimate seed-to-seed FID noise).
"""
import argparse
import json
import os
import time

from PIL import Image

from bench.bench import VARIANTS
from eval.prompts import quality_set
from mlx_hart.pipeline import Options, Pipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="mlx_fp16")
    ap.add_argument("--per_category", type=int, default=20)
    ap.add_argument("--seed_offset", type=int, default=0)
    a = ap.parse_args()
    name = a.variant + (f"_seedoff{a.seed_offset}" if a.seed_offset else "")
    out = os.path.join("results", "images", name)
    items = quality_set(a.per_category)
    todo = [p for p in items if not os.path.exists(os.path.join(out, p["category"], p["id"] + ".png"))]
    if not todo:
        print("nothing to do", name)
        return
    opt = Options(**VARIANTS[a.variant])
    if opt.cache_limit_gb < 0:
        opt.cache_limit_gb = 2  # bound MLX's buffer cache (no effect on outputs; avoids swapping)
    pipe = Pipeline(opt)
    t0 = time.time()
    times = []
    for i, p in enumerate(todo):
        img, T = pipe.generate(p["prompt"], seed=p["seed"] + a.seed_offset, timers=False)
        os.makedirs(os.path.join(out, p["category"]), exist_ok=True)
        Image.fromarray(img).save(os.path.join(out, p["category"], p["id"] + ".png"))
        times.append(T["total"])
        if i % 20 == 0:
            print(f"{name}: {i + 1}/{len(todo)}  {T['total']:.2f}s/img  elapsed {time.time() - t0:.0f}s", flush=True)
    with open(os.path.join("results", "generation_times.jsonl"), "a") as f:
        f.write(json.dumps({"variant": name, "n": len(todo), "mean_s": sum(times) / len(times)}) + "\n")


if __name__ == "__main__":
    main()
