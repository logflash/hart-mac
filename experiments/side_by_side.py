"""Same-prompt, same-seed images for several option overrides (one model load), plus a contact sheet.

Iteration set: the 10 fixed validation prompts (one per MJHQ category, seeds 0-9).

  .venv/bin/python -m experiments.side_by_side --name trim --variants base naive k1hb
"""
import argparse
import json
import os
import time

from PIL import Image, ImageDraw

from eval.prompts import validation_set
from mlx_hart.pipeline import Options, Pipeline

VARIANTS = {
    "base": {},
    "fastvar": dict(fastvar=True),
    "naive_trim": dict(pad_keep=0),
    "trim_k1_head_bias": dict(pad_keep=1, head_full_max=True, pad_bias=True),
    "trim_k8_head_bias": dict(pad_keep=8, head_full_max=True, pad_bias=True),
    "trim_k32_head_bias": dict(pad_keep=32, head_full_max=True, pad_bias=True),
    "sparse_F3L2_27": dict(sparse_attn_from=27, sparse_first=3, sparse_local=2),
    "sparse_F3L3_64": dict(sparse_attn_from=64, sparse_first=3, sparse_local=3),
    "sparse_F3L4_64": dict(sparse_attn_from=64, sparse_first=3, sparse_local=4),
    "sparse_F6L3_64": dict(sparse_attn_from=64, sparse_first=6, sparse_local=3),
}


def sheet(name, variants, n, size=200):
    W = size
    im = Image.new("RGB", (W * len(variants), (W + 14) * n + 2), "white")
    d = ImageDraw.Draw(im)
    for j, v in enumerate(variants):
        d.text((j * W + 3, 1), v[:32], fill="black")
        for i in range(n):
            p = f"results/v2/sbs/{name}/{v}/{i:03d}.png"
            if os.path.exists(p):
                im.paste(Image.open(p).resize((W, W)), (j * W, 14 + i * (W + 14)))
    out = f"results/v2/sbs/{name}/contact.png"
    im.save(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=10)
    a = ap.parse_args()
    pipe = Pipeline(Options(dtype="float16", text_dtype="float16", vae_dtype="float16", cache_limit_gb=2))
    prompts = validation_set()[: a.n]
    log = {}
    for v in a.variants:
        base = dict(pipe.opt.__dict__)
        for k, val in VARIANTS[v].items():
            setattr(pipe.opt, k, val)
        os.makedirs(f"results/v2/sbs/{a.name}/{v}", exist_ok=True)
        ts = []
        for p in prompts:
            img, T = pipe.generate(p["prompt"], seed=p["seed"])
            Image.fromarray(img).save(f"results/v2/sbs/{a.name}/{v}/{p['seed']:03d}.png")
            ts.append(T["total"])
        log[v] = {"overrides": VARIANTS[v], "mean_s": sum(ts[1:]) / max(1, len(ts) - 1)}
        for k, val in base.items():
            setattr(pipe.opt, k, val)
        print(v, json.dumps(log[v]), flush=True)
    json.dump({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "variants": log},
              open(f"results/v2/sbs/{a.name}/log.json", "w"), indent=1)
    print(sheet(a.name, a.variants, a.n))


if __name__ == "__main__":
    main()
