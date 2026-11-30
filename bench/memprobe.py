"""Per-stage peak memory of one generation (MLX), to find what dominates the footprint.

  .venv/bin/python -m bench.memprobe --variant mlx_fp16 [--cache_limit_gb 0]
"""
import argparse
import json

import mlx.core as mx

from bench.bench import VARIANTS, FootprintSampler
from eval.prompts import validation_set
from mlx_hart.pipeline import Options, Pipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="mlx_fp16")
    ap.add_argument("--cache_limit_gb", type=float, default=-1)
    ap.add_argument("--free_text", action="store_true", help="drop the text encoder after encoding")
    a = ap.parse_args()
    if a.cache_limit_gb >= 0:
        mx.set_cache_limit(int(a.cache_limit_gb * 1e9))
    pipe = Pipeline(Options(**VARIANTS[a.variant]))
    weights = mx.get_active_memory() / 1e9
    p = validation_set()[0]["prompt"]
    pipe.generate(p, seed=0)  # warm
    ctx = pipe.encode(p)
    mx.eval(ctx[0])
    if a.free_text:
        pipe.text = None
        mx.clear_cache()
    base = mx.get_active_memory() / 1e9
    mx.reset_peak_memory()
    with FootprintSampler() as fs:
        _, T = pipe.generate(ctx=ctx, seed=0)
    out = {"variant": a.variant, "cache_limit_gb": a.cache_limit_gb, "free_text": a.free_text,
           "weights_active_gb": weights, "active_before_gen_gb": base,
           "peak_gen_gb": mx.get_peak_memory() / 1e9, "footprint_peak_gb": fs.peak / 1e9,
           "cache_gb_after": mx.get_cache_memory() / 1e9, "total_s": T["total"]}
    # stage-isolated peaks: re-run with resets at the boundaries is not possible inside generate,
    # so measure the final-scale attention + KV cache analytically for comparison
    kv = 2 * 24 * 2 * 9750 * 1536 * (2 if "fp16" in a.variant or "bf16" in a.variant else 4)
    out["kv_cache_analytic_gb"] = kv / 1e9
    print(json.dumps(out))
    with open("results/memprobe.jsonl", "a") as f:
        f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
