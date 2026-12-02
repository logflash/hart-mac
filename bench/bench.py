"""Latency + memory benchmark for the MLX HART port.

  .venv/bin/python -m bench.bench --variant mlx_fp16 [--runs 10 --warmup 2]

Protocol (plan "Latency and memory benchmarks"): batch 1, 1024x1024, upstream defaults;
cold load time; first generation (graph build + kernel JIT) reported separately; warm-up;
measured runs over the 10 validation prompts with mx.eval at stage boundaries; a cached-prompt
pass (text encoder skipped); one untimed-stages pass to measure timer overhead.
Memory: MLX peak (mx.get_peak_memory) and process physical footprint sampled every 50 ms
(the OS-level number, comparable across frameworks).
"""
import argparse
import ctypes
import json
import os
import platform
import statistics
import subprocess
import threading
import time

import mlx.core as mx

from mlx_hart.pipeline import Options, Pipeline
from eval.prompts import validation_set

VARIANTS = {
    "mlx_fp32": dict(dtype="float32", text_dtype="float32", vae_dtype="float32"),
    "mlx_fp16": dict(dtype="float16", text_dtype="float16", vae_dtype="float16"),
    "mlx_fp16_textfp32": dict(dtype="float16", text_dtype="float32", vae_dtype="float16"),
    "mlx_bf16": dict(dtype="bfloat16", text_dtype="bfloat16", vae_dtype="bfloat16"),
    "mlx_fp16_prealloc": dict(dtype="float16", text_dtype="float16", vae_dtype="float16", kv="prealloc"),
    "mlx_fp16_nosync": dict(dtype="float16", text_dtype="float16", vae_dtype="float16", sync_per_scale=False),
    "mlx_fp16_compile": dict(dtype="float16", text_dtype="float16", vae_dtype="float16", compile=True),
    "mlx_fp16_trim": dict(dtype="float16", text_dtype="float16", vae_dtype="float16", trim_padding=True),
    "mlx_fp16_w8": dict(dtype="float16", text_dtype="float16", vae_dtype="float16", quant_bits=8),
    "mlx_fp16_w4": dict(dtype="float16", text_dtype="float16", vae_dtype="float16", quant_bits=4),
    "mlx_fp16_textw4": dict(dtype="float16", text_dtype="float16", vae_dtype="float16", text_quant_bits=4),
    "mlx_fp16_fastvar": dict(dtype="float16", text_dtype="float16", vae_dtype="float16", fastvar=True),
    # diagnostic (v3): FastVAR with the residual stream in fp32 at the pruned scales (official-fp16-like selection)
    "mlx_fp16_fastvar_fp32res": dict(dtype="float16", text_dtype="float16", vae_dtype="float16", fastvar=True,
                                     fastvar_fp32_residual=True),
    "mlx_fp16_lowmem": dict(dtype="float16", text_dtype="float16", vae_dtype="float16", kv="prealloc",
                            cache_limit_gb=0, free_kv_early=True),
    "mlx_fp16_lowmem_textw4": dict(dtype="float16", text_dtype="float16", vae_dtype="float16", kv="prealloc",
                                   cache_limit_gb=0, free_kv_early=True, text_quant_bits=4),
    "mlx_fp16_fastvar_lowmem": dict(dtype="float16", text_dtype="float16", vae_dtype="float16", kv="prealloc",
                                    cache_limit_gb=0, free_kv_early=True, fastvar=True),
    "mlx_fp16_trimk64": dict(dtype="float16", text_dtype="float16", vae_dtype="float16", pad_keep=64,
                             pad_bias=True, head_full_max=True),
    "mlx_fp16_trimk128": dict(dtype="float16", text_dtype="float16", vae_dtype="float16", pad_keep=128,
                              pad_bias=True, head_full_max=True),
    "mlx_fp16_w4jit": dict(dtype="float16", text_dtype="float16", vae_dtype="float16", quant_bits=4, quant_jit_rows=512),
    # best MLX configurations (round 2): speed + memory
    "mlx_best": dict(dtype="float16", text_dtype="float16", vae_dtype="float16", fastvar=True, kv="prealloc",
                     cache_limit_gb=0, free_kv_early=True, quant_bits=4, quant_jit_rows=512, text_quant_bits=4),
    # ablations of mlx_best (which W4 component costs CLIP at N=500)
    "mlx_best_textfp16": dict(dtype="float16", text_dtype="float16", vae_dtype="float16", fastvar=True, kv="prealloc",
                              cache_limit_gb=0, free_kv_early=True, quant_bits=4, quant_jit_rows=512),
    "mlx_fast_lowmem_textw4": dict(dtype="float16", text_dtype="float16", vae_dtype="float16", fastvar=True,
                                   kv="prealloc", cache_limit_gb=0, free_kv_early=True, text_quant_bits=4),
    "mlx_fast_lowmem": dict(dtype="float16", text_dtype="float16", vae_dtype="float16", fastvar=True, kv="prealloc",
                            cache_limit_gb=0, free_kv_early=True),
    "mlx_fp16_sparse": dict(dtype="float16", text_dtype="float16", vae_dtype="float16", sparse_attn_from=27),
    "mlx_fp16_fastvar_sparse": dict(dtype="float16", text_dtype="float16", vae_dtype="float16", fastvar=True,
                                    sparse_attn_from=27),
}


from bench.common import FootprintSampler, machine, phys_footprint, summarize  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="mlx_fp16")
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--out", default="results/bench.jsonl")
    ap.add_argument("--cache_limit_gb", type=float, default=None,
                    help="override MLX buffer-cache limit (use on 16/24 GB Macs; does not change latency)")
    ap.add_argument("--device", default="gpu", choices=("gpu", "cpu"),
                    help="MLX device; cpu results are recorded as '<variant>_cpu'")
    a = ap.parse_args()
    opt = Options(device=a.device, **VARIANTS[a.variant])
    if a.cache_limit_gb is not None:  # a cap: never loosen a variant's own (lower) limit
        opt.cache_limit_gb = a.cache_limit_gb if opt.cache_limit_gb < 0 else min(opt.cache_limit_gb, a.cache_limit_gb)
    prompts = validation_set()
    variant = a.variant + ("_cpu" if a.device == "cpu" else "")  # keep CPU rows distinct from GPU rows
    info = {"variant": variant, "options": opt.__dict__, "machine": machine(),
            "time": time.strftime("%Y-%m-%d %H:%M:%S")}

    mx.reset_peak_memory()
    with FootprintSampler() as fs_load:
        pipe = Pipeline(opt)
    info["load_s"] = pipe.load_time
    info["mem_after_load_gb"] = mx.get_active_memory() / 1e9
    info["footprint_load_peak_gb"] = fs_load.peak / 1e9

    _, T0 = pipe.generate(prompts[0]["prompt"], seed=0)
    info["first_gen_s"] = T0["total"]
    for i in range(a.warmup):
        pipe.generate(prompts[(i + 1) % len(prompts)]["prompt"], seed=i + 1)

    stage_keys = ["text", "ar_loop", "final_scale", "diffusion", "decode", "total"]
    rec = {k: [] for k in stage_keys}
    per_scale = []
    mlx_peaks, fp_peaks = [], []
    for r in range(a.runs):
        p = prompts[r % len(prompts)]
        mx.reset_peak_memory()
        with FootprintSampler() as fs:
            _, T = pipe.generate(p["prompt"], seed=p["seed"])
        mlx_peaks.append(mx.get_peak_memory() / 1e9)
        fp_peaks.append(fs.peak / 1e9)
        for k in stage_keys:
            rec[k].append(T[k])
        per_scale.append(T["scales"])
    info["stages"] = {k: summarize(v) for k, v in rec.items()}
    info["per_scale_median"] = [statistics.median(s[i] for s in per_scale) for i in range(len(per_scale[0]))]
    info["mlx_peak_gb"] = max(mlx_peaks)
    info["footprint_peak_gb"] = max(fp_peaks)

    # cached prompt: text encoder skipped
    ctx = pipe.encode(prompts[0]["prompt"])
    mx.eval(ctx[0])
    cached = []
    for r in range(max(3, a.runs // 2)):
        _, T = pipe.generate(ctx=ctx, seed=r)
        cached.append(T["total"])
    info["cached_prompt_total"] = summarize(cached)

    # timer overhead: no stage syncs at all
    pipe.opt.sync_per_scale = False
    untimed = []
    for r in range(3):
        t = time.perf_counter()
        pipe.generate(prompts[r]["prompt"], seed=r, timers=False)
        untimed.append(time.perf_counter() - t)
    pipe.opt.sync_per_scale = opt.sync_per_scale
    info["untimed_total"] = summarize(untimed)
    info["machine_after"] = {"thermal": machine()["thermal"]}

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(info) + "\n")
    s = info["stages"]
    print(json.dumps({"variant": a.variant, "load_s": round(info["load_s"], 2), "first_gen_s": round(info["first_gen_s"], 2),
                      **{k: round(s[k]["median"], 3) for k in stage_keys},
                      "cached": round(info["cached_prompt_total"]["median"], 3),
                      "untimed": round(info["untimed_total"]["median"], 3),
                      "mlx_peak_gb": round(info["mlx_peak_gb"], 2), "footprint_gb": round(info["footprint_peak_gb"], 2)}))


if __name__ == "__main__":
    main()
