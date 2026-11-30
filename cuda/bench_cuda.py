"""Latency + GPU-memory benchmark of the official CUDA implementations (batch 1, 1024x1024) -- the CUDA counterpart
of bench/bench_torch.py and bench/bench.py (same 10 validation prompts, seeds, settings and stage names).

  .venv-cuda/bin/python -m cuda.bench_cuda --impl upstream --precision fp16_half     # standard HART
  .venv-cuda/bin/python -m cuda.bench_cuda --impl fastvar  --precision fp16_half     # HART + FastVAR (official)

Protocol: cold load (timed) -> first generation (cuBLAS/cuDNN heuristics, autocast weight casts) reported
separately -> warm-up -> `runs` measured generations cycling over the validation prompts (seed = prompt index),
with device synchronization at every stage boundary -> cached-prompt pass (text encoder skipped) -> untimed pass
(no intermediate syncs) to quantify timer overhead.

Stages (seconds): text_load (--offload-text: host->GPU copy of the text-encoder weights; 0 otherwise) | text | ar_loop (si 0..12, i.e. scales 1x1..48x48) | final_scale (64x64 transformer pass, sampling,
last-stage conditioning) | diffusion (DiffLoss.sample, 8 steps) | decode (VAE fhat_to_img) | total;
ar_total = generation - diffusion - decode (bench_torch.py's definition); scales = per-scale times (si 0..12).
Memory (GB, 1e9 bytes): torch peak allocated (tensors) and reserved (caching allocator) per run -- overall, per phase
(text | HART generation) and per stage (peak_alloc_by_stage_gb, read at the timing syncs) -- and the process's
device memory as reported by NVML (incl. CUDA context and cuBLAS/cuDNN workspaces) sampled every 10 ms.
Records are appended to results/cuda/bench.jsonl (an OOM is recorded too).
"""
import argparse
import contextlib
import json
import os
import statistics
import time
import traceback

import numpy as np
import torch

from cuda import common as C

GB = 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", default="upstream", choices=C.IMPLS)
    ap.add_argument("--precision", default="fp16_half", choices=C.PRECISIONS)
    ap.add_argument("--attn", default=None, choices=["sdpa", "flash"], help="default: the implementation's own")
    ap.add_argument("--offload-text", action="store_true",
                    help="text-encoder weights in pinned host memory, copied to the GPU per prompt (timed as text_load)")
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--out", default=str(C.RESULTS / "bench.jsonl"))
    a = ap.parse_args()
    dev = C.setup(a.impl, "cuda", a.attn, a.precision)
    flags = C.set_math_flags(a.precision)
    from eval.prompts import validation_set

    variant = C.variant_name(a.impl, a.precision, a.attn) + ("_offload" if a.offload_text else "")
    info = {"variant": variant, **C.run_config(a.impl, a.precision, a.attn), "text_offload": a.offload_text,
            "math": flags,
            "machine": C.machine(), "checkpoints": C.checkpoint_hashes(), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    sync, clock = torch.cuda.synchronize, time.perf_counter
    stage = {"phase": "load"}
    try:
        _run(a, dev, info, stage, sync, clock, validation_set())
    except torch.cuda.OutOfMemoryError as e:
        info["error"] = "CUDA out of memory"
        info["error_phase"] = stage["phase"]
        info["error_detail"] = str(e).split("\n")[0][:400]
        info["mem_at_error_gb"] = {"allocated": torch.cuda.memory_allocated() / GB,
                                   "reserved": torch.cuda.memory_reserved() / GB,
                                   "peak_allocated": torch.cuda.max_memory_allocated() / GB}
        traceback.print_exc()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(info) + "\n")
    if "error" in info:
        print(json.dumps({"variant": variant, "error": info["error"], "phase": info["error_phase"],
                          **{k: round(v, 2) for k, v in info["mem_at_error_gb"].items()}}))
        return
    s = info["stages"]
    print(json.dumps({"variant": variant, "load_s": round(info["load_s"], 1), "first_gen_s": round(info["first_gen_s"], 2),
                      **{k: round(s[k]["median"], 3) for k in ("text_load", "text", "ar_loop", "final_scale", "diffusion", "decode", "total")},
                      "untimed": round(info["untimed_total"]["median"], 3),
                      "cached": round(info["cached_prompt_total"]["median"], 3),
                      "peak_alloc_gb": round(info["torch_peak_allocated_gb"], 2),
                      "peak_reserved_gb": round(info["torch_peak_reserved_gb"], 2),
                      "nvml_peak_gb": round(info["nvml_peak_gb"], 2),
                      **{k: round(v, 2) for k, v in info["peak_by_phase_gb"].items()},
                      "stage_peaks": {k: round(v, 2) for k, v in info["peak_alloc_by_stage_gb"].items()}}))


def _run(a, dev, info, stage, sync, clock, prompts):
    t0 = clock()
    with C.GPUMemSampler() as gl:
        tok, text = C.load_text(a.precision, "cpu" if a.offload_text else dev)
        text_ctx = C.OffloadedModule(text, dev) if a.offload_text else contextlib.nullcontext(text)
        model = C.load_hart(a.precision, dev, a.impl)
        sync()
    info["load_s"] = clock() - t0
    info["mem_after_load_gb"] = {"allocated": torch.cuda.memory_allocated() / GB,
                                 "reserved": torch.cuda.memory_reserved() / GB, "nvml": gl.used() / GB}
    info["nvml_load_peak_gb"] = gl.peak / GB

    # ---- stage timers (instance-level wrappers, as bench_torch.py; sync only when timing) ----
    S = {"timed": True, "scale_end": {}, "diff": (0, 0), "dec": (0, 0), "smem": {}}

    def mark(key):  # peak allocated since the previous mark (called right after a device sync)
        S["smem"][key] = torch.cuda.max_memory_allocated() / GB
        torch.cuda.reset_peak_memory_stats()
    quant, vae = model.vae_quant_proxy[0], model.vae_proxy[0]
    o_next, o_diff, o_dec = quant.get_next_autoregressive_input, model.diffloss.sample, vae.fhat_to_img

    def next_t(si, *args, **kw):
        out = o_next(si, *args, **kw)
        if S["timed"]:
            sync()
            S["scale_end"][si] = clock()
            if si == 12:
                mark("ar_loop")
        return out

    def span(fn, key, mem_before, mem_after):
        def f(*args, **kw):
            if not S["timed"]:
                return fn(*args, **kw)
            sync()
            t = clock()
            mark(mem_before)
            out = fn(*args, **kw)
            sync()
            S[key] = (t, clock())
            mark(mem_after)
            return out
        return f

    quant.get_next_autoregressive_input = next_t
    model.diffloss.sample = span(o_diff, "diff", "final_scale", "diffusion")
    vae.fhat_to_img = span(o_dec, "dec", "between_diffusion_and_decode", "decode")

    def gen(p, ctx=None, timed=True, seed=None):
        seed = p["seed"] if seed is None else seed
        S["timed"] = timed
        S["scale_end"].clear()
        S["smem"].clear()
        torch.manual_seed(seed)
        np.random.seed(seed)
        sync()
        ts = clock()
        tl = ts
        if ctx is None:
            with text_ctx as tm:
                if timed:
                    sync()
                tl = clock()
                ctx = C.encode(tm, tok, p["prompt"], a.precision)
                if timed:
                    sync()
        mem_text = (torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved())
        if timed:  # per-phase peaks: text phase above, HART generation (AR + diffusion + decode) below
            torch.cuda.reset_peak_memory_stats()
        t1 = clock()
        img = C.generate(model, ctx, seed, a.precision)
        sync()
        t2 = clock()
        T = {"total": t2 - ts}
        if timed:
            T["mem"] = {"text_alloc": mem_text[0] / GB, "text_reserved": mem_text[1] / GB,
                        "hart_alloc": max([torch.cuda.max_memory_allocated() / GB, *S["smem"].values()]),
                        "hart_reserved": torch.cuda.max_memory_reserved() / GB}
            T["mem_stages"] = dict(S["smem"])
            e = S["scale_end"]
            d0, d1 = S["diff"]
            c0, c1 = S["dec"]
            T.update(text_load=tl - ts, text=t1 - tl, ar_loop=e[12] - t1, final_scale=d0 - e[12], diffusion=d1 - d0, decode=c1 - c0,
                     ar_total=(t2 - t1) - (d1 - d0) - (c1 - c0),
                     scales=[e[0] - t1] + [e[i] - e[i - 1] for i in range(1, 13)])
        return img, T

    stage["phase"] = "first_generation"
    img, T0 = gen(prompts[0])
    info["first_gen_s"] = T0["total"]
    os.makedirs(C.RESULTS / "samples", exist_ok=True)
    from PIL import Image
    Image.fromarray((img[0].permute(1, 2, 0).float().cpu().numpy() * 255).astype(np.uint8)).save(
        C.RESULTS / "samples" / f"{info['variant']}_000.png")
    stage["phase"] = "warmup"
    for i in range(a.warmup):
        gen(prompts[(i + 1) % len(prompts)])

    stage["phase"] = "measured"
    info["gpu_state_before"] = C.gpu_state()
    keys = ["text_load", "text", "ar_loop", "final_scale", "diffusion", "decode", "ar_total", "total"]
    rec = {k: [] for k in keys}
    per_scale, alloc, reserved, nvml, phase_mem, stage_mem = [], [], [], [], [], []
    for r in range(a.runs):
        p = prompts[r % len(prompts)]
        torch.cuda.reset_peak_memory_stats()
        with C.GPUMemSampler() as gs:
            _, T = gen(p)
        alloc.append(max(T["mem"]["text_alloc"], T["mem"]["hart_alloc"]))
        reserved.append(max(T["mem"]["text_reserved"], T["mem"]["hart_reserved"]))
        phase_mem.append(T["mem"])
        stage_mem.append(T["mem_stages"])
        nvml.append(gs.peak / GB)
        for k in keys:
            rec[k].append(T[k])
        per_scale.append(T["scales"])
    info["gpu_state_after"] = C.gpu_state()
    info["stages"] = {k: C.summarize(v) for k, v in rec.items()}
    info["per_scale_median"] = [statistics.median(s[i] for s in per_scale) for i in range(13)]
    info["torch_peak_allocated_gb"] = max(alloc)
    info["torch_peak_reserved_gb"] = max(reserved)
    info["nvml_peak_gb"] = max(nvml)
    info["peak_by_phase_gb"] = {k: max(m[k] for m in phase_mem) for k in phase_mem[0]}
    info["peak_alloc_by_stage_gb"] = {k: max(m[k] for m in stage_mem) for k in stage_mem[0]}
    info["raw_totals"] = rec["total"]

    stage["phase"] = "cached_prompt"
    with text_ctx as tm:
        ctx = C.encode(tm, tok, prompts[0]["prompt"], a.precision)
    cached = [gen(prompts[0], ctx=ctx, timed=False, seed=r)[1]["total"] for r in range(max(3, a.runs // 2))]
    info["cached_prompt_total"] = C.summarize(cached)

    stage["phase"] = "untimed"
    untimed = [gen(prompts[r % len(prompts)], timed=False)[1]["total"] for r in range(max(3, a.runs // 2))]
    info["untimed_total"] = C.summarize(untimed)
    info["gpu_state_end"] = C.gpu_state()


if __name__ == "__main__":
    main()
