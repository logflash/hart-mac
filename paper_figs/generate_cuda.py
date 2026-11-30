"""Reproduce the ten prompts of HART paper Figures 11-12 with the official CUDA implementations.

  .venv-cuda/bin/python -m paper_figs.generate_cuda --impl upstream    # official CUDA HART
  .venv-cuda/bin/python -m paper_figs.generate_cuda --impl fastvar     # official CUDA HART + FastVAR

Configuration = the existing benchmark configuration (cuda/bench_cuda.py variants cuda_fp16_half_offload and
cuda_fp16_half_fastvar_offload in results/cuda/bench.jsonl): fp16 weights + torch.autocast(cuda, fp16); text-encoder
weights in pinned host memory, copied to the GPU for each prompt (the 8 GB GPU cannot hold them next to HART);
PyTorch SDPA (upstream) / flash-attn 2 (official FastVAR fork, which requires it); cfg 4.5, more_smooth, top-k
600/300, 8 diffusion steps, 300-token context with the system prompt, 1024x1024, batch 1.
Seeds: paper_figs/prompts.py (seed = index in figure order) -> torch.manual_seed, np.random.seed, g_seed.

Protocol: load (timed) -> 2 warm-up generations (discarded) -> for each prompt: `--repeats` timed generations (device
sync at every stage boundary; stage definitions identical to bench_cuda.py) and one untimed generation (no
intermediate syncs). The first repeat's image is saved; every repeat and the untimed run must give a bit-identical
image (checked and recorded). Output: results/paper_figs/<variant>/<id>.png + run.json.
"""
import argparse
import hashlib
import io
import json
import os
import statistics
import time

import numpy as np
import torch
from PIL import Image

from cuda import common as C
from paper_figs.prompts import OUT, PAPER, PROMPTS, write_json

GB = 1e9
STAGES = ["text_load", "text", "ar_loop", "final_scale", "diffusion", "decode", "ar_total", "total"]


def to_u8(img):
    return (img[0].permute(1, 2, 0).float().cpu().numpy() * 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", default="upstream", choices=["upstream", "fastvar"])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    precision = "fp16_half"
    dev = C.setup(a.impl, "cuda", None, precision)
    flags = C.set_math_flags(precision)
    variant = C.variant_name(a.impl, precision) + "_offload"
    out_dir = os.path.join(a.out, variant)
    os.makedirs(out_dir, exist_ok=True)
    write_json(os.path.join(a.out, "prompts.json"))
    sync, clock = torch.cuda.synchronize, time.perf_counter

    t0 = clock()
    tok, text = C.load_text(precision, "cpu")
    text_ctx = C.OffloadedModule(text, dev)
    model = C.load_hart(precision, dev, a.impl)
    sync()
    load_s = clock() - t0

    # ---- stage timers: identical definitions to cuda/bench_cuda.py ----
    S = {"timed": True, "scale_end": {}, "diff": (0, 0), "dec": (0, 0), "smem": {}}
    quant, vae = model.vae_quant_proxy[0], model.vae_proxy[0]
    o_next, o_diff, o_dec = quant.get_next_autoregressive_input, model.diffloss.sample, vae.fhat_to_img

    def mark(key):
        S["smem"][key] = torch.cuda.max_memory_allocated() / GB
        torch.cuda.reset_peak_memory_stats()

    def next_t(si, *args, **kw):
        out = o_next(si, *args, **kw)
        if S["timed"]:
            sync()
            S["scale_end"][si] = clock()
            if si == 12:
                mark("ar_loop")
        return out

    def span(fn, key, before, after):
        def f(*args, **kw):
            if not S["timed"]:
                return fn(*args, **kw)
            sync()
            t = clock()
            mark(before)
            out = fn(*args, **kw)
            sync()
            S[key] = (t, clock())
            mark(after)
            return out
        return f

    quant.get_next_autoregressive_input = next_t
    model.diffloss.sample = span(o_diff, "diff", "final_scale", "diffusion")
    vae.fhat_to_img = span(o_dec, "dec", "between_diffusion_and_decode", "decode")

    def gen(p, timed=True):
        S["timed"] = timed
        S["scale_end"].clear()
        S["smem"].clear()
        torch.manual_seed(p["seed"])
        np.random.seed(p["seed"])
        sync()
        ts = clock()
        with text_ctx as tm:
            if timed:
                sync()
            tl = clock()
            ctx = C.encode(tm, tok, p["prompt"], precision)
            if timed:
                sync()
        if timed:
            mark("text_phase")
        t1 = clock()
        img = C.generate(model, ctx, p["seed"], precision)
        sync()
        t2 = clock()
        T = {"total": t2 - ts}
        if timed:
            e = S["scale_end"]
            d0, d1 = S["diff"]
            c0, c1 = S["dec"]
            T.update(text_load=tl - ts, text=t1 - tl, ar_loop=e[12] - t1, final_scale=d0 - e[12],
                     diffusion=d1 - d0, decode=c1 - c0, ar_total=(t2 - t1) - (d1 - d0) - (c1 - c0),
                     scales=[e[0] - t1] + [e[i] - e[i - 1] for i in range(1, 13)],
                     mem_stages=dict(S["smem"]))
        return to_u8(img), T

    for i in range(a.warmup):
        gen(PROMPTS[i % len(PROMPTS)])

    rows = []
    for p in PROMPTS:
        reps, imgs, peaks = [], [], []
        for r in range(a.repeats):
            torch.cuda.reset_peak_memory_stats()
            with C.GPUMemSampler() as gs:
                u8, T = gen(p)
            reps.append(T)
            imgs.append(u8)
            peaks.append({"alloc_gb": max(T["mem_stages"].values()),
                          "reserved_gb": torch.cuda.max_memory_reserved() / GB, "nvml_gb": gs.peak / GB})
        u8_untimed, Tu = gen(p, timed=False)
        identical = all(np.array_equal(imgs[0], x) for x in imgs[1:] + [u8_untimed])
        buf = io.BytesIO()
        Image.fromarray(imgs[0]).save(buf, format="PNG")
        png = buf.getvalue()
        fname = f"{p['id']}.png"
        with open(os.path.join(out_dir, fname), "wb") as f:
            f.write(png)
        row = {"id": p["id"], "seed": p["seed"], "prompt": p["prompt"], "file": fname,
               "png_sha256": hashlib.sha256(png).hexdigest(),
               "pixels_sha256": hashlib.sha256(imgs[0].tobytes()).hexdigest(),
               "bit_identical_across_runs": identical,
               "latency_s": {k: statistics.median(t[k] for t in reps) for k in STAGES},
               "latency_s_runs": {k: [t[k] for t in reps] for k in STAGES},
               "untimed_total_s": Tu["total"],
               "per_scale_s": [statistics.median(t["scales"][i] for t in reps) for i in range(13)],
               "peak_alloc_by_stage_gb": {k: max(t["mem_stages"][k] for t in reps) for k in reps[0]["mem_stages"]},
               "peak_gb": {k: max(x[k] for x in peaks) for k in peaks[0]}}
        rows.append(row)
        print(json.dumps({"id": p["id"], "total_s": round(row["latency_s"]["total"], 3),
                          "final_scale_s": round(row["latency_s"]["final_scale"], 3),
                          "untimed_s": round(Tu["total"], 3), "peak_alloc_gb": round(row["peak_gb"]["alloc_gb"], 2),
                          "identical": identical}), flush=True)

    summary = {k: statistics.median(r["latency_s"][k] for r in rows) for k in STAGES}
    summary["untimed_total"] = statistics.median(r["untimed_total_s"] for r in rows)
    summary["total_excl_text_load"] = statistics.median(r["latency_s"]["total"] - r["latency_s"]["text_load"]
                                                        for r in rows)
    run = {"variant": variant, "experiment": "HART paper Figures 11-12 prompts", "paper": PAPER,
           **C.run_config(a.impl, precision), "text_offload": True, "math": flags,
           "protocol": {"warmup": a.warmup, "repeats": a.repeats, "stage_sync": True, "untimed_run": True,
                        "stage_definitions": "cuda/bench_cuda.py"},
           "load_s": load_s, "summary_median_over_prompts_s": summary,
           "peak_gb_max_over_prompts": {k: max(r["peak_gb"][k] for r in rows) for k in rows[0]["peak_gb"]},
           "all_bit_identical": all(r["bit_identical_across_runs"] for r in rows),
           "images": rows, "machine": C.machine(), "checkpoints": C.checkpoint_hashes(),
           "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(out_dir, "run.json"), "w", encoding="utf-8") as f:
        json.dump(run, f, indent=1, ensure_ascii=False)
    print(json.dumps({"variant": variant, "load_s": round(load_s, 1),
                      **{k: round(v, 3) for k, v in summary.items()}, "all_identical": run["all_bit_identical"]}))


if __name__ == "__main__":
    main()
