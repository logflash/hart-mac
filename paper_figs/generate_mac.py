"""Mac counterpart of paper_figs/generate_cuda.py: the same ten prompts and seeds with the existing Mac
configurations, written to the same layout (results/paper_figs/<variant>/<id>.png + run.json, same schema), so that
paper_figs/make_figure.py shows them next to the CUDA columns.

  .venv/bin/python -m paper_figs.generate_mac --variant mlx_fp16                  # any bench/bench.py VARIANTS key
  .venv/bin/python -m paper_figs.generate_mac --variant mlx_fp16_fastvar
  .venv-ref/bin/python -m paper_figs.generate_mac --variant torch_mps_fp16        # upstream on MPS, as bench_torch.py
  .venv-ref/bin/python -m paper_figs.generate_mac --variant torch_mps_fp16_fastvar   #   + reference/mps_opts FastVAR

torch variants: torch_<device>_<fp16|none>[_half][_fastvar], parsed exactly like bench/bench_torch.py's naming
(fp16 = autocast fp16 with fp32 weights, _half = fp16 weights). MLX runs use the existing VARIANTS options as-is.
Protocol (as the CUDA run): 2 warm-up generations, `--repeats` timed generations per prompt (stage syncs on), one
untimed generation; the first image is saved and all runs of a prompt are checked for bit-identity.

Written and smoke-tested on Linux (torch path, --variant torch_cpu_none); not yet run on Apple hardware.
"""
import argparse
import hashlib
import io
import json
import os
import platform
import statistics
import sys
import threading
import time

import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from paper_figs.prompts import OUT, PAPER, PROMPTS, write_json  # noqa: E402

STAGES = ["text", "ar_loop", "final_scale", "diffusion", "decode", "total"]


# ----------------------------------------------------------------------------- Mac helpers (with a non-Mac fallback)
def mac_helpers():
    try:
        from bench.common import FootprintSampler, machine  # macOS libproc
        return FootprintSampler, machine
    except OSError:
        import psutil

        class RSSSampler:  # fallback for smoke tests off macOS: resident set size
            def __enter__(self):
                self.peak, self._stop = psutil.Process().memory_info().rss, threading.Event()
                self._t = threading.Thread(target=self._run, daemon=True)
                self._t.start()
                return self

            def _run(self):
                while not self._stop.is_set():
                    self.peak = max(self.peak, psutil.Process().memory_info().rss)
                    time.sleep(0.05)

            def __exit__(self, *a):
                self._stop.set()
                self._t.join()
        return RSSSampler, lambda: {"platform": platform.platform(), "processor": platform.processor(),
                                    "note": "not macOS: footprint = RSS"}


# ----------------------------------------------------------------------------- MLX (as bench/bench.py)
def mlx_runner(variant):
    import mlx.core as mx
    from bench.bench import VARIANTS
    from mlx_hart.pipeline import Options, Pipeline
    Sampler, machine = mac_helpers()
    opt = Options(**VARIANTS[variant])
    pipe = Pipeline(opt)

    def gen(p, timed=True):
        if not timed:  # as bench.py's untimed pass: no per-scale / stage syncs
            keep = pipe.opt.sync_per_scale  # (pipe.opt is opt: save the value before changing it)
            pipe.opt.sync_per_scale = False
            t = time.perf_counter()
            img, _ = pipe.generate(p["prompt"], seed=p["seed"], timers=False)
            pipe.opt.sync_per_scale = keep
            return img, {"total": time.perf_counter() - t}, {}
        mx.reset_peak_memory()
        with Sampler() as fs:
            img, T = pipe.generate(p["prompt"], seed=p["seed"])
        return img, {k: T[k] for k in STAGES} | {"scales": T["scales"]}, \
            {"mlx_peak_gb": mx.get_peak_memory() / 1e9, "footprint_gb": fs.peak / 1e9}

    return gen, {"load_s": pipe.load_time, "options": dict(opt.__dict__), "machine": machine(),
                 "mlx": mx.__version__}


# ----------------------------------------------------------------------------- upstream PyTorch (as bench/bench_torch.py)
def torch_runner(variant):
    parts = variant.split("_")  # torch_<device>_<fp16|none>[_half][_fastvar]
    device, autocast = parts[1], parts[2]
    half, fastvar = "half" in parts, "fastvar" in parts
    import torch
    from reference import upstream_shim
    dev = upstream_shim.install(device)
    torch.set_grad_enabled(False)
    from hart.utils import encode_prompts, llm_system_prompt
    from reference import mps_opts
    from reference.dump_reference import load_models
    Sampler, machine = mac_helpers()
    t0 = time.perf_counter()
    model, tok, text = load_models(dev)
    if half:
        model.half()
        text.half()
    mps_opts.install(model, fastvar=fastvar)
    sync = torch.mps.synchronize if dev.type == "mps" else (lambda: None)
    sync()
    load_s = time.perf_counter() - t0
    ac = (lambda: torch.autocast(dev.type, dtype=torch.float16)) if autocast == "fp16" else \
        (lambda: torch.autocast(dev.type, enabled=False))

    S = {"timed": True, "e12": 0.0, "diff": (0, 0), "dec": (0, 0)}
    quant, vae = model.vae_quant_proxy[0], model.vae_proxy[0]
    o_next, o_diff, o_dec = quant.get_next_autoregressive_input, model.diffloss.sample, vae.fhat_to_img

    def next_t(si, *a, **k):
        out = o_next(si, *a, **k)
        if S["timed"] and si == 12:
            sync()
            S["e12"] = time.perf_counter()
        return out

    def span(fn, key):
        def f(*a, **k):
            if not S["timed"]:
                return fn(*a, **k)
            sync()
            t = time.perf_counter()
            out = fn(*a, **k)
            sync()
            S[key] = (t, time.perf_counter())
            return out
        return f

    quant.get_next_autoregressive_input = next_t
    model.diffloss.sample = span(o_diff, "diff")
    vae.fhat_to_img = span(o_dec, "dec")

    def gen(p, timed=True):
        S["timed"] = timed
        torch.manual_seed(p["seed"])
        np.random.seed(p["seed"])
        if dev.type == "mps":
            torch.mps.reset_peak_memory_stats() if hasattr(torch.mps, "reset_peak_memory_stats") else None
        sync()
        with Sampler() as fs:
            ts = time.perf_counter()
            with torch.inference_mode(), ac():
                _, mask, pos, ctx = encode_prompts([p["prompt"]], text, tok, 300, llm_system_prompt, True)
                if timed:
                    sync()
                t1 = time.perf_counter()
                img = model.autoregressive_infer_cfg(B=1, label_B=ctx, cfg=4.5, g_seed=p["seed"], more_smooth=True,
                                                     context_position_ids=pos, context_mask=mask)
                sync()
            t2 = time.perf_counter()
        u8 = (img[0].permute(1, 2, 0).float().cpu().numpy() * 255).astype(np.uint8)
        if not timed:
            return u8, {"total": t2 - ts}, {}
        (d0, d1), (c0, c1) = S["diff"], S["dec"]
        T = {"text": t1 - ts, "ar_loop": S["e12"] - t1, "final_scale": d0 - S["e12"], "diffusion": d1 - d0,
             "decode": c1 - c0, "total": t2 - ts}
        mem = {"footprint_gb": fs.peak / 1e9}
        if dev.type == "mps":
            mem["mps_driver_gb"] = torch.mps.driver_allocated_memory() / 1e9
        return u8, T, mem

    return gen, {"load_s": load_s, "options": {"device": device, "autocast": autocast, "half_weights": half,
                                               "fastvar": fastvar, "cfg": 4.5, "more_smooth": True},
                 "machine": machine(), "torch": torch.__version__}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--ids", nargs="*", default=None, help="subset of prompt ids (default: all ten)")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    prompts = [p for p in PROMPTS if a.ids is None or p["id"] in a.ids]
    gen, info = (torch_runner if a.variant.startswith("torch_") else mlx_runner)(a.variant)
    out_dir = os.path.join(a.out, a.variant)
    os.makedirs(out_dir, exist_ok=True)
    write_json(os.path.join(a.out, "prompts.json"))
    for i in range(a.warmup):
        gen(prompts[i % len(prompts)])
    rows = []
    for p in prompts:
        reps = [gen(p) for _ in range(a.repeats)]
        u8_untimed, Tu, _ = gen(p, timed=False)
        first = reps[0][0]
        identical = all(np.array_equal(first, x) for x in [r[0] for r in reps[1:]] + [u8_untimed])
        buf = io.BytesIO()
        Image.fromarray(first).save(buf, format="PNG")
        png = buf.getvalue()
        with open(os.path.join(out_dir, f"{p['id']}.png"), "wb") as f:
            f.write(png)
        Ts = [r[1] for r in reps]
        row = {"id": p["id"], "seed": p["seed"], "prompt": p["prompt"], "file": f"{p['id']}.png",
               "png_sha256": hashlib.sha256(png).hexdigest(),
               "pixels_sha256": hashlib.sha256(first.tobytes()).hexdigest(),
               "bit_identical_across_runs": identical,
               "latency_s": {k: statistics.median(t[k] for t in Ts) for k in STAGES},
               "latency_s_runs": {k: [t[k] for t in Ts] for k in STAGES},
               "untimed_total_s": Tu["total"],
               "peak_gb": {k: max(r[2][k] for r in reps) for k in reps[0][2]}}
        if "scales" in Ts[0]:
            row["per_scale_s"] = [statistics.median(t["scales"][i] for t in Ts) for i in range(13)]
        rows.append(row)
        print(json.dumps({"id": p["id"], "total_s": round(row["latency_s"]["total"], 3), "identical": identical}),
              flush=True)
    summary = {k: statistics.median(r["latency_s"][k] for r in rows) for k in STAGES}
    summary["untimed_total"] = statistics.median(r["untimed_total_s"] for r in rows)
    run = {"variant": a.variant, "experiment": "HART paper Figures 11-12 prompts", "paper": PAPER, **info,
           "protocol": {"warmup": a.warmup, "repeats": a.repeats, "stage_sync": True, "untimed_run": True},
           "summary_median_over_prompts_s": summary,
           "all_bit_identical": all(r["bit_identical_across_runs"] for r in rows), "images": rows,
           "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(out_dir, "run.json"), "w", encoding="utf-8") as f:
        json.dump(run, f, indent=1, ensure_ascii=False, default=str)
    print(json.dumps({"variant": a.variant, **{k: round(v, 3) for k, v in summary.items()}}))


if __name__ == "__main__":
    main()
