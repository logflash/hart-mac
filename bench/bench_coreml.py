"""Diffusion baseline: Core ML Stable Diffusion XL (Apple's precompiled apple/coreml-stable-diffusion-xl-base@2027f2c8,
run with Apple's Swift CLI from apple/ml-stable-diffusion, built in release mode).

  .venv/bin/python -m bench.bench_coreml --compute-units cpuAndGPU --runs 3

Latency = time from the CLI's "Sampling ..." line (models loaded; text encoding starts) to its "Saved ..." line
(20 denoising steps + VAE decode + PNG write), measured under a pseudo-terminal so output is not buffered.
Model loading is excluded and reported separately. Peak physical footprint of the CLI process is sampled every
50 ms. SDXL base at its native 1024x1024, 20 steps (the HART paper's SDXL setting), default scheduler/guidance.
"""
import argparse
import ctypes
import json
import os
import pty
import re
import select
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bench.common import _RUsage, _libproc, machine, summarize  # noqa: E402
from eval.prompts import validation_set  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
CLI = os.path.join(ROOT, "baselines/ml-stable-diffusion/.build/release/StableDiffusionSample")
RES = os.path.join(ROOT, "baselines/coreml/sdxl-base/compiled")


def footprint(pid):
    ru = _RUsage()
    if _libproc.proc_pid_rusage(pid, 2, ctypes.byref(ru)) != 0:
        return 0
    return ru.f7


def run(prompt, seed, cu, steps, out_dir):
    master, slave = pty.openpty()
    t_start = time.perf_counter()
    p = subprocess.Popen([CLI, prompt, "--resource-path", RES, "--xl", "--compute-units", cu, "--step-count",
                          str(steps), "--seed", str(seed), "--output-path", out_dir, "--disable-safety"],
                         stdout=slave, stderr=slave, close_fds=True)
    os.close(slave)
    buf, t_sample, t_saved, peak = b"", None, None, 0
    while True:
        r, _, _ = select.select([master], [], [], 0.05)
        peak = max(peak, footprint(p.pid))
        if r:
            try:
                chunk = os.read(master, 4096)
            except OSError:
                chunk = b""
            if not chunk:
                break
            buf += chunk
            now = time.perf_counter()
            if t_sample is None and b"Sampling" in buf:
                t_sample = now
            if t_saved is None and b"Saved" in buf:
                t_saved = now
        elif p.poll() is not None:
            break
    p.wait()
    os.close(master)
    text = buf.decode(errors="replace")
    if t_sample is None or t_saved is None:
        raise RuntimeError(text[-2000:])
    return {"load_s": t_sample - t_start, "gen_s": t_saved - t_sample, "peak_gb": peak / 1e9,
            "steps_per_s": re.findall(r"median: ([0-9.]+)", text)[-1:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compute-units", default="cpuAndGPU")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--out", default="results/v2/bench_baselines.jsonl")
    a = ap.parse_args()
    out_dir = os.path.join(ROOT, "results/v2/baseline_samples/coreml_sdxl_" + a.compute_units)
    os.makedirs(out_dir, exist_ok=True)
    prompts = validation_set()
    first = run(prompts[0]["prompt"], 0, a.compute_units, a.steps, out_dir)  # includes first-load compilation
    runs = [run(prompts[i % len(prompts)]["prompt"], prompts[i % len(prompts)]["seed"], a.compute_units, a.steps,
                out_dir) for i in range(1, a.runs + 1)]
    rec = {"variant": f"coreml_sdxl_base_1024_{a.steps}step_{a.compute_units}", "machine": machine(),
           "first_run": first, "stages": {"total": summarize([r["gen_s"] for r in runs])},
           "load_s": summarize([r["load_s"] for r in runs]), "footprint_peak_gb": max(r["peak_gb"] for r in runs),
           "runs": runs, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps({"variant": rec["variant"], "gen_s": round(rec["stages"]["total"]["median"], 2),
                      "load_s": round(rec["load_s"]["median"], 1), "first_load_s": round(first["load_s"], 1),
                      "footprint_gb": round(rec["footprint_peak_gb"], 1)}), flush=True)


if __name__ == "__main__":
    main()
