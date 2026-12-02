"""Warm latency and peak memory of the MLX pipeline on 16 fixed prompts, for fp16, FastVAR and W8.

Run from the repository root:

    python -m eval.latency_memory

Each variant runs in its own process: load the pipeline, generate two warm-up images, then time every prompt
`--repeats` times. Latency covers text encoding, sampling, diffusion and decoding, up to finished pixels. Memory is
reported in GB (1e9 bytes) two ways:

* `mlx_peak_gb`: MLX's peak of live buffers during one generation. It does not depend on the machine's RAM.
* `footprint_peak_gb`: the process's physical footprint (Activity Monitor's "Memory"), sampled every 50 ms. It also
  counts MLX's buffer cache, which grows with the available RAM unless `--cache_limit_gb` caps it.

Writes `results/latency_memory/<chip>_<ram>.json` and, unless `--no_images`, the first image of every prompt to
`samples/latency_memory/<chip>_<ram>/<variant>/`.
"""

import argparse
import ctypes
import hashlib
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

VARIANTS = {
    "fp16": {},
    "fastvar": {"fastvar": True},
    "w8": {"quant_bits": 8},
    "fastvar_w8": {"fastvar": True, "quant_bits": 8},
    "w4": {"quant_bits": 4},
}
ROOT = Path(__file__).resolve().parent.parent


class _RUsage(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(f"f{i}", ctypes.c_uint64) for i in range(40)]


def phys_footprint():
    """Physical footprint of this process in bytes (proc_pid_rusage, RUSAGE_INFO_V2, field phys_footprint)."""
    usage = _RUsage()
    ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(os.getpid(), 2, ctypes.byref(usage))
    return usage.f7


class FootprintSampler:
    def __init__(self, period=0.05):
        self.period, self.peak, self._stop = period, 0, threading.Event()

    def __enter__(self):
        self.peak = phys_footprint()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, phys_footprint())
            time.sleep(self.period)

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, phys_footprint())


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as error:  # noqa: BLE001
        return f"error: {error}"


def machine():
    import mlx.core as mx

    ram = int(sh("sysctl -n hw.memsize") or 0)
    gpu = re.search(r"Total Number of Cores:\s*(\d+)", sh("system_profiler SPDisplaysDataType"))
    info = {
        "chip": sh("sysctl -n machdep.cpu.brand_string"),
        "model": sh("sysctl -n hw.model"),
        "ram_gb": round(ram / 2**30),
        "cpu_cores": {"performance": sh("sysctl -n hw.perflevel0.physicalcpu"),
                      "efficiency": sh("sysctl -n hw.perflevel1.physicalcpu")},
        "gpu_cores": int(gpu.group(1)) if gpu else None,
        "macos": platform.mac_ver()[0],
        "power": sh("pmset -g batt | head -1"),
        "low_power_mode": sh("pmset -g | grep -i lowpowermode"),
        "python": platform.python_version(),
        "mlx": mx.__version__,
        "git": sh(f"git -C '{ROOT}' rev-parse --short HEAD")
        + (" (modified)" if sh(f"git -C '{ROOT}' status --porcelain --untracked-files=no") else ""),
    }
    try:
        device = mx.device_info()
        info["mlx_device"] = {k: device[k] for k in ("architecture", "max_recommended_working_set_size", "memory_size")
                              if k in device}
    except Exception:  # noqa: BLE001
        pass
    return info


def slug(info):
    chip = info["chip"].removeprefix("Apple ").lower().replace(" ", "-")
    return f"{chip}_{info['ram_gb']}gb"


def run_variant(args):
    """Child process: one variant, all prompts."""
    import mlx.core as mx
    import numpy as np
    from PIL import Image

    from hart.mlx_inference import Pipeline

    if args.cache_limit_gb is not None:
        mx.set_cache_limit(int(args.cache_limit_gb * 1e9))
    prompts = json.loads(Path(args.prompts).read_text())["prompts"]
    options = SimpleNamespace(
        model_path=args.model_path, text_model_path=args.text_model_path, max_token_length=300, use_ema=True,
        use_llm_system_prompt=True, cfg=4.5, more_smooth=True, seed=0, **VARIANTS[args.child],
    )
    start = time.perf_counter()
    pipe = Pipeline(options)
    load_s = time.perf_counter() - start

    def generate(prompt, seed):
        options.seed = seed
        start = time.perf_counter()
        pixels = pipe.generate([prompt], options)  # evaluates the pixels before returning
        seconds = time.perf_counter() - start
        return (np.array(pixels[0].astype(mx.float32)) * 255).astype(np.uint8), seconds

    for prompt in prompts[: args.warmup]:
        generate(prompt["prompt"], prompt["seed"])
    image_dir = None if args.no_images else Path(args.image_dir) / args.child
    if image_dir:
        image_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for n, prompt in enumerate(prompts):
        runs = []
        for _ in range(args.repeats):
            mx.reset_peak_memory()
            with FootprintSampler() as sampler:
                image, seconds = generate(prompt["prompt"], prompt["seed"])
            runs.append((image, seconds, mx.get_peak_memory() / 1e9, sampler.peak / 1e9))
        image = runs[0][0]
        if image_dir:
            Image.fromarray(image).save(image_dir / f"{prompt['id']}.png")
        rows.append({
            "id": prompt["id"], "seed": prompt["seed"],
            "latency_s": statistics.median(r[1] for r in runs), "latency_runs_s": [r[1] for r in runs],
            "mlx_peak_gb": max(r[2] for r in runs), "footprint_peak_gb": max(r[3] for r in runs),
            "bit_identical": all(np.array_equal(image, r[0]) for r in runs[1:]),
            "blank_or_nan": bool(image.max() == image.min()),
            "pixels_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
        })
        print(f"  {args.child:10s} {n + 1:2d}/{len(prompts)} {prompt['id']:15s} {rows[-1]['latency_s']:6.2f} s "
              f"mlx {rows[-1]['mlx_peak_gb']:5.2f} GB  footprint {rows[-1]['footprint_peak_gb']:5.2f} GB", flush=True)
    latencies = [r["latency_s"] for r in rows]
    result = {
        "variant": args.child, "options": VARIANTS[args.child], "load_s": load_s,
        "summary": {
            "latency_median_s": statistics.median(latencies), "latency_mean_s": statistics.mean(latencies),
            "latency_min_s": min(latencies), "latency_max_s": max(latencies),
            "mlx_peak_gb": max(r["mlx_peak_gb"] for r in rows),
            "footprint_peak_gb": max(r["footprint_peak_gb"] for r in rows),
            "all_bit_identical": all(r["bit_identical"] for r in rows),
            "blank_images": sum(r["blank_or_nan"] for r in rows),
        },
        "prompts": rows,
    }
    Path(args.child_out).write_text(json.dumps(result, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=["fp16", "fastvar", "w8"])
    parser.add_argument("--prompts", default=str(ROOT / "eval/latency_prompts.json"))
    parser.add_argument("--model_path", default=str(ROOT / "models/hart-0.7b-1024px/llm"))
    parser.add_argument("--text_model_path", default=str(ROOT / "models/Qwen2-VL-1.5B-Instruct"))
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cache_limit_gb", type=float, default=None,
                        help="Cap MLX's buffer cache (default: MLX's own limit).")
    parser.add_argument("--no_images", action="store_true")
    parser.add_argument("--out_dir", default=str(ROOT / "results/latency_memory"))
    parser.add_argument("--child", choices=VARIANTS, help=argparse.SUPPRESS)
    parser.add_argument("--child_out", help=argparse.SUPPRESS)
    parser.add_argument("--image_dir", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        return run_variant(args)

    for path in (args.model_path, args.text_model_path, args.prompts):
        if not Path(path).exists():
            parser.error(f"{path} not found (download the checkpoints into models/, see README)")
    info = machine()
    name = slug(info)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    image_dir = ROOT / "samples/latency_memory" / name
    n_prompts = len(json.loads(Path(args.prompts).read_text())["prompts"])
    print(f"{info['chip']}, {info['ram_gb']} GB, {info['gpu_cores']} GPU cores, macOS {info['macos']}, "
          f"MLX {info['mlx']}, {info['power']}", flush=True)
    print(f"{len(args.variants)} variants x ({args.warmup} warm-up + {n_prompts} prompts x {args.repeats} runs)", flush=True)
    if "AC Power" not in info["power"]:
        print("warning: not on AC power; latency on battery is not comparable", flush=True)
    results = {}
    for variant in args.variants:
        child_out = out_dir / f".{name}_{variant}.tmp.json"
        cmd = [sys.executable, "-m", "eval.latency_memory", "--child", variant, "--child_out", str(child_out),
               "--image_dir", str(image_dir), "--prompts", args.prompts, "--model_path", args.model_path,
               "--text_model_path", args.text_model_path, "--warmup", str(args.warmup),
               "--repeats", str(args.repeats)]
        if args.cache_limit_gb is not None:
            cmd += ["--cache_limit_gb", str(args.cache_limit_gb)]
        if args.no_images:
            cmd.append("--no_images")
        subprocess.run(cmd, cwd=ROOT, check=True)
        results[variant] = json.loads(child_out.read_text())
        child_out.unlink()
    report = {
        "machine": info,
        "protocol": {"prompts": os.path.relpath(args.prompts, ROOT), "warmup": args.warmup, "repeats": args.repeats,
                     "latency": "median over runs per prompt; summary over prompts",
                     "cache_limit_gb": args.cache_limit_gb, "settings": "cfg 4.5, more_smooth, system prompt, 300 tokens, EMA"},
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "variants": results,
    }
    path = out_dir / f"{name}.json"
    path.write_text(json.dumps(report, indent=1))
    base = results.get("fp16", {}).get("summary", {}).get("latency_median_s")
    print(f"\n{info['chip']} {info['ram_gb']} GB ({info['gpu_cores']} GPU cores)")
    print("| variant | median latency | speed-up | MLX peak | footprint peak | bit-identical | blank |")
    print("|---|---|---|---|---|---|---|")
    for variant, result in results.items():
        s = result["summary"]
        speedup = f"{base / s['latency_median_s']:.2f}x" if base else "-"
        print(f"| {variant} | {s['latency_median_s']:.2f} s | {speedup} | {s['mlx_peak_gb']:.1f} GB | "
              f"{s['footprint_peak_gb']:.1f} GB | {s['all_bit_identical']} | {s['blank_images']} |")
    print(f"\nwrote {os.path.relpath(path, ROOT)}")


if __name__ == "__main__":
    main()
