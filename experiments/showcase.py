"""Same-prompt, same-seed images across models for the report's comparison figure.

Validation prompts 0-3 (seeds 0-3). HART fp16 and HART best (MLX) at 1024^2, SDXL-Turbo (MLX, 512^2, 1 step) here;
Core ML SDXL (1024^2, 20 steps) and FLUX.1-schnell (1024^2, 4 steps) images come from their benchmark runs
(bench_coreml / bench_flux use the same prompts and seeds), FLUX prompt 3 via --flux.

  .venv/bin/python -m experiments.showcase
  .venv-flux/bin/python -m experiments.showcase --flux
"""
import argparse
import glob
import os
import shutil
import sys

from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eval.prompts import validation_set  # noqa: E402

OUT = "results/v2/showcase"
N = 4


def hart_and_sdxl():
    from bench.bench import VARIANTS
    from mlx_hart.pipeline import Options, Pipeline
    prompts = validation_set()[:N]
    for name, v in [("hart_fp16", "mlx_fp16"), ("hart_best", "mlx_best")]:
        o = Options(**VARIANTS[v])
        o.cache_limit_gb = 2 if o.cache_limit_gb < 0 else o.cache_limit_gb
        pipe = Pipeline(o)
        os.makedirs(f"{OUT}/{name}", exist_ok=True)
        for p in prompts:
            img, _ = pipe.generate(p["prompt"], seed=p["seed"], timers=False)
            Image.fromarray(img).save(f"{OUT}/{name}/{p['seed']:03d}.png")
        pipe = None
    sys.path.insert(0, "baselines/mlx-examples/stable_diffusion")
    from stable_diffusion import StableDiffusionXL
    from bench.bench_sdxl import run
    sd = StableDiffusionXL("stabilityai/sdxl-turbo", float16=True)
    os.makedirs(f"{OUT}/sdxl_turbo", exist_ok=True)
    for p in prompts:
        img, _ = run(sd, p["prompt"], 1, 512, p["seed"])
        Image.fromarray(img).save(f"{OUT}/sdxl_turbo/{p['seed']:03d}.png")
    os.makedirs(f"{OUT}/coreml_sdxl", exist_ok=True)
    for f in glob.glob("results/v2/baseline_samples/coreml_sdxl_cpuAndGPU/*.final.png"):
        seed = int(f.rsplit(".", 3)[-3])
        shutil.copy(f, f"{OUT}/coreml_sdxl/{seed:03d}.png")
    os.makedirs(f"{OUT}/flux", exist_ok=True)
    for f in glob.glob("results/v2/baseline_samples/flux_1024_*.png"):
        shutil.copy(f, f"{OUT}/flux/{f[-7:]}")


def flux_missing():
    from diffusionkit.mlx import FluxPipeline
    from bench.bench_flux import run
    pipe = FluxPipeline(model_version="argmaxinc/mlx-FLUX.1-schnell", low_memory_mode=False, w16=True, a16=True)
    os.makedirs(f"{OUT}/flux", exist_ok=True)
    for p in validation_set()[:N]:
        f = f"{OUT}/flux/{p['seed']:03d}.png"
        if not os.path.exists(f) and not os.path.exists(f"results/v2/baseline_samples/flux_1024_{p['seed']:03d}.png"):
            img, _ = run(pipe, p["prompt"], 1024, p["seed"])
            Image.fromarray(img.squeeze()).save(f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--flux", action="store_true")
    a = ap.parse_args()
    flux_missing() if a.flux else hart_and_sdxl()
