"""Generate images with the MLX HART port.

  .venv/bin/python -m mlx_hart.cli "a lighthouse in a giant wave, origami style" -o out.png
  .venv/bin/python -m mlx_hart.cli "prompt" --preset fast_lowmem     # FastVAR + W4 text, 5.5 s, 9.3 GB (16 GB Macs)

Presets (M4 Pro, 1024^2, median latency / peak process footprint; see README and report):
  default_lowmem   fp16, low-memory  [CLI default]        8.9 s  10.4 GB  bit-identical images to default
  default          fp16, no memory limits                 8.7 s  38.5 GB  (MLX keeps freed buffers)
  exact            fp32                                  11.4 s  38.6 GB  matches upstream fp32 to rounding
  lowmem           fp16 + W4 text encoder, low-memory     8.9 s   8.4 GB
  fast             FastVAR                                5.2 s  38.6 GB  visible artifacts in smooth regions
  fast_lowmem_fp16text  FastVAR, low-memory               5.4 s  11.5 GB  bit-identical images to fast
  fast_lowmem      FastVAR + W4 text, low-memory          5.5 s   9.3 GB  no KID/CLIP change detected (N=500)
  smallest         FastVAR + W4 text + W4 transformer     5.5 s   8.3 GB  -0.4 CLIP (N=500)
"""
import argparse
import time

from PIL import Image

from .pipeline import Options, Pipeline

PRESETS = {
    "default": dict(dtype="float16", text_dtype="float16", vae_dtype="float16"),
    "exact": dict(dtype="float32", text_dtype="float32", vae_dtype="float32"),
    "fast": dict(dtype="float16", text_dtype="float16", vae_dtype="float16", fastvar=True),
    "lowmem": dict(dtype="float16", text_dtype="float16", vae_dtype="float16", kv="prealloc",
                   cache_limit_gb=0, free_kv_early=True, text_quant_bits=4),
    "fast_lowmem": dict(dtype="float16", text_dtype="float16", vae_dtype="float16", kv="prealloc",
                        cache_limit_gb=0, free_kv_early=True, text_quant_bits=4, fastvar=True),
    # = bench VARIANTS mlx_fp16_lowmem / mlx_fast_lowmem / mlx_best (validated configurations of the report)
    "default_lowmem": dict(dtype="float16", text_dtype="float16", vae_dtype="float16", kv="prealloc",
                           cache_limit_gb=0, free_kv_early=True),
    "fast_lowmem_fp16text": dict(dtype="float16", text_dtype="float16", vae_dtype="float16", kv="prealloc",
                                 cache_limit_gb=0, free_kv_early=True, fastvar=True),
    "smallest": dict(dtype="float16", text_dtype="float16", vae_dtype="float16", fastvar=True, kv="prealloc",
                     cache_limit_gb=0, free_kv_early=True, quant_bits=4, quant_jit_rows=512, text_quant_bits=4),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompt", nargs="+")
    ap.add_argument("-o", "--out", default="hart.png", help="output file (index appended for several prompts)")
    ap.add_argument("--preset", default="default_lowmem", choices=PRESETS,
                    help="default: default_lowmem (fp16, bit-identical to the unrestricted 'default', 10.4 vs 38.5 GB)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cfg", type=float, default=4.5)
    ap.add_argument("--device", default="gpu", choices=("gpu", "cpu"),
                    help="gpu (Metal, default) or cpu; on cpu prefer --preset exact (fp16 matmuls are slow on CPU)")
    a = ap.parse_args()
    pipe = Pipeline(Options(cfg=a.cfg, device=a.device, **PRESETS[a.preset]))
    print(f"loaded in {pipe.load_time:.1f}s")
    for i, prompt in enumerate(a.prompt):
        t = time.perf_counter()
        img, T = pipe.generate(prompt, seed=a.seed + i)
        out = a.out if len(a.prompt) == 1 else a.out.replace(".png", f"_{i}.png")
        Image.fromarray(img).save(out)
        print(f"{out}: {time.perf_counter() - t:.2f}s  ({', '.join(f'{k} {v:.2f}' for k, v in T.items() if isinstance(v, float))})")


if __name__ == "__main__":
    main()
