"""Run the *unmodified* MLX-port validation (mlx_hart/validate.py) on Linux, MLX CPU backend, against the CUDA
reference dumps -- an end-to-end check that the existing validation pipeline consumes the CUDA dumps, and of the
port's logic against the official implementation. (Apple-GPU numerics still need the same command on a Mac.)

  .venv-mlx-cpu/bin/python -m cuda.mlx_validate_linux --ref results/dumps/cuda_fp32 --dtype float32 --strict
  .venv-mlx-cpu/bin/python -m cuda.mlx_validate_linux --ref results/dumps/cuda_fp32_fastvar --dtype float32 --fastvar --strict

Only two things differ from running `python -m mlx_hart.validate ...` on the Mac:
  * mlx_hart.pipeline.UPSTREAM (hard-coded to ../hart, the Mac layout; used to read the LLM system prompt) is
    pointed at this machine's upstream checkout;
  * --ref is replaced by a directory of symlinks to the dump's .npz files under results/cuda/mlx_cpu/, and --out
    defaults to results/cuda/mlx_cpu/, so validate.py's PNGs / JSON never collide with the Mac's own results.
"""
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main():
    args = sys.argv[1:]
    i = args.index("--ref")
    ref = Path(args[i + 1])
    view = ROOT / "results" / "cuda" / "mlx_cpu" / ref.name
    view.mkdir(parents=True, exist_ok=True)
    for f in sorted(ref.glob("*.npz")):
        link = view / f.name
        if not link.exists():
            link.symlink_to(f.resolve())
    args[i + 1] = str(view)
    if "--out" not in args:
        dtype = args[args.index("--dtype") + 1] if "--dtype" in args else "float32"
        name = (f"parity_{ref.name}_mlx_{dtype}{'_fastvar' if '--fastvar' in args else ''}"
                f"{'_strict' if '--strict' in args else ''}.json")
        args += ["--out", str(view.parent / name)]

    import mlx.core as mx
    import mlx_hart.pipeline as P
    from cuda.common import upstream_dir
    P.UPSTREAM = upstream_dir()
    # MLX keeps freed buffers in a cache by default; in fp32 that pushes the CPU process to ~24 GB RSS (OOM-killed on
    # a 31 GB machine). Cache limit 0 only changes allocation reuse, not results (as Options.cache_limit_gb on the Mac).
    mx.set_cache_limit(0)
    sys.argv = ["mlx_hart.validate"] + args
    runpy.run_module("mlx_hart.validate", run_name="__main__")


if __name__ == "__main__":
    main()
