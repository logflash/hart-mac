"""Exactness checks of the MLX port's precomputed tables against upstream code.
Run in the reference env:  .venv-ref/bin/python -m pytest -q tests/  (or python tests/test_schedule_and_interp.py)"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "..", "hart"))


def _ours():
    # import the schedule builder without importing mlx (pipeline imports mlx at module level)
    import ast
    src = open(os.path.join(ROOT, "mlx_hart", "pipeline.py")).read()
    fn = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "diffusion_schedule"][0]
    ns = {"np": np, "math": __import__("math")}
    exec(compile(ast.Module([fn], []), "pipeline.py", "exec"), ns)
    return ns["diffusion_schedule"]()


def test_diffusion_schedule_matches_upstream():
    from hart.modules.diffusion import create_diffusion
    up = create_diffusion(timestep_respacing="8", noise_schedule="cosine")
    ours = _ours()
    assert list(ours["tmap"]) == list(up.timestep_map)
    pairs = {"sqrt_recip_ac": up.sqrt_recip_alphas_cumprod, "sqrt_recipm1_ac": up.sqrt_recipm1_alphas_cumprod,
             "log_var_min": up.posterior_log_variance_clipped, "log_var_max": np.log(up.betas),
             "coef1": up.posterior_mean_coef1, "coef2": up.posterior_mean_coef2}
    for k, ref in pairs.items():
        err = np.abs(ours[k].astype(np.float64) - ref).max() / np.abs(ref).max()
        assert err < 1e-6, (k, err)
    print("schedule OK; timestep map", list(up.timestep_map))


def test_interp_matrices_match_torch():
    from safetensors.numpy import load_file
    M = load_file(os.path.join(ROOT, "checkpoints", "mlx", "interp.safetensors"))
    pn = (1, 2, 3, 4, 5, 7, 9, 12, 16, 21, 27, 36, 48, 64)
    g = torch.Generator().manual_seed(1)
    for p in pn[:-1]:
        x = torch.randn(2, 32, p, p, generator=g)
        U = torch.from_numpy(M[f"up_{p}"])
        assert (U @ x @ U.T - F.interpolate(x, size=(64, 64), mode="bicubic")).abs().max() < 1e-5
    for p in pn[1:]:
        x = torch.randn(2, 32, 64, 64, generator=g)
        D = torch.from_numpy(M[f"down_{p}"])
        assert (D @ x @ D.T - F.interpolate(x, size=(p, p), mode="area")).abs().max() < 1e-5
    print("interpolation OK")


if __name__ == "__main__":
    test_diffusion_schedule_matches_upstream()
    test_interp_matrices_match_torch()
