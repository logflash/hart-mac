"""Component-level comparison: original HART CUDA operations vs the MPS port.

1) On an NVIDIA GPU, inside the ORIGINAL HART repo (CUDA kernels built, xformers installed):
     python compare_kernels_cuda_mps.py --mode reference --out hart_kernels_cuda.pt
2) Copy hart_kernels_cuda.pt to the Mac. Inside the PORTED repo:
     python compare_kernels_cuda_mps.py --mode compare --ref hart_kernels_cuda.pt

Components (each with fixed random inputs saved in the reference file):
  RMSNorm            LlamaRMSNormFused (CUDA rms_norm kernel)        fp32, fp16
  RoPE forward       FusedLlamaRotaryEmbedding1D / 1DWithPos / 2DWithPos (fused RoPE kernels)  fp32, fp16
  RoPE backward      FusedRoPEFunc backward (fused RoPE backward kernel)  fp32
  Cross-attention    MultiHeadCrossAttention (xformers)               fp32, fp16
  Area resize        F.interpolate(mode="area"), every HART size pair (port: mps_interpolate)
  Bicubic resize     F.interpolate(mode="bicubic"), every HART size pair (native on both)
  Diffusion schedule _extract_into_tensor for HART's 8-step cosine schedule (float64 on CUDA)

No HART source files are modified. Works with Python >= 3.8 and the original or ported code.
"""

import argparse
import os
import sys

sys.path.insert(0, os.getcwd())  # use the HART repo in the current folder

import numpy as np
import torch
import torch.nn.functional as F

import hart.modules.networks.basic_hart as bh
from hart.modules.diffusion import create_diffusion
from hart.modules.diffusion.gaussian_diffusion import _extract_into_tensor

PATCH_NUMS = (1, 2, 3, 4, 5, 7, 9, 12, 16, 21, 27, 36, 48, 64)
C, H, D = 1536, 24, 64


def make_inputs():
    g = torch.Generator().manual_seed(0)
    r = lambda *s: torch.randn(*s, generator=g)
    return {
        "rms_x": r(2, 300, C) * 3,
        "rms_w": torch.rand(C, generator=g) + 0.5,
        "rope_x": r(2, 300, H, D),
        "rope_x2": r(2, 729, H, D),             # scale 10 (27x27 tokens)
        "rope_g": r(2, 300, H, D),              # upstream gradient for backward
        "xattn_x": r(2, 10, C),
        "xattn_c": r(2, 7, C),
        "resize": {pn: r(1, 32, 64, 64) for pn in PATCH_NUMS[:-1]},
        "resize_up": {pn: r(1, 32, pn, pn) for pn in PATCH_NUMS[:-1]},
    }


def run_all(inp, device, xattn_state=None):
    out = {}
    cpu = lambda t: t.detach().to("cpu", torch.float32)
    state = {"xattn": xattn_state}

    def attempt(label, fn):
        try:
            fn()
        except Exception as e:  # keep going; report which component could not run
            print(f"  [skipped] {label}: {type(e).__name__}: {str(e)[:150]}")

    attempt("RMSNorm", lambda: _rmsnorm(inp, device, out, cpu))
    attempt("RoPE forward", lambda: _rope(inp, device, out, cpu))
    attempt("RoPE backward", lambda: _rope_bwd(inp, device, out, cpu))
    attempt("cross-attention", lambda: _xattn(inp, device, out, cpu, state))
    attempt("resizing", lambda: _resize(inp, device, out, cpu))
    attempt("diffusion schedule", lambda: _schedule(device, out, cpu))
    return out, state["xattn"]


def _rmsnorm(inp, device, out, cpu):

    # RMSNorm: fresh module per dtype (the original kernel path casts the weight in place)
    for dt in (torch.float32, torch.float16):
        n = bh.LlamaRMSNormFused(C, eps=1e-6).to(device)
        n.weight.data.copy_(inp["rms_w"].to(device))
        out[f"rmsnorm/{str(dt)[6:]}"] = cpu(n(inp["rms_x"].to(device, dt).contiguous()))


def _rope(inp, device, out, cpu):
    # RoPE forward, three fused classes, bshd layout
    B, S = 2, 300
    pos = torch.arange(S, device=device)[None].repeat(B, 1)
    p2 = bh.get_position_ids(B, PATCH_NUMS[1:], torch.device(device), si=9)
    for dt in (torch.float32, torch.float16):
        x = inp["rope_x"].to(device, dt)
        x2 = inp["rope_x2"].to(device, dt)
        e1 = bh.FusedLlamaRotaryEmbedding1D(D, 4096).to(device)
        e1p = bh.FusedLlamaRotaryEmbedding1DWithPos(D, 4096).to(device)
        e2p = bh.FusedLlamaRotaryEmbedding2DWithPos(D, 4096).to(device)
        out[f"rope_1d/{str(dt)[6:]}"] = cpu(e1(x, tensor_format="bshd"))
        out[f"rope_1d_pos/{str(dt)[6:]}"] = cpu(e1p(x, position_ids=pos, tensor_format="bshd"))
        out[f"rope_2d_pos/{str(dt)[6:]}"] = cpu(e2p(x2, position_ids=p2, tensor_format="bshd"))


def _rope_bwd(inp, device, out, cpu):
    # RoPE backward (FusedRoPEFunc.backward)
    x = inp["rope_x"].detach().clone().to(device).requires_grad_(True)
    y = bh.FusedLlamaRotaryEmbedding1D(D, 4096).to(device)(x, tensor_format="bshd")
    (y * inp["rope_g"].to(device)).sum().backward()
    out["rope_backward/float32"] = cpu(x.grad)


def _xattn(inp, device, out, cpu, state):
    # Cross-attention (xformers on CUDA, SDPA in the port), shared weights
    xa = bh.MultiHeadCrossAttention(C, H)
    xattn_state = state["xattn"]
    if xattn_state is None:
        gen = torch.Generator().manual_seed(1)
        for p_ in xa.parameters():
            p_.data = torch.randn(p_.shape, generator=gen) * 0.02
        xattn_state = {k: v.clone() for k, v in xa.state_dict().items()}
        state["xattn"] = xattn_state
    xa.load_state_dict(xattn_state)
    xa = xa.to(device).eval()
    for dt in (torch.float32, torch.float16):
        m = xa.to(dt)
        with torch.no_grad():
            out[f"cross_attn/{str(dt)[6:]}"] = cpu(
                m(inp["xattn_x"].to(device, dt), inp["xattn_c"].to(device, dt))
            )


def _resize(inp, device, out, cpu):
    # Resizing: area (port uses mps_interpolate on MPS) and bicubic (native)
    try:
        from hart.modules.networks.utils import mps_interpolate as area_fn
    except ImportError:  # original repo
        area_fn = lambda x, size, mode: F.interpolate(x, size=size, mode=mode)
    for pn in PATCH_NUMS[:-1]:
        out[f"area_64to{pn}"] = cpu(area_fn(inp["resize"][pn].to(device), size=(pn, pn), mode="area"))
        out[f"bicubic_64to{pn}"] = cpu(F.interpolate(inp["resize"][pn].to(device), size=(pn, pn), mode="bicubic"))
        out[f"bicubic_{pn}to64"] = cpu(F.interpolate(inp["resize_up"][pn].to(device), size=(64, 64), mode="bicubic"))


def _schedule(device, out, cpu):
    # Diffusion schedule lookups (float64 arrays), HART's generation schedule
    diff = create_diffusion(timestep_respacing="8", noise_schedule="cosine")
    t = torch.arange(diff.num_timesteps, device=device)
    for name in ["sqrt_recip_alphas_cumprod", "sqrt_recipm1_alphas_cumprod",
                 "posterior_mean_coef1", "posterior_mean_coef2", "posterior_log_variance_clipped"]:
        out[f"schedule/{name}"] = cpu(_extract_into_tensor(getattr(diff, name), t, (len(t), 4)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["reference", "compare"], required=True)
    p.add_argument("--out", default="hart_kernels_cuda.pt")
    p.add_argument("--ref", default="hart_kernels_cuda.pt")
    p.add_argument("--device", default=None, help="override (default: cuda for reference, mps for compare)")
    args = p.parse_args()

    if args.mode == "reference":
        device = args.device or "cuda"
        inp = make_inputs()
        out, xstate = run_all(inp, device)
        torch.save({"inputs": inp, "outputs": out, "xattn_state": xstate,
                    "env": {"device": device, "torch": str(torch.__version__)}}, args.out)
        print(f"saved {args.out} ({len(out)} outputs, device={device}, torch {torch.__version__})")
        return

    device = args.device or "mps"
    ref = torch.load(args.ref, map_location="cpu")
    out, _ = run_all(ref["inputs"], device, ref["xattn_state"])
    print(f"reference: {ref['env']['device']}, torch {ref['env']['torch']}   |   this run: {device}, torch {torch.__version__}\n")
    print(f"{'component':<44}{'max abs diff':>14}{'rel. error':>14}")
    groups = {}
    for k, r in ref["outputs"].items():
        if k not in out:
            print(f"{k:<44}{'(not run here)':>28}")
            continue
        o = out[k]
        mad = (o - r).abs().max().item()
        rel = ((o - r).norm() / r.norm().clamp_min(1e-12)).item()
        g = k.split("_64to")[0].split("_")[0] if k.startswith(("area", "bicubic")) else None
        if g:  # summarise resize pairs per mode
            gm = groups.setdefault(k.split("_")[0] + (" down" if "_64to" in k else " up"), [0.0, 0.0])
            gm[0], gm[1] = max(gm[0], mad), max(gm[1], rel)
        else:
            print(f"{k:<44}{mad:>14.2e}{rel:>14.2e}")
    for g, (mad, rel) in groups.items():
        print(f"{(g + ' (worst of all HART sizes)'):<44}{mad:>14.2e}{rel:>14.2e}")


if __name__ == "__main__":
    main()
