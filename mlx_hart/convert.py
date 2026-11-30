"""Convert pinned HART PyTorch checkpoints to MLX safetensors.

Outputs (checkpoints/mlx/):
  hart.safetensors     transformer + residual-diffusion MLP (EMA weights), fp32
  vae.safetensors      VAE decoder, post_quant_conv, codebook, the 4 shared Phi convs, fp32
  interp.safetensors   exact PyTorch interpolation operators as matrices:
                         up_{pn}   (64, pn)  bicubic, align_corners=False  (pn -> 64)
                         down_{pn} (pn, 64)  area (= adaptive avg pool)    (64 -> pn)
  manifest.json        SHA-256 of every output + source revision

Dropped: `attn_bias_for_masking` (380 MB training-only mask stored in the EMA checkpoint),
`lvl_1L`, `zero_k_bias` (all zeros), the VAE encoder / quant_conv / discriminator.
Conv weights are transposed OIHW -> OHWI (MLX convs are NHWC).
"""
import hashlib
import json
import os

import mlx.core as mx
import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.join(os.path.dirname(__file__), "..", "checkpoints")
OUT = os.path.join(ROOT, "mlx")
PATCH_NUMS = (1, 2, 3, 4, 5, 7, 9, 12, 16, 21, 27, 36, 48, 64)

HART_RENAMES = [
    ("head_nm.ada_lin.1.", "head_nm.ada_lin."),
    ("lvl_embed.mlp.0.", "lvl_embed.l0."),
    ("lvl_embed.mlp.2.", "lvl_embed.l2."),
    ("diffloss.net.", "diff."),
    ("time_embed.mlp.0.", "time_embed.l0."),
    ("time_embed.mlp.2.", "time_embed.l2."),
    (".mlp.0.", ".fc1."),
    (".mlp.2.", ".fc2."),
    ("adaLN_modulation.1.", "ada."),
]


def _rename(k, table):
    for a, b in table:
        k = k.replace(a, b)
    return k


def convert_hart():
    sd = torch.load(os.path.join(ROOT, "hart-0.7b-1024px", "llm", "ema_model.bin"),
                    map_location="cpu", weights_only=True)
    out = {}
    for k, v in sd.items():
        if k in ("attn_bias_for_masking", "lvl_1L") or k.endswith("zero_k_bias"):
            continue
        out[_rename(k, HART_RENAMES)] = mx.array(v.float().numpy())
    return out


def convert_vae():
    sd = torch.load(os.path.join(ROOT, "hart-0.7b-1024px", "tokenizer", "pytorch_model.bin"),
                    map_location="cpu", weights_only=True)
    out = {}
    for k, v in sd.items():
        if not k.startswith("vae."):
            continue
        k = k[4:]
        if k.startswith(("encoder.", "quant_conv.")) or "ema_vocab_hit" in k:
            continue
        k = k.replace("quantize.quant_resi.qresi_ls.", "phi.").replace("quantize.embedding.", "embedding.")
        a = v.float().numpy()
        if a.ndim == 4:  # OIHW -> OHWI
            a = a.transpose(0, 2, 3, 1)
        out[k] = mx.array(np.ascontiguousarray(a))
    return out


def _matrix_1d(n_in, n_out, mode):
    """Exact 1-D operator of F.interpolate along H (W is a size-1 identity axis)."""
    eye = torch.eye(n_in, dtype=torch.float64).reshape(n_in, 1, n_in, 1)
    if mode == "bicubic":
        y = F.interpolate(eye, size=(n_out, 1), mode="bicubic", align_corners=False)
    else:
        y = F.interpolate(eye, size=(n_out, 1), mode="area")
    return y.reshape(n_in, n_out).T.contiguous()  # (n_out, n_in)


def build_interp():
    out = {}
    for pn in PATCH_NUMS[:-1]:
        out[f"up_{pn}"] = _matrix_1d(pn, 64, "bicubic")
    for pn in PATCH_NUMS[1:]:
        out[f"down_{pn}"] = _matrix_1d(64, pn, "area")
    # verify separability against the real 2-D operators
    g = torch.Generator().manual_seed(0)
    for pn in PATCH_NUMS[:-1]:
        x = torch.randn(1, 32, pn, pn, generator=g, dtype=torch.float64)
        ref = F.interpolate(x, size=(64, 64), mode="bicubic")
        U = out[f"up_{pn}"]
        err = (U @ x @ U.T - ref).abs().max().item()
        assert err < 1e-10, (pn, err)
    for pn in PATCH_NUMS[1:]:
        x = torch.randn(1, 32, 64, 64, generator=g, dtype=torch.float64)
        ref = F.interpolate(x, size=(pn, pn), mode="area")
        D = out[f"down_{pn}"]
        err = (D @ x @ D.T - ref).abs().max().item()
        assert err < 1e-10, (pn, err)
    return {k: mx.array(v.float().numpy()) for k, v in out.items()}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    os.makedirs(OUT, exist_ok=True)
    files = {"hart.safetensors": convert_hart(), "vae.safetensors": convert_vae(),
             "interp.safetensors": build_interp()}
    manifest = {"source": {"hart": "mit-han-lab/hart-0.7b-1024px@b1521ff1449d6817c685b08614c554e7a5b5b8eb"},
                "files": {}}
    for name, w in files.items():
        p = os.path.join(OUT, name)
        mx.save_safetensors(p, w)
        n = sum(v.size for v in w.values())
        manifest["files"][name] = {"sha256": sha256(p), "tensors": len(w), "elements": int(n),
                                   "bytes": os.path.getsize(p)}
        print(name, len(w), "tensors", f"{n / 1e6:.1f}M elements", f"{os.path.getsize(p) / 1e9:.2f} GB")
    with open(os.path.join(OUT, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)


if __name__ == "__main__":
    main()
