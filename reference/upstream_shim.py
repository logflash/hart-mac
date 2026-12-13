"""Run the *unmodified* upstream HART code on a non-CUDA device.

Everything here is a runtime patch; nothing under ../hart is edited.

Patches:
  1. `hart_backend.fused_kernels` (CUDA extension) -> a pure-PyTorch module whose
     `rms_norm` reproduces the CUDA kernel's math exactly (fp32 statistics, cast to
     the input dtype, then multiply by the weight).
  2. `Tensor.cuda()` / `Module.cuda()` -> move to the chosen device instead.
  3. `hart.utils.tools.__device` (used for the sampling generator) -> the chosen device.
  4. MPS only: the MPS gaps (area interpolation, float64 tables) and the fp32 regions that upstream's autocast
     guards do not cover on MPS (RoPE tables, quantizer / context embedding); see _install_mps_patches.
"""
import os
import sys
import types

import torch

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# upstream HART: $HART_UPSTREAM, else this repository itself (hart-mac: upstream code at the repo root), else ../hart
UPSTREAM = next(p for p in (os.environ.get("HART_UPSTREAM"), _REPO, os.path.join(_REPO, "..", "hart"))
                if p and os.path.isdir(os.path.join(p, "hart", "modules")))


def _rms_norm(out, x, weight, eps, use_quant=False):
    assert not use_quant
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    out.copy_((xf * inv).to(x.dtype) * weight.to(x.dtype))


def install(device: str = "cpu"):
    dev = torch.device(device)

    fused = types.ModuleType("hart_backend.fused_kernels")
    fused.rms_norm = _rms_norm

    def _unavailable(*a, **k):
        raise RuntimeError("fused RoPE kernels are not used on the inference path")

    fused.fused_rope_forward_func = _unavailable
    fused.fused_rope_with_pos_forward_func = _unavailable
    fused.fused_rope_backward_func = _unavailable
    pkg = types.ModuleType("hart_backend")
    pkg.fused_kernels = fused
    sys.modules["hart_backend"] = pkg
    sys.modules["hart_backend.fused_kernels"] = fused

    torch.Tensor.cuda = lambda self, *a, **k: self.to(dev)
    torch.nn.Module.cuda = lambda self, *a, **k: self.to(dev)

    if UPSTREAM not in sys.path:
        sys.path.insert(0, UPSTREAM)
    import hart.utils.tools as tools

    tools.__dict__["__device"] = device
    tools.get_device = lambda: device
    if dev.type == "mps" and not _mps_native():
        _install_mps_patches()
    return dev


def _mps_native():
    """True on hart-mac's mps branch, whose HART code already runs on MPS (device handling, exact area interpolation,
    fp32 regions under autocast): then only the device setting above is needed and the MPS patches are skipped."""
    import hart.modules.networks.utils as U
    return hasattr(U, "mps_interpolate")


def _install_mps_patches():
    """The three MPS gaps HART hits (verified on torch 2.15):
    (a) F.interpolate(mode='area') to a non-divisor size -> adaptive pooling, unimplemented on MPS;
        replaced by the exact separable area operator (matrix built on CPU in float64);
    (b) float64 schedule tables moved to MPS in _extract_into_tensor -> cast to float32 first;
    (c) sampling generator must live on MPS -> handled by tools.__device = 'mps' above.
    """
    import torch.nn.functional as F

    import hart.modules.diffusion.gaussian_diffusion as gd

    _interp = F.interpolate
    _mats = {}

    def area_matrix(n_in, n_out, dtype, device):
        key = (n_in, n_out, dtype, device)
        if key not in _mats:
            eye = torch.eye(n_in, dtype=torch.float64).reshape(n_in, 1, n_in, 1)
            M = _interp(eye, size=(n_out, 1), mode="area").reshape(n_in, n_out).T
            _mats[key] = M.to(dtype=dtype, device=device)
        return _mats[key]

    def interpolate(x, size=None, scale_factor=None, mode="nearest", **kw):
        if mode == "area" and x.device.type == "mps" and size is not None:
            h, w = (size, size) if isinstance(size, int) else size
            Mh = area_matrix(x.shape[-2], h, x.dtype, x.device)
            Mw = area_matrix(x.shape[-1], w, x.dtype, x.device)
            # F.interpolate is not an autocast op (it runs in x's dtype); a plain matmul would be cast to fp16
            with torch.autocast("mps", enabled=False):
                return Mh @ x @ Mw.T
        return _interp(x, size=size, scale_factor=scale_factor, mode=mode, **kw)

    F.interpolate = interpolate
    _fp32_regions_under_autocast()

    def extract(arr, timesteps, broadcast_shape):
        res = torch.from_numpy(arr.astype("float32")).to(device=timesteps.device)[timesteps]
        while len(res.shape) < len(broadcast_shape):
            res = res[..., None]
        return res + torch.zeros(broadcast_shape, device=timesteps.device)

    gd._extract_into_tensor = extract


def _fp32_regions_under_autocast():
    """(d) Upstream keeps two kinds of regions in fp32 under fp16 autocast, and neither guard works on MPS:
      * the RoPE frequency tables: `torch.autocast(device_type=..., enabled=False)` with device_type replaced by
        "cpu" when the tensor is on MPS (a transformers idiom from before MPS had autocast), so MPS autocast stays
        on and `inv_freq @ positions` runs in fp16 -- angles of several hundred radians lose ~0.25 rad;
      * `torch.cuda.amp.autocast(enabled=False)` (VAR quantizer f_hat accumulation, context embedding), which only
        disables CUDA autocast.
    On CUDA both run in fp32. Without this patch upstream-on-MPS fp16 exceeded the official CUDA fp16 strict budget
    ~4x in logit error and ~25x in KL (results/cuda/APPLE_VALIDATION.md, 29 Nov). fp32 runs are unaffected."""
    import contextlib

    import hart.modules.networks.basic_hart as bh

    for cls in (bh.FusedLlamaRotaryEmbedding2DWithPos, bh.LlamaRotaryEmbedding1D, bh.LlamaRotaryEmbedding):
        def fwd(self, *a, _f=cls.forward, **k):
            with torch.autocast("mps", enabled=False):
                return _f(self, *a, **k)
        cls.forward = fwd

    def cuda_amp_autocast(enabled=True, dtype=torch.float16, cache_enabled=True):
        return contextlib.nullcontext() if enabled else torch.autocast("mps", enabled=False)

    torch.cuda.amp.autocast = cuda_amp_autocast
