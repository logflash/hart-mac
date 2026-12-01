"""Optimizations for the *upstream PyTorch* HART path (MPS), as runtime patches (upstream source untouched).

  install(model, fastvar=True, w8=True)

* FastVAR cached token pruning with the published HART semantics (csguoh/FastVAR @ de2b489, read, not executed):
  per-block attention / FFN outputs cached at the 36x36 scale; at 48x48 (50 %) and 64x64 (75 %) each block forwards
  only the tokens deviating most from the scale mean (re-selected before the FFN), restores the pruned slots from
  the area-resized cache, and appends only the kept tokens' K/V. Same algorithm as mlx_hart's FastVAR path.
* W8: transformer-block linears -> per-output-channel symmetric int8 weights, torch._weight_int8pack_mm (MPS kernel).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

FV_RATIOS = {48: 0.5, 64: 0.75}
_AREA = {}


def _area_resize(x, pn):
    """Exact area interpolation of an NCHW map to pn x pn (= F.interpolate(mode="area")), also for the non-divisor
    sizes (36 -> 48, 64) that MPS cannot do natively; the operator is built once in float64 and applied outside autocast,
    exactly as the runtime shim's interpolation, so results do not depend on which MPS port is underneath."""
    if x.device.type != "mps":
        return F.interpolate(x, size=(pn, pn), mode="area")
    n = x.shape[-1]
    key = (n, pn, x.dtype, x.device)
    if key not in _AREA:
        eye = torch.eye(n, dtype=torch.float64).reshape(n, 1, n, 1)
        _AREA[key] = F.interpolate(eye, size=(pn, 1), mode="area").reshape(n, pn).T.to(x.dtype).to(x.device)
    M = _AREA[key]
    with torch.autocast("mps", enabled=False):
        return M @ x @ M.T
FV_CACHE = 36


class Int8Linear(nn.Module):
    """Weight-only int8 (per output channel, symmetric) linear via torch._weight_int8pack_mm."""

    def __init__(self, lin: nn.Linear):
        super().__init__()
        w = lin.weight.detach().float()
        s = w.abs().amax(dim=1).clamp(min=1e-8) / 127.0
        self.register_buffer("w", torch.round(w / s[:, None]).clamp(-127, 127).to(torch.int8))
        self.register_buffer("s", s)
        self.bias = None if lin.bias is None else nn.Parameter(lin.bias.detach().clone(), requires_grad=False)
        self.in_features, self.out_features = lin.in_features, lin.out_features

    @property
    def weight(self):  # upstream LlamaAttention reads .weight of qkv_proj (F.linear with a fused bias)
        return _DequantProxy(self)

    def forward(self, x):
        shp = x.shape
        x2 = x.reshape(-1, shp[-1]).to(torch.float16)
        y = torch._weight_int8pack_mm(x2, self.w, self.s.to(x2.dtype))
        if self.bias is not None:
            y = y + self.bias.to(y.dtype)
        return y.reshape(*shp[:-1], self.out_features)


class _DequantProxy:
    def __init__(self, m):
        self.m = m


def _linear(module, x, bias=None):
    """F.linear that also accepts Int8Linear (upstream calls F.linear(x, qkv_proj.weight, bias=...))."""
    if isinstance(module, Int8Linear):
        y = module(x)
        return y if bias is None else y + bias.to(y.dtype)
    return F.linear(x, module.weight, bias)


def _patch_attention_linear():
    """Upstream LlamaAttention.forward does F.linear(x, self.qkv_proj.weight, bias=cat(...)); route it through
    _linear when qkv_proj is an Int8Linear."""
    import hart.modules.networks.basic_hart as bh
    orig_linear = bh.F.linear

    def linear(input, weight, bias=None):
        if isinstance(weight, _DequantProxy):
            return _linear(weight.m, input, bias)
        return orig_linear(input, weight, bias)

    class _F:  # module proxy: only `linear` differs
        def __getattr__(self, n):
            return linear if n == "linear" else getattr(F, n)

    bh.F = _F()


def _select(t, keep):
    mean = t.mean(dim=1, keepdim=True)
    score = ((t - mean) ** 2).sum(-1)
    return torch.argsort(score, dim=1, descending=True)[:, :keep]  # (B, keep)


def _take(t, idx):
    return torch.gather(t, 1, idx[..., None].expand(-1, -1, t.shape[-1]))


def _restore(part, cache, idx, pn):
    B, _, _, C = cache.shape
    full = _area_resize(cache.permute(0, 3, 1, 2), pn).permute(0, 2, 3, 1)
    full = full.reshape(B, pn * pn, C).clone().to(part.dtype)
    full.scatter_(1, idx[..., None].expand(-1, -1, C), part)
    return full


def _pruned_attention(attn, x, idx, si, context_position_ids, m_maskgit):
    """Upstream LlamaAttention.forward (si > 0, inference, KV caching, SDPA path) on a subset of tokens."""
    import hart.modules.networks.basic_hart as bh
    B, L, C = x.shape
    pos = bh.get_position_ids(B, attn.patch_nums[1:], x.device, si=si - 1, m_maskgit=m_maskgit)
    pos = pos + context_position_ids[:, -1].unsqueeze(-1).unsqueeze(-1)
    pos = torch.gather(pos, 1, idx[..., None].expand(-1, -1, 2))
    bias = torch.cat((attn.q_bias, attn.zero_k_bias, attn.v_bias))
    qkv = _linear(attn.qkv_proj, x, bias).view(B, L, 3, attn.num_heads, attn.head_dim)
    q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0)  # (B, H, L, D)
    cos, sin = attn.rotary_emb(v, pos)
    q, k = bh.apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1)
    k = attn.cached_k = torch.cat((attn.cached_k, k), dim=2)
    v = attn.cached_v = torch.cat((attn.cached_v, v), dim=2)
    o = F.scaled_dot_product_attention(q, k, v, scale=attn.scale).transpose(1, 2).reshape(B, L, C)
    return attn.proj(o)


def _fastvar_forward(self, x, cond_BD, attn_bias, si=-1, context_position_ids=None, context_mask=None,
                     m_maskgit=None):
    pns = self.attn.patch_nums
    pn = pns[si] if si > 0 else None
    if pn in FV_RATIOS and getattr(self, "_fv_cache", None) is not None:
        B, L, C = x.shape
        keep = L - int(L * FV_RATIOS[pn])
        ca, cf = self._fv_cache
        idx = _select(x, keep)
        a = _pruned_attention(self.attn, self.ln_wo_grad(_take(x, idx)), idx, si, context_position_ids, m_maskgit)
        x = x + _restore(a, ca, idx, pn)
        idx = _select(x, keep)
        f = self.ffn(self.ln_wo_grad(_take(x, idx)))
        return x + _restore(f, cf, idx, pn)
    if pn == FV_CACHE:
        a = self.attn(self.ln_wo_grad(x), attn_bias=attn_bias, context_position_ids=context_position_ids,
                      context_mask=context_mask, si=si, m_maskgit=m_maskgit)
        x = x + a
        f = self.ffn(self.ln_wo_grad(x))
        B, L, C = x.shape
        self._fv_cache = (a.reshape(B, pn, pn, C), f.reshape(B, pn, pn, C))
        return x + f
    if si == 0:
        self._fv_cache = None  # new generation
    return self._orig_forward(x, cond_BD, attn_bias, si=si, context_position_ids=context_position_ids,
                              context_mask=context_mask, m_maskgit=m_maskgit)


def _clamp_diffusion_input(net, bound=1e3):
    """fp16 guard for the residual diffusion MLP (same fix as mlx_hart.pipeline._diffuse): IDDPM's learned-variance
    interpolation can extrapolate to a noise scale of ~1e7 on rare tokens. fp32 absorbs it (the last step clips x0),
    but under fp16 weights/autocast the MLP input overflows to inf -> NaN -> an all-black image. Only the MLP input is
    clamped; the sampler's own x is untouched, so outputs are bit-identical whenever |x| <= bound."""
    orig = net.forward_with_cfg

    def fwd(x, t, c, cfg_scale):
        return orig(x.clamp(-bound, bound), t, c, cfg_scale)

    net.forward_with_cfg = fwd


def install(model, fastvar=False, w8=False, diff_clamp=True):
    if diff_clamp:
        _clamp_diffusion_input(model.diffloss.net)
    if w8:
        _patch_attention_linear()
        for b in model.blocks:
            b.attn.qkv_proj = Int8Linear(b.attn.qkv_proj)
            b.attn.proj = Int8Linear(b.attn.proj)
            for n in ("gate_proj", "up_proj", "down_proj"):
                setattr(b.ffn, n, Int8Linear(getattr(b.ffn, n)))
    if fastvar:
        for b in model.blocks:
            assert b.disable_aln and not b.shared_aln and not b.use_cross_attn
            b._orig_forward = b.forward
            b.forward = _fastvar_forward.__get__(b)
    return model
