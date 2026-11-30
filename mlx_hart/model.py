"""HART (0.7B, 1024px) inference modules in MLX.

Mirrors mit-han-lab/hart@e28a41f numerically. Layout conventions:
  * activations are (B, L, C) for the transformer and NHWC for all image-space tensors;
  * f_hat (the accumulated latent) is (B, 64, 64, 32) NHWC;
  * token order inside a scale is row-major (h * pn + w), as upstream.
"""
import math
from typing import List, Optional

import mlx.core as mx
import mlx.nn as nn

PATCH_NUMS = (1, 2, 3, 4, 5, 7, 9, 12, 16, 21, 27, 36, 48, 64)
C, H, HD, DEPTH, CVAE, V, CTX = 1536, 24, 64, 24, 32, 4096, 300
ATTN_SCALE = 0.25 / math.sqrt(HD)  # upstream: attn_l2_norm=False -> 0.25/sqrt(head_dim)

# Optional additive attention bias over cached KEY positions, shape (2B, max_len), set by the pipeline for
# padding-collapse experiments (log-multiplicity of collapsed duplicate keys). None = plain attention.
ATTN_KBIAS = [None]


def rms_norm(x, w, eps=1e-6):
    # upstream CUDA kernel: fp32 statistics, cast to input dtype, then * weight
    xf = x.astype(mx.float32)
    y = (xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)).astype(x.dtype)
    return y * w.astype(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dims, eps=1e-6, fast=False):
        super().__init__()
        self.weight = mx.ones((dims,))
        self.eps = eps
        self.fast = fast

    def __call__(self, x):
        if self.fast:
            return mx.fast.rms_norm(x, self.weight.astype(x.dtype), self.eps)
        return rms_norm(x, self.weight, self.eps)


def rotate_half(x):
    h = x.shape[-1] // 2
    return mx.concatenate([-x[..., h:], x[..., :h]], axis=-1)


# ----------------------------------------------------------------------------- rotary tables
def rope_1d(pos, dim=HD, base=10000.0):
    """pos: (B, L) float -> cos, sin: (B, L, dim). Same layout as HF LlamaRotaryEmbedding."""
    inv = 1.0 / (base ** (mx.arange(0, dim, 2, dtype=mx.float32) / dim))  # (dim/2,)
    f = pos.astype(mx.float32)[..., None] * inv  # (B, L, dim/2)
    emb = mx.concatenate([f, f], axis=-1)
    return mx.cos(emb), mx.sin(emb)


def rope_2d(pos, dim=HD, base=10000.0):
    """pos: (B, L, 2) float -> cos, sin: (B, L, dim).

    Reproduces upstream LlamaRotaryEmbedding (2-D): per token the layout is
    [x*f, x*f, y*f, y*f] with f the dim/4 inverse frequencies (stride 4).
    """
    inv = 1.0 / (base ** (mx.arange(0, dim, 4, dtype=mx.float32) / dim))  # (dim/4,)
    p = pos.astype(mx.float32)
    fx = p[..., 0:1] * inv
    fy = p[..., 1:2] * inv
    emb = mx.concatenate([fx, fx, fy, fy], axis=-1)
    return mx.cos(emb), mx.sin(emb)


def scale_positions(si: int):
    """2-D position ids of the tokens of scale si (>= 1), before the text offset. (pn*pn, 2)."""
    pn = PATCH_NUMS[si]
    i = mx.arange(pn, dtype=mx.float32)
    ii = mx.broadcast_to(i[:, None], (pn, pn))
    jj = mx.broadcast_to(i[None, :], (pn, pn))
    coords = mx.stack([ii, jj], axis=-1) / pn * PATCH_NUMS[-1]
    return coords.reshape(-1, 2)


# ----------------------------------------------------------------------------- KV cache
class KVCache:
    """Per-layer KV cache. 'concat' mirrors upstream; 'prealloc' writes into a fixed buffer."""

    def __init__(self, mode="concat", max_len=CTX + sum(p * p for p in PATCH_NUMS[1:])):
        self.mode, self.max_len = mode, max_len
        self.k = self.v = None
        self.offset = 0

    def update(self, k, v):
        L = k.shape[2]
        if self.mode == "concat":
            if self.k is None:
                self.k, self.v = k, v
            else:
                self.k = mx.concatenate([self.k, k], axis=2)
                self.v = mx.concatenate([self.v, v], axis=2)
            self.offset += L
            return self.k, self.v
        if self.k is None:
            B, Hh, _, D = k.shape
            self.k = mx.zeros((B, Hh, self.max_len, D), dtype=k.dtype)
            self.v = mx.zeros((B, Hh, self.max_len, D), dtype=v.dtype)
        self.k[:, :, self.offset:self.offset + L, :] = k
        self.v[:, :, self.offset:self.offset + L, :] = v
        self.offset += L
        return self.k[:, :, :self.offset, :], self.v[:, :, :self.offset, :]


# ----------------------------------------------------------------------------- transformer
class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv_proj = nn.Linear(C, 3 * C, bias=False)
        self.q_bias = mx.zeros((C,))
        self.v_bias = mx.zeros((C,))
        self.proj = nn.Linear(C, C)

    def __call__(self, x, cos, sin, cache: KVCache, kv_index=None):
        B, L, _ = x.shape
        bias = mx.concatenate([self.q_bias, mx.zeros_like(self.q_bias), self.v_bias]).astype(x.dtype)
        qkv = (self.qkv_proj(x) + bias).reshape(B, L, 3, H, HD).transpose(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, H, L, HD)
        cos = cos[:, None].astype(x.dtype)
        sin = sin[:, None].astype(x.dtype)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        k, v = cache.update(k, v)
        kb = ATTN_KBIAS[0]
        if kb is not None:
            kb = kb[:, : k.shape[2]]
        if kv_index is not None:  # stage-sparse attention: attend to a subset of cached positions
            k = mx.take(k, kv_index, axis=2)
            v = mx.take(v, kv_index, axis=2)
            if kb is not None:
                kb = mx.take(kb, kv_index, axis=1)
        mask = None if kb is None else kb[:, None, None, :].astype(q.dtype)
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=ATTN_SCALE, mask=mask)
        return self.proj(o.transpose(0, 2, 1, 3).reshape(B, L, C))


class FFN(nn.Module):
    def __init__(self, hidden=4096):
        super().__init__()
        self.gate_proj = nn.Linear(C, hidden, bias=False)
        self.up_proj = nn.Linear(C, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, C, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    """disable_aln=True, shared_aln=False: plain pre-norm; ONE RMSNorm weight used twice."""

    def __init__(self):
        super().__init__()
        self.attn = Attention()
        self.ffn = FFN()
        self.ln_wo_grad = RMSNorm(C)

    def __call__(self, x, cos, sin, cache, kv_index=None):
        x = x + self.attn(self.ln_wo_grad(x), cos, sin, cache, kv_index)
        return x + self.ffn(self.ln_wo_grad(x))


class StepEmbedder(nn.Module):
    """TimestepEmbedder used as the 'level' (scale-index) embedding."""

    def __init__(self, dim=C, freq_dim=256):
        super().__init__()
        self.l0 = nn.Linear(freq_dim, dim)
        self.l2 = nn.Linear(dim, dim)
        self.freq_dim = freq_dim

    def __call__(self, t):
        half = self.freq_dim // 2
        freqs = mx.exp(-math.log(10000.0) * mx.arange(half, dtype=mx.float32) / half)
        args = t.astype(mx.float32)[:, None] * freqs[None]
        emb = mx.concatenate([mx.cos(args), mx.sin(args)], axis=-1).astype(self.l0.weight.dtype)
        return self.l2(nn.silu(self.l0(emb)))


class HeadNorm(nn.Module):
    """AdaLNBeforeHead: condition = max over ALL context tokens (padding included)."""

    def __init__(self):
        super().__init__()
        self.ln_wo_grad = RMSNorm(C)
        self.ada_lin = nn.Linear(C, 2 * C)

    def __call__(self, x, cond):
        c = mx.max(cond, axis=1, keepdims=True)
        ss = self.ada_lin(nn.silu(c)).reshape(-1, 1, 2, C)
        scale, shift = ss[:, :, 0], ss[:, :, 1]
        return self.ln_wo_grad(x) * (scale + 1) + shift


# ----------------------------------------------------------------------------- residual diffusion
class TimeEmbed(nn.Module):
    def __init__(self, dim=1024, freq_dim=256):
        super().__init__()
        self.l0 = nn.Linear(freq_dim, dim)
        self.l2 = nn.Linear(dim, dim)
        self.freq_dim = freq_dim

    def __call__(self, t):
        half = self.freq_dim // 2
        freqs = mx.exp(-math.log(10000.0) * mx.arange(half, dtype=mx.float32) / half)
        args = t.astype(mx.float32)[:, None] * freqs[None]
        emb = mx.concatenate([mx.cos(args), mx.sin(args)], axis=-1).astype(self.l0.weight.dtype)
        return self.l2(nn.silu(self.l0(emb)))


class ResBlock(nn.Module):
    def __init__(self, ch=1024):
        super().__init__()
        self.in_ln = nn.LayerNorm(ch, eps=1e-6)
        self.fc1 = nn.Linear(ch, ch)
        self.fc2 = nn.Linear(ch, ch)
        self.ada = nn.Linear(ch, 3 * ch)

    def __call__(self, x, y):
        shift, scale, gate = mx.split(self.ada(nn.silu(y)), 3, axis=-1)
        h = self.in_ln(x) * (1 + scale) + shift
        return x + gate * self.fc2(nn.silu(self.fc1(h)))


class FinalLayer(nn.Module):
    def __init__(self, ch=1024, out=2 * CVAE):
        super().__init__()
        self.norm_final = nn.LayerNorm(ch, eps=1e-6, affine=False)
        self.linear = nn.Linear(ch, out)
        self.ada = nn.Linear(ch, 2 * ch)

    def __call__(self, x, y):
        shift, scale = mx.split(self.ada(nn.silu(y)), 2, axis=-1)
        return self.linear(self.norm_final(x) * (1 + scale) + shift)


class DiffMLP(nn.Module):
    """SimpleMLPAdaLN (6 res blocks, width 1024) -> eps (32) + variance values (32)."""

    def __init__(self):
        super().__init__()
        self.time_embed = TimeEmbed()
        self.cond_embed = nn.Linear(C, 1024)
        self.input_proj = nn.Linear(CVAE, 1024)
        self.res_blocks = [ResBlock() for _ in range(6)]
        self.final_layer = FinalLayer()

    def __call__(self, x, t, c):
        x = self.input_proj(x)
        y = self.time_embed(t) + c  # c is already cond_embed(z) (hoisted out of the step loop)
        for b in self.res_blocks:
            x = b(x, y)
        return self.final_layer(x, y)

    def forward_with_cfg(self, x, t, c, cfg):
        half = x[: x.shape[0] // 2]
        out = self(mx.concatenate([half, half], axis=0), t, c)
        eps, rest = out[:, :CVAE], out[:, CVAE:]
        n = eps.shape[0] // 2
        half_eps = eps[:n] * (1 + cfg) - cfg * eps[n:]
        return mx.concatenate([mx.concatenate([half_eps, half_eps], axis=0), rest], axis=1)


class HART(nn.Module):
    def __init__(self):
        super().__init__()
        self.word_embed = nn.Linear(CVAE, C)
        self.context_embed = nn.Linear(C, C)
        self.context_norm = RMSNorm(C)
        self.lvl_embed = StepEmbedder()
        self.blocks = [Block() for _ in range(DEPTH)]
        self.head_nm = HeadNorm()
        self.head = nn.Linear(C, V)
        self.decoder_norm = RMSNorm(C)
        self.diff = DiffMLP()

    def level_table(self):
        return self.lvl_embed(mx.arange(len(PATCH_NUMS)))  # (14, C)

    def logits(self, x, cond):
        return self.head(self.head_nm(x, cond)).astype(mx.float32)


# ----------------------------------------------------------------------------- VAE decoder
class GroupNorm(nn.GroupNorm):
    def __init__(self, ch):
        super().__init__(32, ch, eps=1e-6, affine=True, pytorch_compatible=True)


class ResnetBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.norm1 = GroupNorm(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.norm2 = GroupNorm(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        if cin != cout:
            self.nin_shortcut = nn.Conv2d(cin, cout, 1)

    def __call__(self, x):
        h = self.conv1(nn.silu(self.norm1(x)))
        h = self.conv2(nn.silu(self.norm2(h)))
        if "nin_shortcut" in self:
            x = self.nin_shortcut(x)
        return x + h


class AttnBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.norm = GroupNorm(ch)
        self.qkv = nn.Conv2d(ch, 3 * ch, 1)
        self.proj_out = nn.Conv2d(ch, ch, 1)
        self.ch = ch

    def __call__(self, x):
        B, Hh, W, Cc = x.shape
        qkv = self.qkv(self.norm(x)).reshape(B, Hh * W, 3, Cc)
        q, k, v = (qkv[:, None, :, i, :] for i in range(3))  # (B, 1, HW, C)
        h = mx.fast.scaled_dot_product_attention(q, k, v, scale=Cc ** -0.5)
        return x + self.proj_out(h.reshape(B, Hh, W, Cc))


class Upsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def __call__(self, x):
        B, Hh, W, Cc = x.shape
        x = mx.broadcast_to(x[:, :, None, :, None, :], (B, Hh, 2, W, 2, Cc)).reshape(B, 2 * Hh, 2 * W, Cc)
        return self.conv(x)


class UpLevel(nn.Module):
    def __init__(self, cin, cout, attn, up):
        super().__init__()
        self.block = [ResnetBlock(cin if i == 0 else cout, cout) for i in range(3)]
        self.attn = [AttnBlock(cout) for _ in range(3)] if attn else []
        if up:
            self.upsample = Upsample(cout)


class Mid(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.block_1 = ResnetBlock(ch, ch)
        self.attn_1 = AttnBlock(ch)
        self.block_2 = ResnetBlock(ch, ch)


class Decoder(nn.Module):
    def __init__(self, ch=160, ch_mult=(1, 1, 2, 2, 4), z=CVAE):
        super().__init__()
        n = len(ch_mult)
        block_in = ch * ch_mult[-1]
        self.conv_in = nn.Conv2d(z, block_in, 3, padding=1)
        self.mid = Mid(block_in)
        ups = [None] * n
        for i in reversed(range(n)):
            cout = ch * ch_mult[i]
            ups[i] = UpLevel(block_in, cout, attn=(i == n - 1), up=(i != 0))
            block_in = cout
        self.up = ups
        self.norm_out = GroupNorm(block_in)
        self.conv_out = nn.Conv2d(block_in, 3, 3, padding=1)

    def __call__(self, z):
        h = self.conv_in(z)
        h = self.mid.block_2(self.mid.attn_1(self.mid.block_1(h)))
        for i in reversed(range(len(self.up))):
            lvl = self.up[i]
            for j in range(3):
                h = lvl.block[j](h)
                if lvl.attn:
                    h = lvl.attn[j](h)
            if "upsample" in lvl:
                h = lvl.upsample(h)
        return self.conv_out(nn.silu(self.norm_out(h)))


class VAE(nn.Module):
    """Decoder side of the hybrid tokenizer + the multi-scale quantizer helpers."""

    def __init__(self):
        super().__init__()
        self.decoder = Decoder()
        self.post_quant_conv = nn.Conv2d(CVAE, CVAE, 3, padding=1)
        self.embedding = nn.Embedding(V, CVAE)
        self.phi = [nn.Conv2d(CVAE, CVAE, 3, padding=1) for _ in range(4)]
        K = 4
        self.ticks = [1 / 3 / K + i * ((1 - 1 / 3 / K) - 1 / 3 / K) / (K - 1) for i in range(K)]  # np.linspace

    def phi_index(self, si):
        at = si / (len(PATCH_NUMS) - 1)
        d = [abs(t - at) for t in self.ticks]
        return d.index(min(d))

    def apply_phi(self, si, h):
        # Phi: h * (1 - 0.5) + conv(h) * 0.5
        return h * 0.5 + self.phi[self.phi_index(si)](h) * 0.5

    def decode(self, f_hat):
        img = self.decoder(self.post_quant_conv(f_hat))
        return mx.clip(img, -1, 1)
