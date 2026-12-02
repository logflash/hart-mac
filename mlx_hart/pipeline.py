"""End-to-end HART text-to-image inference in MLX, with teacher-forcing and stage timers.

    pipe = Pipeline(Options(dtype="float16"))
    img, info = pipe.generate("a cat", seed=0)        # img: uint8 (1024, 1024, 3)

Teacher forcing (validation): pass `force` = a reference dump (dict of numpy arrays with keys
idx_{k}, gumbel_{k}, diff_noise_{j}); every random draw is then taken from the dump, and
`record` collects the MLX intermediates under the same names for comparison.
"""
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from . import model as M
from .model import CTX, CVAE, HART, PATCH_NUMS, VAE, KVCache, rope_1d, rope_2d, scale_positions

ROOT = Path(__file__).resolve().parent.parent
CKPT = ROOT / "checkpoints"
UPSTREAM = ROOT.parent / "hart"
FASTVAR_CACHE_SCALE = 36  # csguoh/FastVAR HART: cache_scale_step = [36, 36]
DTYPES = {"float32": mx.float32, "float16": mx.float16, "bfloat16": mx.bfloat16}


@dataclass
class Options:
    device: str = "gpu"             # "gpu" (Metal) | "cpu": MLX default device for weights and compute
    dtype: str = "float32"          # HART transformer + diffusion MLP
    text_dtype: str = "float32"     # Qwen2 (upstream loads fp32)
    vae_dtype: str = "float32"
    kv: str = "concat"              # "concat" (upstream) | "prealloc"
    cfg: float = 4.5
    more_smooth: bool = True        # upstream sample.py default
    sync_per_scale: bool = True     # mx.eval at every scale (needed for per-scale timers)
    compile: bool = False           # mx.compile the per-scale transformer pass
    trim_padding: bool = False      # encode/attend real prompt tokens only (changes outputs)
    quant_bits: int = 0             # 0 = off; 8 or 4 = weight-only quantization of HART linears
    quant_group: int = 64
    quant_jit_rows: int = 0         # >0: keep int weights resident, but for matmuls with >= this many rows dequantize the
                                    # layer's weight just-in-time and use the fp16 GEMM (quantized GEMM is slower there)
    text_quant_bits: int = 0
    fastvar: bool = False           # FastVAR cached token pruning at the 48 / 64 scales
    fastvar_ratios: dict = field(default_factory=lambda: {48: 0.5, 64: 0.75})
    fastvar_fp32_residual: bool = False  # diagnostic: keep the residual stream (and so FastVAR's selection scores) in
                                         # fp32 at the pruned scales, as upstream fp16 autocast does (fp32 weights)
    cache_limit_gb: float = -1      # >= 0: mx.set_cache_limit (MLX keeps freed buffers otherwise)
    free_kv_early: bool = False     # drop the KV cache once the final scale is done (before diffusion/decode)
    # padding trim inside the generator (text encoder still sees all 300 tokens):
    pad_keep: int = -1              # -1 = off (upstream); K >= 0 = keep real tokens + K evenly spaced pads (incl. the last)
    pad_bias: bool = False          # add log-multiplicity key bias: kept pads stand for all pads; the 300 identical
                                    # unconditional tokens collapse exactly
    head_full_max: bool = False     # head AdaLN condition = max over the FULL 300 context states (as upstream)
    sparse_first: int = 3           # stage-sparse: leading stages kept (stage 0 = text, 1 = 2x2, 2 = 3x3, ...)
    sparse_local: int = 2           # stage-sparse: most recent stages kept (incl. the current one)
    sparse_drop: tuple = ()         # diagnostic: if non-empty, drop exactly these key stages instead (F/L ignored)
    sparse_attn_from: int = 0       # 0 = off; else for scales with pn >= this, attend only to the text,
                                    # the first 2 image scales and the previous + current scale
                                    # (HART appendix A.1: "first 3 stages + 2 local stages")


# ----------------------------------------------------------------------------- diffusion schedule
def diffusion_schedule(steps=8, T=1000):
    """Replicates upstream create_diffusion(timestep_respacing=str(steps), noise_schedule='cosine')
    in float64 (learned-range variance, eps prediction)."""
    ab = lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2
    betas = np.array([min(1 - ab((i + 1) / T) / ab(i / T), 0.999) for i in range(T)], np.float64)
    ac = np.cumprod(1.0 - betas)
    # space_timesteps(T, str(steps))
    frac = (T - 1) / (steps - 1)
    use = sorted({int(round(i * frac)) for i in range(steps)})
    last, nb, tmap = 1.0, [], []
    for i, a in enumerate(ac):
        if i in use:
            nb.append(1 - a / last)
            last = a
            tmap.append(i)
    b = np.array(nb, np.float64)
    ac = np.cumprod(1.0 - b)
    acp = np.append(1.0, ac[:-1])
    post_var = b * (1.0 - acp) / (1.0 - ac)
    tab = dict(
        tmap=np.array(tmap, np.int64),
        sqrt_recip_ac=np.sqrt(1.0 / ac),
        sqrt_recipm1_ac=np.sqrt(1.0 / ac - 1),
        log_var_min=np.log(np.append(post_var[1], post_var[1:])),
        log_var_max=np.log(b),
        coef1=b * np.sqrt(acp) / (1.0 - ac),
        coef2=(1.0 - acp) * np.sqrt(1.0 - b) / (1.0 - ac),
    )
    return {k: (v if k == "tmap" else v.astype(np.float32)) for k, v in tab.items()}


def _system_prompt():
    ns = {}
    exec((UPSTREAM / "hart" / "utils" / "constants.py").read_text(), ns)
    return ns["llm_system_prompt"]


# ----------------------------------------------------------------------------- text encoder
class TextEncoder:
    """Qwen2-1.5B via mlx-lm weights, with HF's exact mask: causal AND key-is-not-padding."""

    def __init__(self, dtype=mx.float32, quant_bits=0, trim_padding=False):
        from mlx_lm.utils import _get_classes, load_config
        from transformers import AutoTokenizer

        path = CKPT / "Qwen2-VL-1.5B-Instruct"
        # The checkpoint also stores a 665M-parameter Qwen2-VL vision tower ("visual.*") that
        # HF's AutoModel silently ignores; mlx-lm's strict loader rejects it. Load only the
        # language model, strictly.
        config = load_config(path)
        model_cls, args_cls = _get_classes(config)
        self.model = model_cls(args_cls.from_dict(config))
        w = {}
        for f in sorted(path.glob("model-*.safetensors")):
            w.update({k: v for k, v in mx.load(str(f)).items() if k.startswith("model.")})
        self.model.load_weights(list(self.model.sanitize(w).items()), strict=True)
        self.model.set_dtype(dtype)
        if quant_bits:
            nn.quantize(self.model, group_size=64, bits=quant_bits)
        self.tok = AutoTokenizer.from_pretrained(str(path))
        self.sys_ids = self.tok(_system_prompt(), truncation=True, max_length=CTX).input_ids
        self.trim = trim_padding
        mx.eval(self.model.parameters())

    def tokenize(self, prompt):
        ids = np.array(self.tok(prompt, padding="max_length", max_length=CTX, truncation=True).input_ids)
        mask = ids != self.tok.pad_token_id
        pos = np.cumsum(mask) - 1
        return ids, mask, pos

    def __call__(self, prompt):
        ids, mask, pos = self.tokenize(prompt)
        n_real = int(mask.sum())
        if self.trim:
            ids, mask, pos = ids[:n_real], mask[:n_real], pos[:n_real]
        full = np.concatenate([np.array(self.sys_ids), ids])[None]
        fmask = np.concatenate([np.ones(len(self.sys_ids), bool), mask])
        N = full.shape[1]
        attn = mx.array(np.tril(np.ones((N, N), bool)) & fmask[None, :])[None, None]
        inner = self.model.model
        h = inner.embed_tokens(mx.array(full))
        for layer in inner.layers:
            h = layer(h, attn, None)
        h = inner.norm(h)[:, len(self.sys_ids):].astype(mx.float32)
        return h, mx.array(mask[None]), mx.array(pos[None])


# ----------------------------------------------------------------------------- pipeline
class Pipeline:
    def __init__(self, opt: Optional[Options] = None, load_text=True):
        self.opt = opt = opt or Options()
        t0 = time.perf_counter()
        if opt.device not in ("gpu", "cpu"):
            raise ValueError(f"device must be 'gpu' or 'cpu', got {opt.device!r}")
        # set before any array is created, so weights and every op land on the chosen device
        mx.set_default_device(mx.cpu if opt.device == "cpu" else mx.gpu)
        if opt.cache_limit_gb >= 0:
            mx.set_cache_limit(int(opt.cache_limit_gb * 1e9))
        dt = DTYPES[opt.dtype]
        self.hart = HART()
        self.hart.load_weights(str(CKPT / "mlx" / "hart.safetensors"), strict=True)
        self.hart.set_dtype(dt)
        if opt.quant_bits:
            # weight-only quantization of the transformer's linear layers; the diffusion MLP,
            # head and the small embeddings stay in 16-bit (as the proposal specifies)
            def pred(path, m):
                return isinstance(m, nn.Linear) and path.startswith("blocks.")
            nn.quantize(self.hart, group_size=opt.quant_group, bits=opt.quant_bits, class_predicate=pred)
            if opt.quant_jit_rows:
                for b in self.hart.blocks:
                    b.attn.qkv_proj = JITDequantLinear(b.attn.qkv_proj, opt.quant_jit_rows)
                    b.attn.proj = JITDequantLinear(b.attn.proj, opt.quant_jit_rows)
                    for n in ("gate_proj", "up_proj", "down_proj"):
                        setattr(b.ffn, n, JITDequantLinear(getattr(b.ffn, n), opt.quant_jit_rows))
        self.vae = VAE()
        self.vae.load_weights(str(CKPT / "mlx" / "vae.safetensors"), strict=True)
        self.vae.set_dtype(DTYPES[opt.vae_dtype])
        self.interp = mx.load(str(CKPT / "mlx" / "interp.safetensors"))
        self.sched = {k: (v if k == "tmap" else mx.array(v)) for k, v in diffusion_schedule().items()}
        self.text = TextEncoder(DTYPES[opt.text_dtype], opt.text_quant_bits, opt.trim_padding) if load_text else None
        self.lvl = self.hart.level_table()
        mx.eval(self.hart.parameters(), self.vae.parameters(), self.lvl)
        self.load_time = time.perf_counter() - t0
        self._compiled = {}

    # -- helpers ---------------------------------------------------------------
    def _up(self, x, pn):  # (B, pn, pn, C) -> (B, 64, 64, C), exact torch bicubic
        U = self.interp[f"up_{pn}"].astype(x.dtype)
        return mx.einsum("ip,bpqc,jq->bijc", U, x, U)

    def _down(self, x, pn):  # (B, 64, 64, C) -> (B, pn, pn, C), exact torch area
        D = self.interp[f"down_{pn}"].astype(x.dtype)
        return mx.einsum("ip,bpqc,jq->bijc", D, x, D)

    def _blocks(self, x, cos, sin, caches, kv_index=None):
        for b, c in zip(self.hart.blocks, caches):
            x = b(x, cos, sin, c, kv_index)
        return x

    def _sparse_index(self, si, n_ctx):
        """Cached positions kept at scale si: the first `sparse_first` stages + the last `sparse_local` stages
        (defaults 3 / 2 = text + scales 1-2 + scales si-1, si, the HART appendix pattern)."""
        starts = [0, n_ctx]
        for p in PATCH_NUMS[1:]:
            starts.append(starts[-1] + p * p)
        if self.opt.sparse_drop:
            keep = [(starts[i], starts[i + 1]) for i in range(si + 1) if i not in self.opt.sparse_drop]
        else:
            F, Lc = self.opt.sparse_first, self.opt.sparse_local
            lo = max(F, si + 1 - Lc)
            keep = [(0, starts[F])] + ([(starts[lo], starts[si + 1])] if lo <= si else [])
        import numpy as _np
        return mx.array(_np.concatenate([_np.arange(a, b) for a, b in keep]).astype(_np.int32))

    def _blocks_fastvar(self, x, cos, sin, caches, pn, prev, ratio):
        """FastVAR cached token pruning (csguoh/FastVAR, HART config): at large scales each block
        forwards only the tokens that deviate most from the scale mean; the attention and FFN
        outputs of the pruned slots are restored from the previous scale's outputs (area-resized).
        """
        B, L, Cc = x.shape
        keep = L - int(L * ratio)
        new_prev = []
        dt = x.dtype
        if self.opt.fastvar_fp32_residual:
            x = x.astype(mx.float32)

        def select(t):
            # tokens that deviate most from the scale mean are "pivotal" (published FastVAR scoring)
            mean = mx.mean(t, axis=1, keepdims=True)
            score = mx.sum((t - mean).astype(mx.float32) ** 2, axis=-1)  # (B, L)
            return mx.argsort(-score, axis=1)[:, :keep]  # (B, keep)

        def restore(part, cache_full, sel):
            full = self._area_any(cache_full, pn).reshape(B, L, Cc)
            return mx.put_along_axis(full, sel[..., None], part, axis=1)

        take = lambda t, sel: mx.take_along_axis(t, sel[..., None], axis=1)
        for li, (b, c) in enumerate(zip(self.hart.blocks, caches)):
            pa, pf = prev[li]
            sel = select(x)  # selection for the attention branch
            a_out = b.attn(b.ln_wo_grad(take(x, sel)).astype(dt), take(cos, sel), take(sin, sel), c)
            a_full = restore(a_out, pa, sel)
            x = x + a_full
            sel = select(x)  # re-selected for the FFN branch, as in the published code
            f_full = restore(b.ffn(b.ln_wo_grad(take(x, sel)).astype(dt)), pf, sel)
            x = x + f_full
            new_prev.append((a_full.reshape(B, pn, pn, Cc), f_full.reshape(B, pn, pn, Cc)))
        return x, new_prev

    def _area_any(self, x, pn):
        """Area (adaptive-avg) resize from any size to pn, via cached 1-D operators."""
        n = x.shape[1]
        key = f"area_{n}_{pn}"
        if key not in self.interp:
            import torch
            import torch.nn.functional as F
            eye = torch.eye(n, dtype=torch.float64).reshape(n, 1, n, 1)
            M = F.interpolate(eye, size=(pn, 1), mode="area").reshape(n, pn).T
            self.interp[key] = mx.array(M.float().numpy())
        M = self.interp[key].astype(x.dtype)
        return mx.einsum("ip,bpqc,jq->bijc", M, x, M)

    def _blocks_with_outputs(self, x, cos, sin, caches):
        """Plain forward that also returns per-block attention / FFN outputs (FastVAR's cache)."""
        outs = []
        for b, c in zip(self.hart.blocks, caches):
            a = b.attn(b.ln_wo_grad(x), cos, sin, c)
            x = x + a
            f = b.ffn(b.ln_wo_grad(x))
            x = x + f
            outs.append((a, f))
        return x, outs

    @staticmethod
    def _topk_mask(logits, k):
        thresh = mx.min(mx.topk(logits, k, axis=-1), axis=-1, keepdims=True)
        return mx.where(logits < thresh, -mx.inf, logits)

    # -- main ------------------------------------------------------------------
    def encode(self, prompt):
        return self.text(prompt)

    def generate(self, prompt=None, seed=0, ctx=None, force=None, record=None, timers=True, strict=False):
        """strict=True (with force): after each scale, continue from the REFERENCE f_hat / next-scale
        input instead of our own, so each scale's error is measured in isolation."""
        opt, m, vae = self.opt, self.hart, self.vae
        dt = DTYPES[opt.dtype]
        T = {}
        mem = T.setdefault("mem_peak_gb", {}) if getattr(self, "mem_probe", False) else None

        def sync(*a):
            if not timers:
                return
            mx.eval(*a)
            if mem is not None:  # per-stage peak (stage = since the previous sync)
                mem[f"after_{len(mem)}"] = mx.get_peak_memory() / 1e9
                mx.reset_peak_memory()
        clock = time.perf_counter
        t_start = clock()
        if ctx is None:
            ctx = self.encode(prompt)
            sync(ctx[0])
        states, mask, pos = ctx
        T["text"] = clock() - t_start
        cond_head = kb_ctx = None
        if opt.pad_keep >= 0 and states.shape[1] == CTX:
            states, pos, cond_head, kb_ctx = self._trim_context(states, mask, pos)
        key = mx.random.key(seed)
        B = 1
        E = vae.embedding.weight.astype(mx.float32)

        # ---- scale 0: the text tokens ------------------------------------------------------
        t0 = clock()
        n_ctx = states.shape[1]
        cond = m.context_embed(m.context_norm(
            mx.concatenate([states, mx.zeros_like(states)], axis=0).astype(dt)))  # (2B, n_ctx, C)
        pos2 = mx.concatenate([pos, mx.zeros_like(pos)], axis=0).astype(mx.float32)
        last = pos2[:, -1]  # text offset of the 2-D positions (cond: n_real - 1, uncond: 0)
        lvl = self.lvl.astype(dt)
        x = cond + lvl[0]
        n_img = sum(p * p for p in PATCH_NUMS[1:])
        caches = [KVCache(opt.kv, max_len=n_ctx + n_img) for _ in m.blocks]
        if cond_head is None:
            cond_head = cond
        M.ATTN_KBIAS[0] = None if kb_ctx is None else mx.concatenate(
            [kb_ctx, mx.zeros((kb_ctx.shape[0], n_img), dtype=mx.float32)], axis=1)
        f_hat = mx.zeros((B, 64, 64, CVAE), dtype=mx.float32)
        T["scales"] = []
        k_call = 0
        SN = len(PATCH_NUMS)
        prev_outs = None
        for si in range(SN - 1):
            ts = clock()
            ratio = si / (SN - 1)
            if si == 0:
                cos, sin = rope_1d(pos2)
            else:
                cos, sin = rope_2d(scale_positions(si)[None] + last[:, None, None])
            pn = PATCH_NUMS[si]
            if opt.fastvar and pn in opt.fastvar_ratios and prev_outs is not None:
                # published FastVAR (HART): pruned scales restore from the cache of scale 36 only
                h, _ = self._blocks_fastvar(x, cos, sin, caches, pn, prev_outs, opt.fastvar_ratios[pn])
            elif opt.fastvar and pn == FASTVAR_CACHE_SCALE:
                h, outs = self._blocks_with_outputs(x, cos, sin, caches)
                prev_outs = [(a.reshape(2 * B, pn, pn, -1), f.reshape(2 * B, pn, pn, -1)) for a, f in outs]
            else:
                h = self._run_blocks(si, x, cos, sin, caches)
            logits = m.logits(h, cond_head)
            t = opt.cfg * ratio
            logits = (1 + t) * logits[:B] - t * logits[B:]
            if si == 0:
                logits = logits[:, -1:, :]
            hB, idx, key = self._sample(logits, k_call, si, ratio, force, record, key, E)
            k_call += 1
            hB = hB.reshape(B, pn, pn, CVAE)
            f_hat = f_hat + vae.apply_phi(si, self._up(hB.astype(vae.phi[0].weight.dtype), pn)).astype(mx.float32)
            nxt = self._down(f_hat, PATCH_NUMS[si + 1])
            if record is not None:
                record[f"fhat_{si}"] = f_hat
                record[f"next_{si}"] = nxt
            if strict:
                f_hat = mx.array(force[f"fhat_{si}"].transpose(0, 2, 3, 1))
                nxt = mx.array(force[f"next_{si}"].transpose(0, 2, 3, 1))
            x = m.word_embed(nxt.reshape(B, -1, CVAE).astype(dt)) + lvl[si + 1]
            x = mx.concatenate([x, x], axis=0)
            if opt.sync_per_scale:
                sync(x, f_hat)
            T["scales"].append(clock() - ts)
        sync(x, f_hat)
        T["ar_loop"] = clock() - t0

        # ---- final scale: 4,096 tokens ------------------------------------------------------
        t1 = clock()
        si = SN - 1
        ratio = (SN - 2) / (SN - 1)  # upstream reuses the stale loop value
        cos, sin = rope_2d(scale_positions(si)[None] + last[:, None, None])
        if opt.fastvar and PATCH_NUMS[si] in opt.fastvar_ratios and prev_outs is not None:
            h, _ = self._blocks_fastvar(x, cos, sin, caches, PATCH_NUMS[si], prev_outs, opt.fastvar_ratios[PATCH_NUMS[si]])
        else:
            h = self._run_blocks(si, x, cos, sin, caches)
        logits = m.logits(h, cond_head)
        t = opt.cfg * ratio
        logits = (1 + t) * logits[:B] - t * logits[B:]
        h_soft, idx, key = self._sample(logits, k_call, si, ratio, force, record, key, E)
        disc = m.word_embed(E[idx].astype(dt))
        disc = mx.concatenate([disc, disc], axis=0)
        z = m.decoder_norm(h + disc).reshape(-1, h.shape[-1])  # (2B*4096, C)
        sync(z, h_soft)
        M.ATTN_KBIAS[0] = None
        if opt.free_kv_early:
            for c in caches:
                c.k = c.v = None
            caches = prev_outs = x = h = logits = None
        T["final_scale"] = clock() - t1

        # ---- residual diffusion -------------------------------------------------------------
        t2 = clock()
        h_diff, key = self._diffuse(z, t, force, record, key)
        resid = h_diff[: B * 4096].reshape(B, 4096, CVAE)
        tokens = h_soft.reshape(B, 4096, CVAE) + resid
        f_hat = f_hat + tokens.reshape(B, 64, 64, CVAE)
        sync(f_hat)
        T["diffusion"] = clock() - t2

        # ---- decode -------------------------------------------------------------------------
        t3 = clock()
        img = vae.decode(f_hat.astype(DTYPES[opt.vae_dtype]))
        img = ((img.astype(mx.float32) + 1) * 0.5)
        if record is not None:
            record["fhat_final"] = f_hat
            record["image"] = img
        u8 = (mx.clip(img[0], 0, 1) * 255).astype(mx.uint8)
        mx.eval(u8)
        T["decode"] = clock() - t3
        T["total"] = clock() - t_start
        return np.array(u8), T

    def _trim_context(self, states, mask, pos):
        """Keep real tokens + K evenly spaced pad tokens (always incl. the last pad, which scale 0 samples from).
        Returns trimmed states/pos, the head condition (full-300 max if requested) and the context key bias."""
        opt, m, dt = self.opt, self.hart, DTYPES[self.opt.dtype]
        msk = np.array(mask[0]).astype(bool)
        real, pads = np.where(msk)[0], np.where(~msk)[0]
        K = min(opt.pad_keep, len(pads))
        keep_p = np.unique(pads[np.linspace(len(pads) - 1, 0, K).round().astype(int)]) if K > 0 else np.array([], int)
        keep = np.sort(np.concatenate([real, keep_p])).astype(np.int32)
        cond_head = None
        if opt.head_full_max:
            full = m.context_embed(m.context_norm(mx.concatenate([states, mx.zeros_like(states)], axis=0).astype(dt)))
            cond_head = mx.max(full, axis=1, keepdims=True)
        kb = None
        if opt.pad_bias:
            L = len(keep)
            bc = np.zeros(L, np.float32)
            if len(keep_p):
                bc[np.isin(keep, keep_p)] = np.log(len(pads) / len(keep_p))
            bu = np.full(L, np.log(CTX / L), np.float32)  # 300 identical unconditional tokens -> L copies
            kb = mx.array(np.stack([bc, bu]))
        idx = mx.array(keep)
        return states[:, idx], pos[:, idx], cond_head, kb

    def _run_blocks(self, si, x, cos, sin, caches):
        if (self.opt.sparse_attn_from and si >= self.opt.sparse_first + self.opt.sparse_local - 1
                and PATCH_NUMS[si] >= self.opt.sparse_attn_from):
            n_ctx = caches[0].offset - sum(p * p for p in PATCH_NUMS[1:si]) if caches[0].k is not None else 0
            return self._blocks(x, cos, sin, caches, self._sparse_index(si, n_ctx))
        if not self.opt.compile or M.ATTN_KBIAS[0] is not None:
            return self._blocks(x, cos, sin, caches)
        # compile one function per scale shape; KV-cache tensors are passed in/out explicitly
        fn = self._compiled.get(si)
        if fn is None:
            blocks = self.hart.blocks

            def step(x, cos, sin, *kv):
                outs = []
                for i, b in enumerate(blocks):
                    c = _ArgCache(kv[2 * i], kv[2 * i + 1])
                    x = b(x, cos, sin, c)
                    outs += [c.k, c.v]
                return (x, *outs)

            fn = self._compiled[si] = mx.compile(step)
        kv = []
        for c in caches:
            kv += [c.k if c.k is not None else mx.zeros((x.shape[0], 24, 0, 64), x.dtype),
                   c.v if c.v is not None else mx.zeros((x.shape[0], 24, 0, 64), x.dtype)]
        out = fn(x, cos, sin, *kv)
        for i, c in enumerate(caches):
            c.k, c.v = out[1 + 2 * i], out[2 + 2 * i]
            c.offset = c.k.shape[2]
        return out[0]

    def _sample(self, logits, k, si, ratio, force, record, key, E):
        """top-k multinomial sample + (more_smooth) Gumbel-softmax soft embedding, as upstream."""
        opt = self.opt
        if record is not None:
            record[f"logits_{k}"] = logits
        top_k = 600 if si < 7 else 300
        masked = self._topk_mask(logits, top_k)
        key, k1, k2 = mx.random.split(key, 3)
        if force is not None:
            idx = mx.array(np.asarray(force[f"idx_{k}"]).astype(np.int32))
        else:
            idx = mx.random.categorical(masked, key=k1)
        if record is not None:
            record[f"idx_{k}"] = idx
        if opt.more_smooth:
            tau = max(0.27 * (1 - ratio * 0.95), 0.005)
            g = mx.array(force[f"gumbel_{k}"]) if force is not None else mx.random.gumbel(masked.shape, key=k2)
            y = mx.softmax((masked * (1 + ratio) + g) / tau, axis=-1)
            h = y @ E
        else:
            h = E[idx]
        return h, idx, key

    def _diffuse(self, z, cfg, force, record, key, steps=8):
        net, S = self.hart.diff, self.sched
        dt = DTYPES[self.opt.dtype]
        N = z.shape[0]
        c = net.cond_embed(z.astype(dt))
        key, k0 = mx.random.split(key)
        noise = mx.array(force["diff_noise_0"]) if force is not None else mx.random.normal((N // 2, CVAE), key=k0)
        x = mx.concatenate([noise, noise], axis=0).astype(mx.float32)
        if record is not None:
            record["diff_z"] = z
        for j, i in enumerate(reversed(range(steps))):
            tt = mx.full((N,), int(S["tmap"][i]), dtype=mx.int32)
            # IDDPM's learned-variance interpolation can extrapolate (model value outside [-1, 1]) to a noise scale of
            # ~1e7 on rare tokens; fp32 absorbs this (the last step clips x0 to [-1, 1]), but casting x to fp16 would
            # overflow (in the cast or in input_proj) to inf -> NaN -> an all-black image after VAE decoding. Clamp only
            # the MLP input (the update below keeps the fp32 x, as upstream); bit-identical whenever |x| <= 1e3
            # (typical |x| < 10).
            xin = mx.clip(x, -1e3, 1e3) if dt == mx.float16 else x
            out = net.forward_with_cfg(xin.astype(dt), tt, c, cfg).astype(mx.float32)
            eps, var = out[:, :CVAE], out[:, CVAE:]
            frac = (var + 1) / 2
            log_var = frac * S["log_var_max"][i] + (1 - frac) * S["log_var_min"][i]
            x0 = mx.clip(S["sqrt_recip_ac"][i] * x - S["sqrt_recipm1_ac"][i] * eps, -1, 1)
            mean = S["coef1"][i] * x0 + S["coef2"][i] * x
            key, kn = mx.random.split(key)
            n = mx.array(force[f"diff_noise_{j + 1}"]) if force is not None else mx.random.normal(x.shape, key=kn)
            x = mean + (1.0 if i != 0 else 0.0) * mx.exp(0.5 * log_var) * n
        out = x * 0.6  # vae_scale
        if record is not None:
            record["diff_out"] = out
        return out, key


class JITDequantLinear(nn.Module):
    """Quantized linear that switches kernels by row count: the quantized GEMM for small (bandwidth-bound) matmuls,
    and a just-in-time dequantized fp16 weight + dense GEMM for large (compute-bound) ones. Same numerics as the
    quantized layer (identical dequantized weights); only the kernel choice differs."""

    def __init__(self, q, rows):
        super().__init__()
        self.q, self.rows = q, rows

    def __call__(self, x):
        n = 1
        for d in x.shape[:-1]:
            n *= d
        if n < self.rows:
            return self.q(x)
        q = self.q
        w = mx.dequantize(q.weight, q.scales, q.biases, group_size=q.group_size, bits=q.bits).astype(x.dtype)
        y = x @ w.T
        if "bias" in q:
            y = y + q.bias.astype(x.dtype)
        return y


class _ArgCache:
    """Concat KV cache over explicit arrays (used inside mx.compile)."""

    def __init__(self, k, v):
        self.k, self.v = k, v

    def update(self, k, v):
        self.k = mx.concatenate([self.k, k], axis=2)
        self.v = mx.concatenate([self.v, v], axis=2)
        return self.k, self.v
