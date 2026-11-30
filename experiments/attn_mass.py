"""Where does HART's attention mass go? Softmax mass per KEY stage for queries of a given scale, per layer.

Runs the fp16 MLX pipeline strictly teacher-forced on reference dumps (so inputs are upstream's) and, at the
chosen scale, recomputes softmax(q k^T * scale) explicitly for a random subset of queries in every layer,
summing probability mass over the key stages (stage 0 = 300 text tokens, stage i = scale i's tokens).

  .venv/bin/python -m experiments.attn_mass --scale 13 --out results/v2/attn_mass_s13.json
"""
import argparse
import glob
import json
import os

import mlx.core as mx
import numpy as np

from mlx_hart import model as M
from mlx_hart.model import CTX, PATCH_NUMS
from mlx_hart.pipeline import Options, Pipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=int, default=13)
    ap.add_argument("--n_queries", type=int, default=512)
    ap.add_argument("--ref", default="results/dumps/cpu_fp32")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    starts = [0, CTX]
    for p in PATCH_NUMS[1:]:
        starts.append(starts[-1] + p * p)
    n_stages = a.scale + 1
    pipe = Pipeline(Options(dtype="float16", text_dtype="float16", vae_dtype="float16"), load_text=False)
    orig = M.Attention.__call__
    acc = {}  # layer -> (stage mass sum over prompts, count)
    state = {"layer": 0, "active": False}
    rng = np.random.default_rng(0)

    def patched(self, x, cos, sin, cache, kv_index=None):
        out = orig(self, x, cos, sin, cache, kv_index)
        if state["active"]:
            B, L, _ = x.shape
            bias = mx.concatenate([self.q_bias, mx.zeros_like(self.q_bias), self.v_bias]).astype(x.dtype)
            qkv = (self.qkv_proj(x) + bias).reshape(B, L, 3, M.H, M.HD).transpose(2, 0, 3, 1, 4)
            q = qkv[0]
            c = cos[:, None].astype(x.dtype)
            s = sin[:, None].astype(x.dtype)
            q = q * c + M.rotate_half(q) * s
            sel = mx.array(np.sort(rng.choice(L, min(a.n_queries, L), replace=False)).astype(np.int32))
            q = mx.take(q[:1], sel, axis=2).astype(mx.float32)  # conditional branch only
            k = cache.k[:1].astype(mx.float32)
            p = mx.softmax((q @ k.transpose(0, 1, 3, 2)) * M.ATTN_SCALE, axis=-1)  # (1, H, nq, Lk)
            mass = np.array(p.mean(axis=(0, 1, 2)))
            per = np.array([mass[starts[i]:starts[i + 1]].sum() for i in range(n_stages)])
            li = state["layer"] % 24
            sm, cnt = acc.get(li, (np.zeros(n_stages), 0))
            acc[li] = (sm + per, cnt + 1)
            state["layer"] += 1
        return out

    M.Attention.__call__ = patched
    # activate only during the target scale: wrap _run_blocks
    orig_run = pipe._run_blocks

    def run_blocks(si, x, cos, sin, caches):
        state["active"] = si == a.scale
        state["layer"] = 0
        try:
            return orig_run(si, x, cos, sin, caches)
        finally:
            state["active"] = False

    pipe._run_blocks = run_blocks
    for path in sorted(glob.glob(os.path.join(a.ref, "*.npz"))):
        ref = dict(np.load(path))
        ctx = (mx.array(ref["ctx_states"]), mx.array(ref["ctx_mask"].astype(bool)), mx.array(ref["ctx_pos"]))
        pipe.generate(ctx=ctx, force=ref, seed=0, strict=True, timers=False)
    M.Attention.__call__ = orig
    per_layer = {li: (sm / cnt).tolist() for li, (sm, cnt) in sorted(acc.items())}
    mean = np.mean([v for v in per_layer.values()], axis=0)
    tokens = [starts[i + 1] - starts[i] for i in range(n_stages)]
    out = {"scale": a.scale, "patch": PATCH_NUMS[a.scale], "stage_tokens": tokens, "mean_mass": mean.tolist(),
           "per_layer": per_layer}
    json.dump(out, open(a.out, "w"), indent=1)
    print("stage (pn):  " + " ".join(f"{('txt' if i == 0 else PATCH_NUMS[i]):>6}" for i in range(n_stages)))
    print("tokens:      " + " ".join(f"{t:6d}" for t in tokens))
    print("mass (mean): " + " ".join(f"{m:6.3f}" for m in mean))
    print("mass/token x1e4: " + " ".join(f"{1e4 * m / t:6.2f}" for m, t in zip(mean, tokens)))
    mn = np.min([v for v in per_layer.values()], axis=0)
    mxv = np.max([v for v in per_layer.values()], axis=0)
    print("min over layers: " + " ".join(f"{m:6.3f}" for m in mn))
    print("max over layers: " + " ".join(f"{m:6.3f}" for m in mxv))


if __name__ == "__main__":
    main()
