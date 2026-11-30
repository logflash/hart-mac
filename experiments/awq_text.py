"""AWQ vs round-to-nearest (RTN) 4-bit quantization of the Qwen2 text encoder (mlx-lm's AWQ implementation).

Calibration: HART-shaped inputs (system prompt + MJHQ prompt padded to 300 tokens) from MJHQ prompts disjoint from
the validation and quality sets (subset offset 200, 8 per category = 80 sequences).
Evaluation on the 4 upstream reference prompts:
  (a) text-state fidelity vs the fp32 encoder: per-position cosine on real and padding tokens;
  (b) effect on HART: strict teacher-forced per-scale KL vs the upstream reference when the generator (fp32) is
      conditioned on the quantized encoder's states instead of the reference states.
Variants: fp16 (upstream CUDA precision), RTN-W4 (nn.quantize, group 64), AWQ-W4 (group 64).

  .venv/bin/python -m experiments.awq_text --out results/v2/awq_text.json
"""
import argparse
import copy
import glob
import json
import os

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from eval.prompts import subset
from mlx_hart.model import CTX
from mlx_hart.pipeline import Options, Pipeline, TextEncoder
from mlx_hart.validate import logit_stats, npf


def calib_tokens(te, n_per_cat=8):
    seqs = []
    for p in subset(n_per_cat, seed=0, offset=200):
        ids, _, _ = te.tokenize(p["prompt"])
        seqs.append(np.concatenate([np.array(te.sys_ids), ids]))
    return mx.array(np.stack(seqs).astype(np.int32))


def awq(te, bits=4, group=64):
    from mlx_lm.quant.awq import AWQ_MODEL_CONFIGS, awq_quantize
    cfg = AWQ_MODEL_CONFIGS["qwen2"]
    awq_quantize(te.model, calib_tokens(te), cfg, group_size=group, bits=bits, embed_group_size=group, embed_bits=bits)
    return te


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    refs = [dict(np.load(p)) for p in sorted(glob.glob("results/dumps/cpu_fp32/*.npz"))]
    from eval.prompts import validation_set
    prompts = [validation_set()[i]["prompt"] for i in range(len(refs))]
    base = TextEncoder(mx.float32)
    fp32 = [np.array(base(p)[0][0]) for p in prompts]
    variants = {"fp16": lambda: TextEncoder(mx.float16),
                "rtn_w4": lambda: TextEncoder(mx.float16, quant_bits=4),
                "awq_w4": lambda: awq(TextEncoder(mx.float16))}
    pipe = Pipeline(Options(dtype="float32", text_dtype="float32", vae_dtype="float32"), load_text=False)
    out = {}
    for name, make in variants.items():
        te = make()
        mx.eval(te.model.parameters())
        cos_real, cos_pad, kls, top1 = [], [], [], []
        for p, ref, f in zip(prompts, refs, fp32):
            s, m, pos = te(p)
            s = np.array(s[0].astype(mx.float32))
            msk = ref["ctx_mask"][0].astype(bool)
            c = (s * f).sum(-1) / (np.linalg.norm(s, axis=-1) * np.linalg.norm(f, axis=-1))
            cos_real.append(float(c[msk].min()))
            cos_pad.append(float(c[~msk].mean()))
            rec = {}
            pipe.generate(ctx=(mx.array(s[None]), m, pos), force=ref, record=rec, seed=0, strict=True, timers=False)
            ls = [logit_stats(npf(rec[f"logits_{k}"]), ref[f"logits_{k}"]) for k in range(14)]
            kls.append([l["kl"] for l in ls])
            top1.append(min(l["top1"] for l in ls))
        kl = np.array(kls)
        out[name] = {"cos_real_min": min(cos_real), "cos_pad_mean": float(np.mean(cos_pad)),
                     "kl_max": float(kl.max()), "kl_mean_per_scale": kl.mean(0).tolist(), "top1_min": min(top1)}
        print(name, json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in out[name].items()
                                if k != "kl_mean_per_scale"}), flush=True)
        del te
        mx.clear_cache()
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
