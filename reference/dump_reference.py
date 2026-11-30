"""Run upstream HART (unmodified code, runtime shims only) and dump every intermediate.

Usage:
  .venv-ref/bin/python reference/dump_reference.py --device cpu --n 4 --out results/dumps/cpu_fp32

What is recorded per prompt (npz):
  ctx_tokens, ctx_mask, ctx_pos, ctx_states           text-encoder inputs and output (all 300 positions)
  logits_{k}, idx_{k}, gumbel_{k}, topk_{k}           per sampling call k = 0..13 (13 = final scale)
  fhat_{si}, next_{si}                                 f_hat and next-scale input after scale si (0..12)
  diff_z, diff_cfg, diff_noise_{j}, diff_out           residual diffusion conditions, noises, output
  fhat_final, image                                    final latent and decoded image in [0, 1]
The global torch / numpy RNGs and the model's sampling generator are all seeded with the prompt seed
(upstream sample.py seeds none of them).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from reference import upstream_shim  # noqa: E402

CKPT = os.path.join(os.path.dirname(__file__), "..", "checkpoints")


def load_models(device):
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    import hart.modules.models.transformer  # noqa: F401  (registers the AutoConfig)
    from hart.modules.models.transformer.hart_transformer_t2i import HARTForT2I

    llm = os.path.abspath(os.path.join(CKPT, "hart-0.7b-1024px", "llm"))
    cfg = AutoConfig.from_pretrained(llm)
    cfg._name_or_path = llm  # vae_path is derived from this
    t0 = time.time()
    model = HARTForT2I(cfg)
    sd = torch.load(os.path.join(llm, "ema_model.bin"), map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(sd, strict=True), None
    del sd
    model = model.to(device).eval()
    tok = AutoTokenizer.from_pretrained(os.path.join(CKPT, "Qwen2-VL-1.5B-Instruct"))
    text = AutoModel.from_pretrained(os.path.join(CKPT, "Qwen2-VL-1.5B-Instruct")).to(device).eval()
    print(f"loaded in {time.time() - t0:.1f}s; text dtype {next(text.parameters()).dtype}", flush=True)
    return model, tok, text


class Recorder:
    def __init__(self):
        self.d = {}
        self.k = 0  # sampling call index
        self.si = 0

    def put(self, name, t):
        # .clone(): .numpy() shares memory, and upstream mutates logits (masked_fill_) and
        # f_hat (add_) in place after we record them.
        self.d[name] = t.detach().clone().float().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)


def instrument(model, rec: Recorder):
    import hart.modules.models.transformer.hart_transformer_t2i as T

    orig_sample = T.sample_with_top_k_top_p_

    def sample_rec(logits_BlV, top_k=0, top_p=0.0, rng=None, num_samples=1):
        rec.put(f"logits_{rec.k}", logits_BlV)
        rec.put(f"topk_{rec.k}", np.int64(top_k))
        idx = orig_sample(logits_BlV, top_k=top_k, top_p=top_p, rng=rng, num_samples=num_samples)
        rec.put(f"idx_{rec.k}", idx[:, :, 0].to(torch.int64))
        return idx

    def gumbel_rec(logits, tau=1, hard=False, eps=1e-10, dim=-1, rng=None):
        # identical to upstream gumbel_softmax_with_rng(hard=False, rng given), noise recorded
        assert rng is not None and not hard
        g = -torch.empty_like(logits, memory_format=torch.legacy_contiguous_format).exponential_(generator=rng).log()
        rec.put(f"gumbel_{rec.k}", g)
        rec.put(f"tau_{rec.k}", np.float64(tau))
        rec.k += 1
        return ((logits + g) / tau).softmax(dim)

    T.sample_with_top_k_top_p_ = sample_rec
    T.gumbel_softmax_with_rng = gumbel_rec

    quant = model.vae_quant_proxy[0]
    orig_next = quant.get_next_autoregressive_input

    def next_rec(si, SN, f_hat, h_BChw, patch_nums=None):
        f_hat, nxt = orig_next(si, SN, f_hat, h_BChw, patch_nums=patch_nums)
        rec.put(f"fhat_{si}", f_hat)
        rec.put(f"next_{si}", nxt)
        return f_hat, nxt

    quant.get_next_autoregressive_input = next_rec

    orig_diff = model.diffloss.sample

    def diff_rec(z, temperature=1.0, cfg=1.5, sampler=None):
        rec.put("diff_z", z)
        rec.put("diff_cfg", np.float64(cfg))
        noises = []
        rn, rnl = torch.randn, torch.randn_like

        def rr(*a, **k):
            t = rn(*a, **k)
            noises.append(t.clone())
            return t

        def rrl(x, *a, **k):
            t = rnl(x, *a, **k)
            noises.append(t.clone())
            return t

        torch.randn, torch.randn_like = rr, rrl
        try:
            out = orig_diff(z, temperature=temperature, cfg=cfg, sampler=sampler)
        finally:
            torch.randn, torch.randn_like = rn, rnl
        for j, n in enumerate(noises):
            rec.put(f"diff_noise_{j}", n)
        rec.put("diff_out", out)
        return out

    model.diffloss.sample = diff_rec

    vae = model.vae_proxy[0]
    orig_dec = vae.fhat_to_img

    def dec_rec(f_hat):
        rec.put("fhat_final", f_hat)
        img = orig_dec(f_hat)
        return img

    vae.fhat_to_img = dec_rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--out", default="results/dumps/cpu_fp32")
    ap.add_argument("--cfg", type=float, default=4.5)
    ap.add_argument("--fastvar", action="store_true", help="install reference/mps_opts FastVAR patch")
    a = ap.parse_args()

    dev = upstream_shim.install(a.device)
    torch.set_grad_enabled(False)
    from hart.utils import encode_prompts, llm_system_prompt

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "eval"))
    from prompts import validation_set

    model, tok, text = load_models(dev)
    if a.fastvar:
        from reference import mps_opts
        mps_opts.install(model, fastvar=True)
    os.makedirs(a.out, exist_ok=True)
    prompts = validation_set()[: a.n]
    log = []
    for p in prompts:
        rec = Recorder()
        instrument(model, rec)
        torch.manual_seed(p["seed"])
        np.random.seed(p["seed"])
        t0 = time.time()
        with torch.inference_mode():
            tokens, mask, pos, ctx = encode_prompts(
                [p["prompt"]], text, tok, 300, llm_system_prompt, True
            )
            t1 = time.time()
            img = model.autoregressive_infer_cfg(
                B=1, label_B=ctx, cfg=a.cfg, g_seed=p["seed"], more_smooth=True,
                context_position_ids=pos, context_mask=mask,
            )
        t2 = time.time()
        rec.put("ctx_tokens", tokens.to(torch.int64))
        rec.put("ctx_mask", mask.to(torch.int64))
        rec.put("ctx_pos", pos.to(torch.int64))
        rec.put("ctx_states", ctx)
        rec.put("image", img)
        np.savez(os.path.join(a.out, f"{p['seed']:03d}.npz"), **rec.d)
        from PIL import Image

        Image.fromarray((img[0].permute(1, 2, 0).float().cpu().numpy() * 255).astype(np.uint8)).save(
            os.path.join(a.out, f"{p['seed']:03d}.png"))
        log.append({**p, "t_text": t1 - t0, "t_gen": t2 - t1, "n_sample_calls": rec.k})
        print(json.dumps(log[-1]), flush=True)
    with open(os.path.join(a.out, "manifest.json"), "w") as f:
        json.dump({"device": a.device, "torch": torch.__version__, "runs": log}, f, indent=1)


if __name__ == "__main__":
    main()
