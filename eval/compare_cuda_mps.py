"""Stage-by-stage comparison of HART on CUDA (original) vs MPS (port).

1) On an NVIDIA GPU, inside the ORIGINAL HART repo and environment:
     python compare_cuda_mps.py --mode record --out hart_cuda_reference.pt \
         --model_path <.../hart-0.7b-1024px/llm> --text_model_path <.../Qwen2-VL-1.5B-Instruct>
2) Copy hart_cuda_reference.pt to the Mac. Inside the PORTED repo:
     python compare_cuda_mps.py --mode replay --ref hart_cuda_reference.pt \
         --model_path models/hart-0.7b-1024px/llm --text_model_path models/Qwen2-VL-1.5B-Instruct

Record mode saves, per prompt: text-encoder output, the logits and sampled tokens of every
scale, every random draw of the diffusion head and its output, the final latent and the image.
Replay mode re-runs the port but feeds it the recorded prompt embeddings, tokens and noise, so
every stage gets identical inputs, then prints the differences per stage.

Works with the original HART code (Python >= 3.8) and the port. No source files are modified;
three internal functions are wrapped while the script runs.
"""

import argparse
import math
import os
import sys

sys.path.insert(0, os.getcwd())  # use the HART repo in the current folder

import torch
from transformers import AutoModel, AutoTokenizer

import hart.modules.models.transformer.hart_transformer_t2i as t2i
from hart.modules.diffusion.diffloss import DiffLoss
from hart.modules.models.transformer import HARTForT2I  # noqa: F401 (registers AutoModel)
from hart.utils import encode_prompts, llm_system_prompt

PROMPTS = [
    "A red fox sitting in a field of wildflowers at sunrise",
    "An astronaut riding a horse on the moon, oil painting by Van Gogh.",
]


class Recorder:
    """Holds what is recorded (record mode) or replayed (replay mode) for one prompt."""

    def __init__(self, mode, ref=None):
        self.mode = mode
        self.ref = ref
        self.data = {"logits": [], "tokens": [], "diff_in": [], "diff_noise": [], "diff_out": []}
        self.tok_i = 0
        self.noise_i = 0
        self.diff_i = 0


STATE = {"rec": None}


# ---------------------------------------------------------------- wrapped functions
_orig_sample = t2i.sample_with_top_k_top_p_


def wrapped_sample(logits_BlV, *args, **kwargs):
    rec = STATE["rec"]
    rec.data["logits"].append(logits_BlV.detach().to("cpu", torch.float16).clone())
    if rec.mode == "record":
        idx = _orig_sample(logits_BlV, *args, **kwargs)
        rec.data["tokens"].append(idx.detach().cpu())
        return idx
    idx = rec.ref["tokens"][rec.tok_i]  # replay: use the CUDA run's token choice
    rec.tok_i += 1
    rec.data["tokens"].append(idx)
    return idx.to(logits_BlV.device)


_orig_diff_sample = DiffLoss.sample
_orig_randn = torch.randn
_orig_randn_like = torch.randn_like


def _noise(real_fn, *args, **kwargs):
    rec = STATE["rec"]
    if rec.mode == "record":
        out = real_fn(*args, **kwargs)
        rec.data["diff_noise"].append(out.detach().cpu())
        return out
    ref = rec.ref["diff_noise"][rec.noise_i]
    rec.noise_i += 1
    like = args[0] if (real_fn is _orig_randn_like and args) else None
    device = like.device if like is not None else kwargs.get("device", None)
    dtype = like.dtype if like is not None else kwargs.get("dtype", ref.dtype)
    out = ref.to(dtype=dtype)
    if device is not None:
        out = out.to(device)
    rec.data["diff_noise"].append(ref)
    return out


def wrapped_diff_sample(self, z, *args, **kwargs):
    rec = STATE["rec"]
    rec.data["diff_in"].append(z.detach().to("cpu", torch.float32))
    torch.randn = lambda *a, **k: _noise(_orig_randn, *a, **k)
    torch.randn_like = lambda *a, **k: _noise(_orig_randn_like, *a, **k)
    try:
        if rec.mode == "replay":
            z = rec.ref["diff_in"][rec.diff_i].to(z.device, z.dtype)  # same condition as CUDA
            rec.diff_i += 1
        out = _orig_diff_sample(self, z, *args, **kwargs)
    finally:
        torch.randn, torch.randn_like = _orig_randn, _orig_randn_like
    rec.data["diff_out"].append(out.detach().to("cpu", torch.float32))
    return out


t2i.sample_with_top_k_top_p_ = wrapped_sample
DiffLoss.sample = wrapped_diff_sample


# ---------------------------------------------------------------- helpers
def rel(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-12)).item()


def maxabs(a, b):
    return (a.float() - b.float()).abs().max().item()


def psnr(img_a, img_b):  # images in [0, 1]
    mse = ((img_a.float() - img_b.float()) ** 2).mean().item()
    return float("inf") if mse == 0 else 10 * math.log10(1.0 / mse)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["record", "replay"], required=True)
    p.add_argument("--model_path", required=True)
    p.add_argument("--text_model_path", required=True)
    p.add_argument("--out", default="hart_cuda_reference.pt")
    p.add_argument("--ref", default="hart_cuda_reference.pt")
    p.add_argument("--cfg", type=float, default=4.5)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--own_context", action="store_true",
                   help="replay: use this run's own text-encoder output instead of the recorded one")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "mps")
    print("device:", device, "| torch", torch.__version__)

    model = AutoModel.from_pretrained(args.model_path)
    model.load_state_dict(
        torch.load(os.path.join(args.model_path, "ema_model.bin"), map_location="cpu")
    )
    model = model.to(device).eval()
    tok = AutoTokenizer.from_pretrained(args.text_model_path)
    text_model = AutoModel.from_pretrained(args.text_model_path).to(device).eval()

    vae = model.vae_proxy[0]
    orig_fhat_to_img = vae.fhat_to_img

    def wrapped_fhat_to_img(f_hat):
        STATE["rec"].data["f_hat"] = f_hat.detach().to("cpu", torch.float32)
        return orig_fhat_to_img(f_hat)

    vae.fhat_to_img = wrapped_fhat_to_img

    ref_all = torch.load(args.ref, map_location="cpu") if args.mode == "replay" else None
    prompts = ref_all["prompts"] if ref_all else PROMPTS
    results = {"prompts": prompts, "per_prompt": [],
               "env": {"device": str(device), "torch": str(torch.__version__)}}

    for i, prompt in enumerate(prompts):
        ref = ref_all["per_prompt"][i] if ref_all else None
        rec = Recorder(args.mode, ref)
        STATE["rec"] = rec
        with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16):
            _, mask, pos, ctx = encode_prompts(
                [prompt], text_model, tok, 300, llm_system_prompt, True
            )
            rec.data["context"] = ctx.detach().to("cpu", torch.float32)
            if args.mode == "replay" and not args.own_context:  # feed the CUDA run's text embedding forward
                ctx = ref["context"].to(device, ctx.dtype)
                mask, pos = ref["context_mask"].to(device), ref["context_pos"].to(device)
            rec.data["context_mask"], rec.data["context_pos"] = mask.cpu(), pos.cpu()
            img = model.autoregressive_infer_cfg(
                B=1, label_B=ctx, cfg=args.cfg, g_seed=args.seed, more_smooth=False,
                context_position_ids=pos, context_mask=mask,
            )
        rec.data["image"] = img.detach().to("cpu", torch.float32)
        results["per_prompt"].append(rec.data)

        if args.mode == "replay":
            d = rec.data
            print(f"\n=== prompt {i}: {prompt!r}")
            print(f"  text encoder   rel.err {rel(d['context'], ref['context']):.2e}   max {maxabs(d['context'], ref['context']):.2e}")
            for s, (lm, lc) in enumerate(zip(d["logits"], ref["logits"])):
                top1 = (lm.float().argmax(-1) == lc.float().argmax(-1)).float().mean().item()
                print(f"  scale {s:2d} logits rel.err {rel(lm, lc):.2e}   top-1 agree {100 * top1:6.2f}%   tokens {lm.shape[1]}")
            for k, (a, b) in enumerate(zip(d["diff_out"], ref["diff_out"])):
                print(f"  diffusion out  rel.err {rel(a, b):.2e}   ({len(d['diff_noise'])} noise draws replayed)")
            print(f"  final latent   rel.err {rel(d['f_hat'], ref['f_hat']):.2e}")
            print(f"  image          PSNR {psnr(d['image'], ref['image']):.1f} dB   max abs {maxabs(d['image'], ref['image']):.3f}")

    if args.mode == "record":
        torch.save(results, args.out)
        print("saved", args.out, f"({os.path.getsize(args.out) / 2**20:.0f} MB)")


if __name__ == "__main__":
    main()
