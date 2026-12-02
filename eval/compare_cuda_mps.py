# Compare original HART on CUDA with the MPS port, stage by stage.
#
# On the NVIDIA GPU, in the original HART repo:
#   python compare_cuda_mps.py --mode record --model_path <hart-0.7b-1024px/llm> --text_model_path <Qwen2-VL-1.5B-Instruct>
# On the Mac, in the ported repo, with the recorded hart_cuda_reference.pt:
#   python compare_cuda_mps.py --mode replay --model_path <hart-0.7b-1024px/llm> --text_model_path <Qwen2-VL-1.5B-Instruct>
#
# In replay mode the port is given the CUDA run's text embeddings, sampled tokens,
# diffusion-head inputs and diffusion noise, so each stage can be compared directly.

import argparse
import math
import os
import sys

sys.path.insert(0, os.getcwd())

import torch
from transformers import AutoModel, AutoTokenizer

import hart.modules.models.transformer.hart_transformer_t2i as t2i
from hart.modules.diffusion.diffloss import DiffLoss
from hart.modules.models.autoencoder.hart_autoencoder import HARTAutoEncoder
from hart.modules.models.transformer import HARTForT2I  # noqa: F401
from hart.utils import encode_prompts, llm_system_prompt

PROMPTS = [
    "A red fox sitting in a field of wildflowers at sunrise",
    "An astronaut riding a horse on the moon, oil painting by Van Gogh.",
]

replay = False
rec = {}  # recorded by this run
ref = {}  # recorded by the CUDA run (replay only)

orig_sample = t2i.sample_with_top_k_top_p_
orig_diff_sample = DiffLoss.sample
orig_fhat_to_img = HARTAutoEncoder.fhat_to_img
orig_randn = torch.randn
orig_randn_like = torch.randn_like


# token sampling: record the logits, use the CUDA tokens when replaying
def sample(logits, *args, **kwargs):
    rec["logits"].append(logits.half().cpu())
    if replay:
        idx = ref["tokens"][len(rec["tokens"])].to(logits.device)
    else:
        idx = orig_sample(logits, *args, **kwargs)
    rec["tokens"].append(idx.cpu())
    return idx


# diffusion noise: record it, use the CUDA noise when replaying
def noise(new_noise, device):
    x = ref["diff_noise"][len(rec["diff_noise"])].to(device) if replay else new_noise()
    rec["diff_noise"].append(x.cpu())
    return x


def randn(*args, **kwargs):
    return noise(lambda: orig_randn(*args, **kwargs), kwargs.get("device"))


def randn_like(x, *args, **kwargs):
    return noise(lambda: orig_randn_like(x, *args, **kwargs), x.device)


# diffusion head: record its input and output, use the CUDA input when replaying
def diff_sample(self, z, *args, **kwargs):
    rec["diff_in"].append(z.float().cpu())
    if replay:
        z = ref["diff_in"][len(rec["diff_in"]) - 1].to(z.device, z.dtype)
    torch.randn, torch.randn_like = randn, randn_like
    try:
        out = orig_diff_sample(self, z, *args, **kwargs)
    finally:
        torch.randn, torch.randn_like = orig_randn, orig_randn_like
    rec["diff_out"].append(out.float().cpu())
    return out


# VAE decoder: record the final latent
def fhat_to_img(self, f_hat):
    rec["f_hat"] = f_hat.float().cpu()
    return orig_fhat_to_img(self, f_hat)


t2i.sample_with_top_k_top_p_ = sample
DiffLoss.sample = diff_sample
HARTAutoEncoder.fhat_to_img = fhat_to_img


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def main(args):
    global replay, rec, ref
    replay = args.mode == "replay"
    device = torch.device("cuda" if torch.cuda.is_available() else "mps")

    model = AutoModel.from_pretrained(args.model_path)
    model.load_state_dict(torch.load(os.path.join(args.model_path, "ema_model.bin"), map_location="cpu"))
    model = model.to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.text_model_path)
    if device.type == "mps":
        from hart.utils import load_text_model

        text_model = load_text_model(args.text_model_path, device)
    else:

        # The CUDA recording command also runs against an unmodified upstream HART checkout.
        text_model = AutoModel.from_pretrained(args.text_model_path).to(device).eval()

    cuda_run = torch.load(args.ref, map_location="cpu") if replay else None
    prompts = cuda_run["prompts"] if replay else PROMPTS
    results = {"prompts": prompts, "per_prompt": []}
    agree, total = 0, 0

    for i, prompt in enumerate(prompts):
        rec = {"logits": [], "tokens": [], "diff_in": [], "diff_noise": [], "diff_out": []}
        ref = cuda_run["per_prompt"][i] if replay else {}

        with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16):
            _, mask, pos, context = encode_prompts([prompt], text_model, tokenizer, 300, llm_system_prompt, True)
            rec["context"] = context.float().cpu()
            if replay:
                context = ref["context"].to(device, context.dtype)
                mask, pos = ref["context_mask"].to(device), ref["context_pos"].to(device)
            rec["context_mask"], rec["context_pos"] = mask.cpu(), pos.cpu()
            img = model.autoregressive_infer_cfg(
                B=1, label_B=context, cfg=4.5, g_seed=1, more_smooth=False,
                context_position_ids=pos, context_mask=mask,
            )
        rec["image"] = img.float().cpu()
        results["per_prompt"].append(rec)

        if replay:
            m = ref["context_mask"].bool()
            mse = ((rec["image"] - ref["image"]) ** 2).mean().item()
            logit_err = max(rel(a, b) for a, b in zip(rec["logits"], ref["logits"]))
            for a, b in zip(rec["logits"], ref["logits"]):
                agree += (a.float().argmax(-1) == b.float().argmax(-1)).sum().item()
                total += a.shape[1]
            print(f"prompt {i}: {prompt}")
            print(f"  text encoder:  prompt tokens {rel(rec['context'][m], ref['context'][m]):.2e}, all positions {rel(rec['context'], ref['context']):.2e}")
            print(f"  logits:        {logit_err:.2e} (worst scale)")
            print(f"  diffusion out: {max(rel(a, b) for a, b in zip(rec['diff_out'], ref['diff_out'])):.2e}")
            print(f"  final latent:  {rel(rec['f_hat'], ref['f_hat']):.2e}")
            print(f"  image PSNR:    {10 * math.log10(1 / mse) if mse > 0 else float('inf'):.1f} dB")

    if replay:
        print(f"top-1 agreement: {100 * agree / total:.1f}% of {total} tokens")
    else:
        torch.save(results, args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["record", "replay"], required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--text_model_path", required=True)
    parser.add_argument("--out", default="hart_cuda_reference.pt")
    parser.add_argument("--ref", default="hart_cuda_reference.pt")
    main(parser.parse_args())
