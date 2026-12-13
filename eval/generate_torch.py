"""Generate the MJHQ quality subset with *upstream PyTorch* HART (shimmed) on MPS, for a distribution-level
comparison with the MLX port (same prompts and seed numbers; the RNG streams necessarily differ).

  .venv-ref/bin/python -m eval.generate_torch --per_category 15
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from reference import upstream_shim  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_category", type=int, default=15)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--fastvar", action="store_true")
    ap.add_argument("--w8", action="store_true")
    a = ap.parse_args()
    dev = upstream_shim.install(a.device)
    torch.set_grad_enabled(False)
    from hart.utils import encode_prompts, llm_system_prompt
    from reference.dump_reference import load_models
    from eval.prompts import quality_set

    suffix = ("_half" if a.half else "") + ("_fastvar" if a.fastvar else "") + ("_w8" if a.w8 else "")
    out = os.path.join("results", "images", f"torch_{a.device}_fp16{suffix}")
    todo = [p for p in quality_set(a.per_category)
            if not os.path.exists(os.path.join(out, p["category"], p["id"] + ".png"))]
    if not todo:
        print("nothing to do")
        return
    model, tok, text = load_models(dev)
    if a.half:
        model.half()
        text.half()
    from reference import mps_opts
    mps_opts.install(model, fastvar=a.fastvar, w8=a.w8)
    t0 = time.time()
    for i, p in enumerate(todo):
        torch.manual_seed(p["seed"])
        np.random.seed(p["seed"])
        with torch.inference_mode(), torch.autocast(dev.type, dtype=torch.float16):
            _, mask, pos, ctx = encode_prompts([p["prompt"]], text, tok, 300, llm_system_prompt, True)
            img = model.autoregressive_infer_cfg(B=1, label_B=ctx, cfg=4.5, g_seed=p["seed"], more_smooth=True,
                                                 context_position_ids=pos, context_mask=mask)
        os.makedirs(os.path.join(out, p["category"]), exist_ok=True)
        Image.fromarray((img[0].permute(1, 2, 0).float().cpu().numpy() * 255).astype(np.uint8)).save(
            os.path.join(out, p["category"], p["id"] + ".png"))
        if i % 20 == 0:
            print(f"{i + 1}/{len(todo)} elapsed {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
