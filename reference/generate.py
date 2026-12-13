"""Generate images with the *unmodified* upstream PyTorch HART on Apple Silicon (MPS), through our runtime shim.

  .venv-ref/bin/python -m reference.generate "a lighthouse in a giant wave, origami style" -o out.png
  .venv-ref/bin/python -m reference.generate "prompt" --half --fastvar     # recommended MPS configuration (~6.6 s)

Default = upstream sample.py's precision (fp32 weights + fp16 autocast, ~9.8 s / 1024^2 image on an M4 Pro).
--half: fp16 weights (smaller, slightly faster); --fastvar: FastVAR cached token pruning (visible artifacts in smooth
regions on a sizable fraction of prompts, see the report). Needs the hart/ package of this repository and models/.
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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompt", nargs="+")
    ap.add_argument("-o", "--out", default="hart_mps.png", help="output file (index appended for several prompts)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cfg", type=float, default=4.5)
    ap.add_argument("--half", action="store_true", help="fp16 weights (with fp16 autocast)")
    ap.add_argument("--fastvar", action="store_true", help="FastVAR cached token pruning (48: 50%%, 64: 75%%)")
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    dev = upstream_shim.install(a.device)  # incl. the MPS fp32-region fix (patch (d))
    torch.set_grad_enabled(False)
    from hart.utils import encode_prompts, llm_system_prompt
    from reference import mps_opts
    from reference.dump_reference import load_models

    model, tok, text = load_models(dev)
    if a.half:
        model.half()
        text.half()
    mps_opts.install(model, fastvar=a.fastvar)  # FastVAR (optional) + fp16 diffusion-input guard
    for i, prompt in enumerate(a.prompt):
        seed = a.seed + i
        torch.manual_seed(seed)
        np.random.seed(seed)
        t = time.perf_counter()
        with torch.inference_mode(), torch.autocast(dev.type, dtype=torch.float16):
            _, mask, pos, ctx = encode_prompts([prompt], text, tok, 300, llm_system_prompt, True)
            img = model.autoregressive_infer_cfg(B=1, label_B=ctx, cfg=a.cfg, g_seed=seed, more_smooth=True,
                                                 context_position_ids=pos, context_mask=mask)
        u8 = (img[0].permute(1, 2, 0).float().cpu().numpy() * 255).astype(np.uint8)
        out = a.out if len(a.prompt) == 1 else a.out.replace(".png", f"_{i}.png")
        Image.fromarray(u8).save(out)
        print(f"{out}: {time.perf_counter() - t:.2f}s", flush=True)


if __name__ == "__main__":
    main()
