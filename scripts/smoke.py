"""One image per variant (same prompt/seed) to catch bugs before the full benchmark."""
import os
import sys
import time

from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bench.bench import VARIANTS  # noqa: E402
from eval.prompts import validation_set  # noqa: E402
from mlx_hart.pipeline import Options, Pipeline  # noqa: E402

variants = sys.argv[1:] or list(VARIANTS)
p = validation_set()[0]
os.makedirs("results/smoke", exist_ok=True)
for v in variants:
    t = time.time()
    try:
        pipe = Pipeline(Options(**VARIANTS[v]))
        img, T = pipe.generate(p["prompt"], seed=0)
        img, T = pipe.generate(p["prompt"], seed=0)  # second run: warm
        Image.fromarray(img).save(f"results/smoke/{v}.png")
        print(f"{v:22s} warm total {T['total']:.2f}s  text {T['text']:.2f}  ar {T['ar_loop']:.2f}  "
              f"final {T['final_scale']:.2f}  diff {T['diffusion']:.2f}  dec {T['decode']:.2f}", flush=True)
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"{v:22s} FAILED {type(e).__name__}: {e}", flush=True)
    pipe = None
