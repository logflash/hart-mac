"""Latency and peak memory of every stage of the MLX port (Table 1 of the report, M4 Pro columns).

    python -m bench.profile_mlx --variant fp16            # per stage -> results/profile/fp16_stages.json
    python -m bench.profile_mlx --variant fp16 --total    # whole image only, without extra GPU syncs

Runs hart/mlx_inference.py unmodified: mx.eval, the text encoder and the residual diffusion are wrapped at runtime, so
that the GPU is synchronized and the time and the peak of MLX's live buffers are read after every stage.
Protocol: 2 warm-up images, then the first 4 prompts of eval/latency_prompts.json, with a 2 GB buffer cache.
The recorded results are in results/m4pro/profile/.
"""
import argparse
import json
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx

import hart.mlx_inference as M

ROOT = Path(__file__).resolve().parent.parent
VARIANTS = {"fp16": {}, "fastvar": {"fastvar": True}, "w8": {"quant_bits": 8}, "w4": {"quant_bits": 4}}
SCALES = [1, 2, 3, 4, 5, 7, 9, 12, 16, 21, 27, 36, 48, 64]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=VARIANTS, default="fp16")
    ap.add_argument("--total", action="store_true", help="time the whole image without per-stage synchronization")
    ap.add_argument("--model-path", type=Path, default=ROOT / "models/hart-0.7b-1024px/llm")
    ap.add_argument("--text-model-path", type=Path, default=ROOT / "models/Qwen2-VL-1.5B-Instruct")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    o = SimpleNamespace(model_path=a.model_path, text_model_path=a.text_model_path, max_token_length=300, use_ema=True,
                        use_llm_system_prompt=True, cfg=4.5, more_smooth=True, seed=0, **VARIANTS[a.variant])
    mx.set_cache_limit(int(2e9))
    pipe = M.Pipeline(o)
    weights = mx.get_active_memory() / 1e9
    prompts = json.loads((ROOT / "eval/latency_prompts.json").read_text())["prompts"]

    log, last, scale = [], [0.0], [0]
    real_eval = mx.eval

    def mark(label):
        seconds = time.perf_counter() - last[0]
        peak = mx.get_peak_memory() / 1e9
        if log and log[-1][0] == label:
            seconds += log[-1][1]
            peak = max(peak, log[-1][2])
            log.pop()
        log.append((label, seconds, peak, mx.get_active_memory() / 1e9))
        mx.reset_peak_memory()
        last[0] = time.perf_counter()

    def timed_eval(*args):
        real_eval(*args)
        if len(args) == 3:  # end of a scale: next input, latent and KV cache
            mark(f"scale{SCALES[scale[0]]}")
            scale[0] += 1
        elif scale[0] == 13 and len(args) == 1:
            mark("diffusion" if log[-1][0] == "scale64" else "decode")

    if not a.total:
        mx.eval = timed_eval
        diffuse = M.Pipeline.diffuse

        def timed_diffuse(self, condition, guidance, replay=None, single=False):
            real_eval(condition)
            mark("scale64")
            return diffuse(self, condition, guidance, replay, single)

        M.Pipeline.diffuse = timed_diffuse
        text_class = type(pipe.text)
        text_call = text_class.__call__

        def timed_text(self, *args, **kwargs):
            result = text_call(self, *args, **kwargs)
            real_eval(result)
            mark("text")
            return result

        text_class.__call__ = timed_text

    totals, peaks, rows = [], [], []
    for n, p in enumerate(prompts[:2] + prompts[:4]):  # 2 warm-ups, then 4 timed images
        o.seed = p["seed"]
        log.clear()
        scale[0] = 0
        mx.reset_peak_memory()
        start = last[0] = time.perf_counter()
        pipe.generate([p["prompt"]], o)
        elapsed = time.perf_counter() - start
        if n >= 2:
            totals.append(elapsed)
            peaks.append(mx.get_peak_memory() / 1e9)
            rows.append(list(log))
    total = statistics.mean(totals)
    stages = []
    if not a.total:
        for i, (label, *_) in enumerate(rows[0]):
            seconds = statistics.mean(r[i][1] for r in rows)
            stages.append((label, seconds, max(r[i][2] for r in rows), max(r[i][3] for r in rows)))
            print(f"{label:10s} {seconds:6.3f} s {100 * seconds / total:5.1f}%  peak {stages[-1][2]:5.2f} GB")
        peak = max(s[2] for s in stages)
    else:
        peak = max(peaks)
    print(f"{a.variant}: {total:.2f} s per image, weights {weights:.2f} GB, peak {peak:.2f} GB")
    out = a.out or ROOT / "results/profile" / f"{a.variant}_{'total' if a.total else 'stages'}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(name=a.variant, forced=not a.total, weights=weights, total=total, peak=peak,
                                   stages=stages), indent=1) + "\n")


if __name__ == "__main__":
    main()
