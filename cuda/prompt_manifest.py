"""Write results/cuda/mjhq_prompts.json: the exact MJHQ-30K prompts, seeds and generation settings of every CUDA
experiment (reference dumps, benchmarks, quality sets), from eval/prompts.py (the Mac selection code, unchanged).

  .venv-cuda/bin/python -m cuda.prompt_manifest
"""
import glob
import hashlib
import json
import os

from cuda import common as C
from eval.prompts import META, quality_set, validation_set


def main():
    val, qual = validation_set(), quality_set(15)
    dumps = {}
    for p in sorted(glob.glob(os.path.join(C.ROOT, "results", "dumps", "cuda_*", "manifest.json"))):
        m = json.load(open(p))
        dumps[os.path.basename(os.path.dirname(p))] = {k: m.get(k) for k in (
            "impl", "precision", "weights", "autocast_fp16", "attention", "patches", "math", "managed_memory", "cfg",
            "more_smooth", "top_k", "top_p", "diffusion_steps", "context_tokens", "system_prompt", "resolution")} | {
            "seeds": [r["seed"] for r in m["runs"]]}
    qsets = {}
    for p in sorted(glob.glob(os.path.join(C.RESULTS, "images", "*.json"))):
        qsets[os.path.basename(p)[:-5]] = json.load(open(p))
    out = {
        "dataset": "playgroundai/MJHQ-30K @ 15b0a65 (meta_data.json)",
        "meta_data_sha256": hashlib.sha256(open(META, "rb").read()).hexdigest(),
        "selection": "eval/prompts.py subset(): per category, sorted ids shuffled with random.Random(0); "
                     "validation_set() = first prompt of each category (offset 0); quality_set(15) = next 15 "
                     "(offset 1, disjoint); seed = index in the set (identical for every configuration)",
        "seed_use": "torch.manual_seed(seed), np.random.seed(seed), g_seed=seed (CUDA / MPS); mx.random.key(seed) (MLX)",
        "validation_set": {"used_for": {"reference dumps": "first 4 prompts (seeds 0-3)",
                                        "benchmarks": "all 10, cycled (runs = 10, warm-up = 2)"},
                           "prompts": val},
        "quality_set": {"used_for": "FID / KID / CLIP image sets (150 images per configuration)",
                        "per_category": 15, "prompts": qual},
        "reference_dump_settings": dumps,
        "quality_set_generation_settings": qsets,
        "benchmark_settings": "results/cuda/bench.jsonl (each record carries its full configuration)",
    }
    path = os.path.join(C.RESULTS, "mjhq_prompts.json")
    json.dump(out, open(path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("wrote", path, len(val), "validation +", len(qual), "quality prompts;", len(dumps), "dumps;", len(qsets), "quality sets")


if __name__ == "__main__":
    main()
