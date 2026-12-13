import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx

import hart.mlx_inference as inference

PROMPTS = "eval/hart_paper_prompts_16.json"
WARMUP_IMAGES = 2


class StageTimer:
    def __init__(self, pipeline):
        self.marks = []
        self.original_angles = inference.stage_rotary_angles
        self.original_text = pipeline.text
        self.original_diffuse = pipeline.diffuse
        self.original_decode = inference.decode
        inference.stage_rotary_angles = self.angles
        pipeline.text = self.text
        pipeline.diffuse = self.diffuse
        inference.decode = self.decode

    def mark(self, name):
        self.marks.append((name, time.perf_counter()))

    def angles(self, stage, size, positions):
        self.mark("ar_" + str(size))
        return self.original_angles(stage, size, positions)

    def text(self, *args):
        self.mark("text")
        output = self.original_text(*args)
        mx.eval(output)
        return output

    def diffuse(self, condition, *args, **kwargs):
        mx.eval(condition)
        self.mark("diffusion")
        output = self.original_diffuse(condition, *args, **kwargs)
        mx.eval(output)
        return output

    def decode(self, *args):
        self.mark("decode")
        output = self.original_decode(*args)
        mx.eval(output)
        self.mark("end")
        return output


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, help="JSON file for the result.")
    parser.add_argument("--fastvar", action="store_true")
    parser.add_argument(
        "--cfg-cutoff", type=int, default=0, choices=(0, 27, 36, 48, 64)
    )
    parser.add_argument("--images", type=int, default=3)
    parser.add_argument("--model-path", default="models/hart-0.7b-1024px/llm")
    parser.add_argument("--text-model-path", default="models/Qwen2-VL-1.5B-Instruct")
    options = parser.parse_args()
    if options.images < 1:
        parser.error("--images must be at least 1")
    return options


def main():
    options = parse_args()
    prompts = json.loads(Path(PROMPTS).read_text())["prompts"]
    if WARMUP_IMAGES + options.images > len(prompts):
        raise ValueError("Not enough prompts for that many images.")
    args = SimpleNamespace(
        model_path=options.model_path,
        text_model_path=options.text_model_path,
        use_ema=True,
        max_token_length=300,
        use_llm_system_prompt=True,
        cfg=4.5,
        more_smooth=True,
        seed=0,
        fastvar=options.fastvar,
        cfg_cutoff=options.cfg_cutoff,
        cfg_mode="drop",
        diffusion_steps=0,
    )
    mx.set_cache_limit(2 * 1000**3)
    pipeline = inference.Pipeline(args)
    timer = StageTimer(pipeline)

    totals = {}
    latencies = []
    for index in range(WARMUP_IMAGES + options.images):
        record = prompts[index]
        timer.marks.clear()
        args.seed = record["seed"]
        begin = time.perf_counter()
        pipeline.generate([record["prompt"]], args)
        seconds = time.perf_counter() - begin
        if index < WARMUP_IMAGES:
            continue
        latencies.append(seconds)
        for position in range(len(timer.marks) - 1):
            name, start = timer.marks[position]
            _, stop = timer.marks[position + 1]
            totals[name] = totals.get(name, 0.0) + (stop - start) / options.images

    stages = {}
    for name, value in totals.items():
        stages[name] = round(value, 3)
        print(f"{name:10s} {value:7.3f} s")
    result = {
        "fastvar": options.fastvar,
        "cfg_cutoff": options.cfg_cutoff,
        "stages_s": stages,
        "stage_total_s": round(sum(totals.values()), 3),
        "mean_latency_s": round(sum(latencies) / len(latencies), 3),
        "mlx_allocator_peak_gb": round(mx.get_peak_memory() / 1e9, 3),
    }
    print(f"{'total':10s} {result['stage_total_s']:7.3f} s")
    out = Path(options.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
