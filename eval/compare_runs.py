import argparse
import json
import math
import statistics
from pathlib import Path

import lpips
import numpy as np
import torch
from PIL import Image
from scipy import stats

from eval.quality_benchmark import clip_scores


def load_run(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    summary = json.loads((folder / "summary.json").read_text())
    files = []
    prompts = []
    for record in manifest["prompts"]:
        files.append(folder / "images" / record["file"])
        prompts.append(record["prompt"])
    return files, prompts, summary


def load_image(path, device):
    array = np.array(Image.open(path).convert("RGB"))
    tensor = torch.from_numpy(array).permute(2, 0, 1)[None].float()
    return (tensor / 127.5 - 1).to(device)


def mean_lpips(metric, device, files, reference_files):
    distances = []
    for index in range(len(files)):
        image = load_image(files[index], device)
        reference = load_image(reference_files[index], device)
        with torch.no_grad():
            distances.append(float(metric(image, reference)))
    return statistics.fmean(distances)


def paired_difference(values, reference_values):
    differences = []
    for index in range(len(values)):
        differences.append(values[index] - reference_values[index])
    count = len(differences)
    mean = statistics.fmean(differences)
    error = statistics.stdev(differences) / math.sqrt(count)
    margin = float(stats.t.ppf(0.975, count - 1)) * error
    return {
        "mean": round(mean, 3),
        "standard_error": round(error, 3),
        "ci95_low": round(mean - margin, 3),
        "ci95_high": round(mean + margin, 3),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", help="Output folders of quality_benchmark.")
    parser.add_argument("--reference", required=True, help="Folder to compare with.")
    parser.add_argument("--out", help="Optional JSON file for the results.")
    args = parser.parse_args()

    device = torch.device("mps")
    metric = lpips.LPIPS(net="alex", verbose=False).to(device)
    reference_files, reference_prompts, reference_summary = load_run(
        Path(args.reference)
    )
    if len(reference_files) < 2:
        raise ValueError("The comparison needs at least two images.")
    reference_clip = clip_scores(reference_files, reference_prompts, device, 16)
    reference_latency = reference_summary["mean_warm_latency_s"]

    results = {}
    for run in args.runs:
        files, prompts, summary = load_run(Path(run))
        if prompts != reference_prompts:
            raise ValueError(f"{run} does not use the prompts of the reference.")
        clip = clip_scores(files, prompts, device, 16)
        latency = summary["mean_warm_latency_s"]
        results[run] = {
            "latency_s": round(latency, 3),
            "speedup": round(reference_latency / latency, 2),
            "peak_memory_gb": round(summary["peak_memory_gb"], 2),
            "clip": round(statistics.fmean(clip), 3),
            "clip_difference": paired_difference(clip, reference_clip),
            "lpips": round(mean_lpips(metric, device, files, reference_files), 4),
        }
        print(run, json.dumps(results[run]))

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
