"""Generate and score a fixed prompt set with any HART inference backend.

The default quality protocol computes FID against MJHQ-30K and mean OpenAI
CLIP ViT-L/14 score. Generation records end-to-end warm latency at batch size
one and peak inference memory. Run ``python -m eval.quality_benchmark --help``
for examples and input formats.
"""

import argparse
import contextlib
import ctypes
import csv
import gc
import hashlib
import json
import os
import platform
import random
import re
import statistics
import threading
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

GB = 1e9
CATEGORIES = (
    "animals",
    "art",
    "fashion",
    "food",
    "indoor",
    "landscape",
    "logo",
    "people",
    "plants",
    "vehicles",
)


def image_files(directory):
    extensions = {".png", ".jpg", ".jpeg", ".webp"}
    return sorted(
        path for path in Path(directory).rglob("*") if path.suffix.lower() in extensions
    )


def safe_id(value):
    value = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value)).strip("-.")
    return value[:80] or "prompt"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_records(values, limit):
    if isinstance(values, dict):
        values = values.get("prompts", values.get("runs", values))
    if isinstance(values, dict):
        values = [
            (
                {**record, "id": key}
                if isinstance(record, dict)
                else {"id": key, "prompt": record}
            )
            for key, record in values.items()
        ]
    if not isinstance(values, list):
        raise ValueError("Prompt JSON must be a list or contain a 'prompts' list")

    records = []
    for index, value in enumerate(values[:limit]):
        record = {"prompt": value} if isinstance(value, str) else dict(value)
        if not isinstance(record.get("prompt"), str) or not record["prompt"].strip():
            raise ValueError(f"Prompt {index} is missing non-empty 'prompt' text")
        record["prompt"] = record["prompt"].strip()
        record["id"] = str(record.get("id", index))
        record["seed"] = int(record.get("seed", index))
        record["category"] = str(record.get("category", "custom"))
        record["file"] = f"{index:06d}_{safe_id(record['id'])}.png"
        records.append(record)
    if len(records) < limit:
        raise ValueError(
            f"Requested {limit} prompts, but the prompt file has {len(records)}"
        )
    return records


def load_prompt_file(path, limit):
    path = Path(path)
    if path.suffix.lower() == ".json":
        values = json.loads(path.read_text())
    elif path.suffix.lower() == ".jsonl":
        values = [
            json.loads(line) for line in path.read_text().splitlines() if line.strip()
        ]
    else:
        values = [
            line.strip() for line in path.read_text().splitlines() if line.strip()
        ]
    return normalize_records(values, limit)


def load_mjhq_prompts(metadata_path, limit, selection_seed=0, offset=1):
    """Select exactly ``limit`` prompts, balanced across MJHQ categories.

    Offset one reserves the first shuffled prompt in each category for validation,
    matching the evaluation branch's quality-set convention.
    """
    metadata = json.loads(Path(metadata_path).read_text())
    by_category = {
        category: sorted(
            key for key, value in metadata.items() if value.get("category") == category
        )
        for category in CATEGORIES
    }
    rng = random.Random(selection_seed)
    for ids in by_category.values():
        rng.shuffle(ids)

    records = []
    depth = offset
    while len(records) < limit:
        added = False
        for category in CATEGORIES:
            ids = by_category[category]
            if depth >= len(ids):
                continue
            key = ids[depth]
            records.append(
                {
                    "id": key,
                    "category": category,
                    "prompt": metadata[key]["prompt"].strip(),
                    "seed": len(records),
                    "file": f"{len(records):06d}_{safe_id(key)}.png",
                }
            )
            added = True
            if len(records) == limit:
                break
        if not added:
            raise ValueError(
                f"MJHQ metadata contains fewer than {limit} selectable prompts"
            )
        depth += 1
    return records


class _RUsage(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [
        (f"field_{index}", ctypes.c_uint64) for index in range(40)
    ]


_LIBPROC = (
    ctypes.CDLL("/usr/lib/libproc.dylib") if platform.system() == "Darwin" else None
)


def process_memory_bytes():
    if platform.system() == "Darwin":
        # Physical footprint is the unified-memory value shown by Activity Monitor.
        usage = _RUsage()
        if _LIBPROC.proc_pid_rusage(os.getpid(), 2, ctypes.byref(usage)) != 0:
            raise OSError("proc_pid_rusage failed")
        return usage.field_7

    import psutil

    return psutil.Process().memory_info().rss


class MemorySampler:
    def __init__(self, period=0.05, sample_cuda=False):
        self.period = period
        self.sample_cuda = sample_cuda
        self.peak = 0
        self.host_peak = 0
        self.device_peak = 0
        self.host_at_total_peak = 0
        self.device_at_total_peak = 0
        self._nvml = None
        self._nvml_handles = []
        self._stop = threading.Event()

    def __enter__(self):
        if self.sample_cuda:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._nvml_handles = [
                pynvml.nvmlDeviceGetHandleByIndex(index)
                for index in range(pynvml.nvmlDeviceGetCount())
            ]
        self._sample_once()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def _device_memory_bytes(self):
        if self._nvml is None:
            return 0
        used = 0
        for handle in self._nvml_handles:
            for process in self._nvml.nvmlDeviceGetComputeRunningProcesses(handle):
                if (
                    process.pid == os.getpid()
                    and process.usedGpuMemory is not None
                    and process.usedGpuMemory < 1 << 63
                ):
                    used += process.usedGpuMemory
        return used

    def _sample_once(self):
        host = process_memory_bytes()
        device = self._device_memory_bytes()
        self.host_peak = max(self.host_peak, host)
        self.device_peak = max(self.device_peak, device)

        # Host RAM and discrete CUDA VRAM are separate physical pools. Sampling
        # them together avoids adding unrelated high-water marks after the run.
        total = host + device
        if total > self.peak:
            self.peak = total
            self.host_at_total_peak = host
            self.device_at_total_peak = device

    def _sample(self):
        while not self._stop.wait(self.period):
            self._sample_once()

    def __exit__(self, *_):
        self._stop.set()
        self._thread.join()
        self._sample_once()
        if self._nvml is not None:
            self._nvml.nvmlShutdown()


class TorchBackend:
    def __init__(self, args):
        import torch
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        # Register HART's custom configuration and model classes with Transformers.
        import hart.modules.models.transformer  # noqa: F401
        import hart.utils.tools as device_tools
        from hart.utils import load_text_model

        self.torch = torch
        self.device = torch.device(args.backend)
        self._device_tools = device_tools
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("PyTorch CUDA is not available in this environment")
        if self.device.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("PyTorch MPS is not available in this environment")

        # HART consults get_device while constructing its VAE and random generator.
        with patch.object(device_tools, "__device", self.device.type):
            if args.use_ema:
                config = AutoConfig.from_pretrained(args.model_path)
                self.model = AutoModel.from_config(config)
            else:
                self.model = AutoModel.from_pretrained(args.model_path)
        if args.use_ema:
            state = torch.load(
                Path(args.model_path) / "ema_model.bin",
                map_location="cpu",
                weights_only=True,
            )
            self.model.load_state_dict(state)
            del state
        self.model.to(self.device).eval()
        if args.fastvar:
            from hart.fastvar import install_fastvar

            install_fastvar(self.model)
        if args.mps_fp16_text:
            self.text = load_text_model(
                args.text_model_path, self.device, torch_dtype=torch.float16
            )
        else:
            self.text = load_text_model(args.text_model_path, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(args.text_model_path)
        self.args = args
        self.trim_memory = args.mps_trim_memory
        if self.trim_memory:
            full_mask = self.model.attn_bias_for_masking
            self.model.attn_bias_for_masking = full_mask[:, :, :1, :1].clone()
            del full_mask
            gc.collect()
            torch.mps.empty_cache()

    def sync(self):
        if self.device.type == "mps":
            self.torch.mps.synchronize()
        elif self.device.type == "cuda":
            self.torch.cuda.synchronize()

    def generate(self, prompt, seed):
        torch = self.torch
        from hart.utils import encode_prompts, llm_system_prompt

        if self.trim_memory:
            torch.mps.empty_cache()
        torch.manual_seed(seed)
        np.random.seed(seed)
        autocast = (
            contextlib.nullcontext()
            if self.device.type == "cpu"
            else torch.autocast(self.device.type, dtype=torch.float16)
        )
        with (
            patch.object(self._device_tools, "__device", self.device.type),
            torch.inference_mode(),
            autocast,
        ):
            _, mask, positions, context = encode_prompts(
                [prompt],
                self.text,
                self.tokenizer,
                self.args.max_token_length,
                llm_system_prompt,
                True,
            )
            image = self.model.autoregressive_infer_cfg(
                B=1,
                label_B=context,
                cfg=self.args.cfg,
                g_seed=seed,
                more_smooth=self.args.more_smooth,
                context_position_ids=positions,
                context_mask=mask,
            )
        self.sync()
        array = image[0].permute(1, 2, 0).float().cpu().numpy()
        return np.clip(array, 0, 1)

    def memory_details(self):
        if self.device.type == "cuda":
            return {
                "cuda_peak_allocated_gb": self.torch.cuda.max_memory_allocated() / GB,
                "cuda_peak_reserved_gb": self.torch.cuda.max_memory_reserved() / GB,
            }
        if self.device.type == "mps":
            return {
                "mps_driver_allocated_gb": self.torch.mps.driver_allocated_memory() / GB
            }
        return {}

    def close(self):
        del self.model, self.text, self.tokenizer
        gc.collect()
        if self.device.type == "mps":
            self.torch.mps.empty_cache()
        elif self.device.type == "cuda":
            self.torch.cuda.empty_cache()


class MLXBackend:
    def __init__(self, args):
        import mlx.core as mx

        from hart.mlx_inference import Pipeline

        self.mx = mx
        self.args = args

        # MLX otherwise keeps every large temporary buffer available for reuse.
        # A fixed limit makes peak memory reproducible across Macs while retaining
        # enough cache to avoid repeatedly allocating the decoder's workspaces.
        self.previous_cache_limit = mx.set_cache_limit(
            int(args.mlx_cache_limit_gb * GB)
        )
        mx.clear_cache()
        mx.reset_peak_memory()
        self.pipeline = Pipeline(args)

    def generate(self, prompt, seed):
        self.args.seed = seed
        pixels = self.pipeline.generate([prompt], self.args)
        return np.clip(np.array(pixels[0]), 0, 1)

    def memory_details(self):
        getter = getattr(self.mx, "get_peak_memory", None)
        details = {
            "mlx_cache_limit_gb": self.args.mlx_cache_limit_gb,
            "mlx_active_memory_gb": self.mx.get_active_memory() / GB,
            "mlx_cache_memory_gb": self.mx.get_cache_memory() / GB,
        }
        if getter:
            details["mlx_allocator_peak_gb"] = getter() / GB
        return details

    def close(self):
        del self.pipeline
        gc.collect()
        clear = getattr(self.mx, "clear_cache", None)
        if clear:
            clear()
        self.mx.set_cache_limit(self.previous_cache_limit)


def make_backend(args):
    return MLXBackend(args) if args.backend == "mlx" else TorchBackend(args)


def save_image(array, path):
    Image.fromarray((np.clip(array, 0, 1) * 255).astype(np.uint8)).save(path)


def summarize_latency(values):
    ordered = sorted(values)

    def percentile(fraction):
        return ordered[round(fraction * (len(ordered) - 1))]

    return {
        "mean_warm_latency_s": statistics.fmean(values),
        "median_warm_latency_s": statistics.median(values),
        "p10_warm_latency_s": percentile(0.1),
        "p90_warm_latency_s": percentile(0.9),
    }


def generate(args, records, run_dir):
    import torch

    images_dir = run_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    if args.backend == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()
    with MemorySampler(
        args.memory_sample_period, sample_cuda=args.backend == "cuda"
    ) as memory:
        backend = make_backend(args)
        load_seconds = time.perf_counter() - start
        for index in range(args.warmup):
            backend.generate(records[index % len(records)]["prompt"], 1_000_000 + index)

        latencies = []
        for index, record in enumerate(records):
            start = time.perf_counter()
            image = backend.generate(record["prompt"], record["seed"])
            latencies.append(time.perf_counter() - start)
            save_image(image, images_dir / record["file"])
            print(
                f"{args.backend}: {index + 1}/{len(records)} " f"{latencies[-1]:.3f}s",
                flush=True,
            )
        memory_details = backend.memory_details()

    backend.close()
    del backend
    result = {
        "backend": args.backend,
        "n": len(records),
        "warmup": args.warmup,
        "batch_size": 1,
        "fastvar": args.fastvar,
        "quant_bits": args.quant_bits,
        "cfg_cutoff": args.cfg_cutoff,
        "cfg_mode": args.cfg_mode,
        "diffusion_steps": args.diffusion_steps,
        "mps_trim_memory": args.mps_trim_memory,
        "mps_fp16_text": args.mps_fp16_text,
        "load_s": load_seconds,
        **summarize_latency(latencies),
        "raw_warm_latencies_s": latencies,
        "process_peak_memory_gb": memory.host_peak / GB,
        "total_resident_peak_memory_gb": memory.peak / GB,
        **memory_details,
    }
    if args.backend == "cuda":
        result["cuda_process_peak_resident_gb"] = memory.device_peak / GB
        result["host_memory_at_total_peak_gb"] = memory.host_at_total_peak / GB
        result["cuda_memory_at_total_peak_gb"] = memory.device_at_total_peak / GB
        result["peak_memory_gb"] = result["total_resident_peak_memory_gb"]
        result["peak_memory_kind"] = "simultaneous host RSS + NVML process VRAM"
    else:
        result["peak_memory_gb"] = result["total_resident_peak_memory_gb"]
        result["peak_memory_kind"] = "whole-process physical footprint"
    (run_dir / "generation.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def cache_key(files, device):
    digest = hashlib.sha256()
    digest.update(str(device).encode())
    for path in files:
        stat = path.stat()
        digest.update(
            f"{path.resolve()}\0{stat.st_size}\0{stat.st_mtime_ns}\n".encode()
        )
    return digest.hexdigest()


def inception_features(files, device, batch_size):
    try:
        from cleanfid.fid import build_feature_extractor, get_files_features
    except ImportError as error:
        raise RuntimeError(
            "Install evaluation dependencies with: pip install -e '.[evaluation]'"
        ) from error

    model = build_feature_extractor("clean", device)
    return get_files_features(
        [str(path) for path in files],
        model,
        num_workers=0,
        batch_size=batch_size,
        device=device,
        mode="clean",
        description="Inception features",
    )


def cached_inception_features(files, device, batch_size, cache_path):
    key = cache_key(files, device)
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as cached:
            if cached["key"].item() == key:
                return cached["features"]
    features = inception_features(files, device, batch_size)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, key=np.array(key), features=features)
    return features


def frechet_distance(first, second, epsilon=1e-6):
    from scipy import linalg

    mean_a, mean_b = first.mean(0), second.mean(0)
    covariance_a = np.cov(first, rowvar=False)
    covariance_b = np.cov(second, rowvar=False)
    difference = mean_a - mean_b
    covariance_mean = linalg.sqrtm(covariance_a.dot(covariance_b))
    covariance_mean = (
        covariance_mean[0] if isinstance(covariance_mean, tuple) else covariance_mean
    )
    if not np.isfinite(covariance_mean).all():
        offset = np.eye(covariance_a.shape[0]) * epsilon
        covariance_mean = linalg.sqrtm(
            (covariance_a + offset).dot(covariance_b + offset)
        )
        covariance_mean = (
            covariance_mean[0]
            if isinstance(covariance_mean, tuple)
            else covariance_mean
        )
    if np.iscomplexobj(covariance_mean):
        if not np.allclose(np.diagonal(covariance_mean).imag, 0, atol=1e-3):
            raise ValueError("FID covariance product has a large imaginary component")
        covariance_mean = covariance_mean.real
    distance = float(
        difference.dot(difference)
        + np.trace(covariance_a)
        + np.trace(covariance_b)
        - 2 * np.trace(covariance_mean)
    )
    return max(distance, 0.0)


def clip_scores(files, prompts, device, batch_size):
    try:
        import open_clip
        import torch
    except ImportError as error:
        raise RuntimeError(
            "Install evaluation dependencies with: pip install -e '.[evaluation]'"
        ) from error

    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-L-14", pretrained="openai", device=device
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer("ViT-L-14")
    scores = []
    with torch.inference_mode():
        for start in range(0, len(files), batch_size):
            batch_files = files[start : start + batch_size]
            images = torch.stack(
                [preprocess(Image.open(path).convert("RGB")) for path in batch_files]
            ).to(device)
            text = tokenizer(prompts[start : start + batch_size]).to(device)
            image_features = model.encode_image(images).float()
            text_features = model.encode_text(text).float()
            image_features /= image_features.norm(dim=-1, keepdim=True)
            text_features /= text_features.norm(dim=-1, keepdim=True)
            scores.extend(
                (100 * (image_features * text_features).sum(-1).clamp(min=0))
                .cpu()
                .tolist()
            )
    return scores


def metric_device(requested):
    import torch

    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def score(args, records, run_dir):
    files = [run_dir / "images" / record["file"] for record in records]
    missing = [path for path in files if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} generated images, including {missing[0]}"
        )
    if len(files) < 2:
        raise ValueError("FID requires at least two generated images")

    references = image_files(args.reference_dir)
    if len(references) < 2:
        raise ValueError(
            f"Reference directory has fewer than two images: {args.reference_dir}"
        )
    device = metric_device(args.metrics_device)
    cache_dir = Path(args.cache_dir)
    reference_features = cached_inception_features(
        references,
        device,
        args.inception_batch_size,
        cache_dir
        / f"reference_{safe_id(Path(args.reference_dir).name)}_{device.type}.npz",
    )
    generated_features = cached_inception_features(
        files,
        device,
        args.inception_batch_size,
        run_dir / f"inception_{device.type}.npz",
    )
    scores = clip_scores(
        files,
        [record["prompt"] for record in records],
        device,
        args.clip_batch_size,
    )
    result = {
        "fid": frechet_distance(generated_features, reference_features),
        "mean_clip_score": statistics.fmean(scores),
        "clip_score_std": float(np.std(scores)),
        "fid_model": "clean-fid 0.1.35, Inception-v3, mode=clean",
        "clip_model": "OpenAI CLIP ViT-L/14, score=100*max(cosine,0)",
        "metric_device": str(device),
        "reference_images": len(references),
    }
    (run_dir / "clip_scores.json").write_text(
        json.dumps(dict(zip((record["file"] for record in records), scores)), indent=2)
        + "\n"
    )
    (run_dir / "quality.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def write_summary(run_dir, result):
    (run_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    columns = (
        "backend",
        "fastvar",
        "quant_bits",
        "n",
        "fid",
        "mean_clip_score",
        "mean_warm_latency_s",
        "peak_memory_gb",
        "peak_memory_kind",
    )
    with (run_dir / "summary.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        writer.writerow({column: result.get(column) for column in columns})
    print(
        "\n| Backend | FastVAR | Quant bits | N | FID ↓ | Mean CLIP ↑ | "
        "Warm latency ↓ | Peak memory ↓ |"
    )
    print("|---|:---:|---:|---:|---:|---:|---:|---:|")
    print(
        f"| {result.get('backend')} | {result.get('fastvar', False)} | "
        f"{result.get('quant_bits', 0)} | {result.get('n')} | "
        f"{result.get('fid', float('nan')):.3f} | "
        f"{result.get('mean_clip_score', float('nan')):.3f} | "
        f"{result.get('mean_warm_latency_s', float('nan')):.3f} s | "
        f"{result.get('peak_memory_gb', float('nan')):.3f} GB |"
    )
    print(f"\nWrote {run_dir / 'summary.json'}")


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Prompt files may be TXT (one prompt per line), JSON/JSONL strings, or records
with prompt, id, seed, and category fields. Without --prompts, the script draws
an exactly-N balanced subset from MJHQ-30K metadata.

Examples:
  python -m eval.quality_benchmark --backend mlx --n 128 --mode all
  python -m eval.quality_benchmark --backend mlx --fastvar --quant-bits 8 --n 16 --mode all
  python -m eval.quality_benchmark --backend mps --n 128 --mode all
  python -m eval.quality_benchmark --backend cpu --n 128 --mode all
  python -m eval.quality_benchmark --backend cuda --n 128 --mode generate
""",
    )
    parser.add_argument(
        "--backend", required=True, choices=("cuda", "cpu", "mps", "mlx")
    )
    parser.add_argument("--mode", choices=("all", "generate", "score"), default="all")
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument(
        "--prompts", help="TXT, JSON, or JSONL prompt set; default: MJHQ"
    )
    parser.add_argument("--mjhq-root", default="models/MJHQ-30K")
    parser.add_argument(
        "--reference-dir",
        help="FID reference images; default: <mjhq-root>/mjhq30k_imgs",
    )
    parser.add_argument("--selection-seed", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--model-path", default="models/hart-0.7b-1024px/llm")
    parser.add_argument("--text-model-path", default="models/Qwen2-VL-1.5B-Instruct")
    parser.add_argument("--output-dir")
    parser.add_argument("--cache-dir", default="results/quality_benchmark/cache")
    parser.add_argument(
        "--metrics-device", choices=("auto", "cpu", "mps", "cuda"), default="auto"
    )
    parser.add_argument("--inception-batch-size", type=int, default=64)
    parser.add_argument("--clip-batch-size", type=int, default=16)
    parser.add_argument("--memory-sample-period", type=float, default=0.05)
    parser.add_argument(
        "--mlx-cache-limit-gb",
        type=float,
        default=2.0,
        help=(
            "Maximum free-buffer cache retained by MLX (default: %(default)s GB). "
            "This does not limit active tensors."
        ),
    )
    parser.add_argument("--cfg", type=float, default=4.5)
    parser.add_argument(
        "--fastvar",
        action="store_true",
        help="Enable FastVAR cached token pruning at the 48x48 and 64x64 scales.",
    )
    parser.add_argument(
        "--quant-bits",
        type=int,
        choices=(0, 4, 8),
        default=0,
        help="MLX only: quantize transformer linear weights (default: disabled).",
    )
    parser.add_argument(
        "--cfg-cutoff",
        type=int,
        default=0,
        choices=(0, 27, 36, 48, 64),
        help="MLX only: stop running the unconditional branch from this grid size on.",
    )
    parser.add_argument(
        "--cfg-mode",
        choices=("drop", "delta"),
        default="drop",
        help=(
            "MLX only: after the cutoff, use no guidance or reuse the last "
            "guidance delta."
        ),
    )
    parser.add_argument(
        "--diffusion-steps",
        type=int,
        default=0,
        help=(
            "MLX only: sampling steps of the residual diffusion head "
            "(0 keeps the checkpoint's 8)."
        ),
    )
    parser.add_argument(
        "--mps-trim-memory",
        action="store_true",
        help=(
            "MPS only: release the allocator's cached buffers before every image "
            "and drop the attention mask that only training uses. "
            "Images are unchanged."
        ),
    )
    parser.add_argument(
        "--mps-fp16-text",
        action="store_true",
        help="MPS only: load the text encoder's weights in fp16 instead of fp32.",
    )
    parser.add_argument("--max-token-length", type=int, default=300)
    parser.add_argument(
        "--use-ema", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--more-smooth", action=argparse.BooleanOptionalAction, default=True
    )
    args = parser.parse_args()
    if args.n <= 0:
        parser.error("--n must be positive")
    if args.warmup < 0:
        parser.error("--warmup cannot be negative")
    if args.mlx_cache_limit_gb < 0:
        parser.error("--mlx-cache-limit-gb cannot be negative")
    if args.quant_bits and args.backend != "mlx":
        parser.error("--quant-bits applies only to the MLX backend")
    if args.diffusion_steps < 0:
        parser.error("--diffusion-steps cannot be negative")
    if args.diffusion_steps > 1000:
        parser.error("--diffusion-steps cannot be larger than 1000")
    if args.cfg_mode == "delta" and args.cfg_cutoff == 0:
        parser.error("--cfg-mode delta requires --cfg-cutoff")
    if args.backend != "mlx":
        if args.cfg_cutoff != 0:
            parser.error("--cfg-cutoff requires --backend mlx")
        if args.diffusion_steps != 0:
            parser.error("--diffusion-steps requires --backend mlx")
    if args.mps_trim_memory and args.backend != "mps":
        parser.error("--mps-trim-memory requires --backend mps")
    if args.mps_fp16_text and args.backend != "mps":
        parser.error("--mps-fp16-text requires --backend mps")
    args.reference_dir = args.reference_dir or str(
        Path(args.mjhq_root) / "mjhq30k_imgs"
    )
    variant = ["fastvar"] if args.fastvar else []
    if args.quant_bits:
        variant.append(f"w{args.quant_bits}")
    if args.cfg_cutoff:
        variant.append(f"cutoff{args.cfg_cutoff}")
    if args.cfg_mode != "drop":
        variant.append(args.cfg_mode)
    if args.diffusion_steps:
        variant.append(f"steps{args.diffusion_steps}")
    if args.mps_trim_memory:
        variant.append("trim")
    if args.mps_fp16_text:
        variant.append("fp16text")
    suffix = "_" + "_".join(variant) if variant else ""
    args.output_dir = args.output_dir or (
        f"results/quality_benchmark/{args.backend}{suffix}_n{args.n}"
    )
    args.use_llm_system_prompt = True
    return args


def main():
    args = parse_args()
    run_dir = Path(args.output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = run_dir / "manifest.json"

    if args.mode == "score":
        if not manifest_path.exists():
            raise FileNotFoundError(f"Score mode requires {manifest_path}")
        manifest = json.loads(manifest_path.read_text())
        records = manifest["prompts"]
        args.n = len(records)
    else:
        prompt_source = (
            Path(args.prompts)
            if args.prompts
            else Path(args.mjhq_root) / "meta_data.json"
        )
        records = (
            load_prompt_file(prompt_source, args.n)
            if args.prompts
            else load_mjhq_prompts(prompt_source, args.n, args.selection_seed)
        )
        manifest = {
            "backend": args.backend,
            "n": len(records),
            "prompt_source": str(prompt_source),
            "prompt_source_sha256": sha256(prompt_source),
            "selection_seed": args.selection_seed,
            "generation": {
                "batch_size": 1,
                "cfg": args.cfg,
                "fastvar": args.fastvar,
                "quant_bits": args.quant_bits,
                "cfg_cutoff": args.cfg_cutoff,
                "cfg_mode": args.cfg_mode,
                "diffusion_steps": args.diffusion_steps,
                "mps_trim_memory": args.mps_trim_memory,
                "mps_fp16_text": args.mps_fp16_text,
                "more_smooth": args.more_smooth,
                "system_prompt": True,
                "context_tokens": args.max_token_length,
                "model_path": str(args.model_path),
                "text_model_path": str(args.text_model_path),
                "mlx_cache_limit_gb": (
                    args.mlx_cache_limit_gb if args.backend == "mlx" else None
                ),
            },
            "prompts": records,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    result = {"backend": args.backend, "n": len(records)}
    if args.mode in ("all", "generate"):
        result.update(generate(args, records, run_dir))
    elif (run_dir / "generation.json").exists():
        result.update(json.loads((run_dir / "generation.json").read_text()))

    if args.mode in ("all", "score"):
        result.update(score(args, records, run_dir))
    write_summary(run_dir, result)


if __name__ == "__main__":
    main()
