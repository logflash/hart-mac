"""Replay a standard HART CUDA trace with PyTorch CPU, PyTorch MPS, or native MLX.

Run from the repository root with python -m eval.teacher_forcing --help.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def relative_l2(actual, reference):
    difference = actual.astype(np.float64) - reference
    return float(
        np.linalg.norm(difference.ravel())
        / max(np.linalg.norm(reference.astype(np.float64).ravel()), 1e-30)
    )


def log_probabilities(logits):
    shifted = logits.astype(np.float64) - logits.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def logit_metrics(actual, reference):

    # Both arrays contain the guided logits before top-k filtering or sampling.
    observed = log_probabilities(actual)
    expected = log_probabilities(reference)
    kl = (np.exp(expected) * (expected - observed)).sum(axis=-1).mean()
    same = actual.argmax(axis=-1) == reference.argmax(axis=-1)
    return dict(
        relative_l2=relative_l2(actual, reference),
        kl=float(kl),
        top1=float(same.mean()),
        agreements=int(same.sum()),
        tokens=same.size,
    )


def psnr(image, reference):
    mse = np.square(image.astype(np.float64) - reference).mean()
    return float(-10 * np.log10(max(mse, 1e-20)))


class LPIPSAlex:
    """Measure saved-image perceptual distance with LPIPS v0.1/AlexNet."""

    def __init__(self):
        try:
            import lpips
            import torch
        except ImportError as error:
            raise RuntimeError(
                "LPIPS requires the evaluation dependencies: "
                "pip install -e '.[evaluation]'"
            ) from error
        self.torch = torch
        self.model = lpips.LPIPS(net="alex", verbose=False).eval()

    def __call__(self, image, reference):

        # Match the PNGs written below so the JSON metric describes the exact
        # images a reader sees and copies from the evaluation artifacts.
        def tensor(array):
            rgb8 = (np.clip(array, 0, 1) * 255).astype(np.uint8)
            value = self.torch.from_numpy(rgb8).to(self.torch.float32) / 255
            return value * 2 - 1

        with self.torch.inference_mode():
            return float(self.model(tensor(image), tensor(reference)).item())


def compare(data, ref, perceptual=None):
    for key in ("ctx_tokens", "ctx_mask", "ctx_pos"):
        np.testing.assert_array_equal(data[key], ref[key], err_msg=key)

    def pair(key):
        actual, expected = data[key], ref[key]
        if (
            actual.shape != expected.shape
            or not np.isfinite(actual).all()
            or not np.isfinite(expected).all()
        ):
            raise ValueError(f"Invalid shape or nonfinite values for {key}")
        return actual, expected

    stages = []
    for k in range(14):
        for param in ("tau", "topk"):
            np.testing.assert_allclose(data[f"{param}_{k}"], ref[f"{param}_{k}"])
        stage = logit_metrics(*pair(f"logits_{k}"))
        if k < 13:
            stage["latent_relative_l2"] = relative_l2(*pair(f"fhat_{k}"))
            stage["next_input_relative_l2"] = relative_l2(*pair(f"next_{k}"))
        stages.append(stage)
    np.testing.assert_allclose(data["diff_cfg"], ref["diff_cfg"])
    actual, expected = pair("ctx_states")
    valid = ref["ctx_mask"].astype(bool)
    pixels, target = pair("image")
    decoder = data["decoder_image"]
    if decoder.shape != target.shape or not np.isfinite(decoder).all():
        raise ValueError("Invalid decoder-only image")
    tokens = sum(s["tokens"] for s in stages)
    result = dict(
        text_valid_relative_l2=relative_l2(actual[valid], expected[valid]),
        text_all_relative_l2=relative_l2(actual, expected),
        stages=stages,
        tokens=tokens,
        top1=sum(s["agreements"] for s in stages) / tokens,
        worst_logit_relative_l2=max(s["relative_l2"] for s in stages),
        diffusion_condition_relative_l2=relative_l2(*pair("diff_z")),
        diffusion_output_relative_l2=relative_l2(*pair("diff_out")),
        final_latent_relative_l2=relative_l2(*pair("fhat_final")),
        image_psnr_db=psnr(pixels, target),
        decoder_only_psnr_db=psnr(decoder, target),
    )
    if perceptual is not None:
        result["image_lpips_alex"] = perceptual(pixels, target)
        result["decoder_only_lpips_alex"] = perceptual(decoder, target)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True, choices=("cpu", "mps", "mlx"))
    parser.add_argument(
        "--ref",
        type=Path,
        required=True,
        help="Directory containing manifest.json and per-seed NPZ files.",
    )
    parser.add_argument("--model_path", type=Path, required=True)
    parser.add_argument("--text_model_path", type=Path, required=True)
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Directory for replay reports and decoded images.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Restart each scale with the recorded latent and next input.",
    )
    parser.add_argument(
        "--lpips",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Report LPIPS v0.1 with an AlexNet backbone (default: enabled).",
    )
    parser.add_argument(
        "--fastvar",
        action="store_true",
        help="Enable FastVAR token pruning (compare with a CUDA FastVAR trace).",
    )
    parser.add_argument(
        "--quant_bits",
        type=int,
        choices=(0, 4, 8),
        default=0,
        help="MLX only: weight-only quantization of the transformer blocks.",
    )
    parser.add_argument(
        "--mlx-cache-limit-gb",
        type=float,
        default=2.0,
        help="Maximum free-buffer cache retained by MLX (default: %(default)s GB).",
    )
    args = parser.parse_args()
    if args.quant_bits and args.backend != "mlx":
        parser.error("--quant_bits applies to the MLX backend")
    manifest = json.loads((args.ref / "manifest.json").read_text())
    settings = dict(
        impl="fastvar" if args.fastvar else "upstream",
        batch=1,
        cfg=4.5,
        more_smooth=True,
        system_prompt=True,
        context_tokens=300,
    )
    for key, value in settings.items():
        if manifest[key] != value:
            parser.error(f"This replay expects {key}={value!r}")
    args.use_ema = args.use_llm_system_prompt = args.more_smooth = True
    args.cfg = manifest["cfg"]
    args.max_token_length = manifest["context_tokens"]
    perceptual = LPIPSAlex() if args.lpips else None
    match args.backend:
        case "cpu" | "mps":
            from eval.teacher_forcing_torch import TorchRunner

            runner = TorchRunner(args)
        case "mlx":
            from eval.teacher_forcing_mlx import MLXRunner

            runner = MLXRunner(args)

    args.out.mkdir(exist_ok=True, parents=True)
    mode = "strict" if args.strict else "accumulated"
    if args.fastvar:
        mode += "_fastvar"
    if args.quant_bits:
        mode += f"_w{args.quant_bits}"
    for run in manifest["runs"]:
        seed = run["seed"]
        with np.load(args.ref / f"{seed:03}.npz", allow_pickle=False) as trace:
            ref = dict(trace)
        data = runner.run(run["prompt"], seed, ref, args.strict)
        report = dict(
            backend=args.backend,
            strict=args.strict,
            fastvar=args.fastvar,
            prompt=run["prompt"],
            seed=seed,
            reference=str(args.ref),
            **compare(data, ref, perceptual),
        )
        stem = args.out / f"{seed:03}_{args.backend}_{mode}"
        stem.with_suffix(".json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        rgb = data["image"][0].transpose(1, 2, 0).astype(np.float32)
        Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).save(
            stem.with_suffix(".png")
        )
        print(stem.with_suffix(".json"), flush=True)


if __name__ == "__main__":
    main()
