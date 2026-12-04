"""Compare MLX prompt conditioning with the HART PyTorch MPS inference path."""

import argparse
from pathlib import Path
from itertools import product

import mlx.core as mx
import numpy as np
import torch

from hart.mlx_inference import TextEncoder
from hart.utils import encode_prompts, llm_system_prompt, load_text_model


def relative_l2(actual, expected):
    return np.linalg.norm(actual - expected) / max(np.linalg.norm(expected), 1e-12)


def main(path, max_relative_error):
    mlx_encoder = TextEncoder(path)
    mps_encoder = load_text_model(path, "mps")
    short = "A red fox in the snow"
    near_limit = "A quiet garden" + " tree" * 293
    pad = mlx_encoder.tokenizer.pad_token
    cases = (
        [short],
        [short, near_limit],
        ["Lanterns reflect in the water at dusk."],
        [""],
        ["", f"{pad} fox", f"fox{pad} cat"],
        [" tree" * 300],
    )
    with torch.inference_mode(), torch.autocast("mps", dtype=torch.float16):

        # The rotary tables should match the FP32 computation even when the rest of Qwen uses autocast.
        positions = torch.arange(439, device="mps")[None, :]
        embedding = mps_encoder.get_input_embeddings().weight
        with torch.autocast("mps", enabled=False):
            expected_tables = mps_encoder.rotary_emb(embedding, positions)
        actual_tables = mps_encoder.rotary_emb(embedding, positions)
        for actual, expected in zip(actual_tables, expected_tables, strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

        for prompts, use_system in product(cases, (False, True)):
            _, mask, pos, ref = encode_prompts(
                prompts,
                mps_encoder,
                mlx_encoder.tokenizer,
                300,
                llm_system_prompt,
                use_system,
            )
            encoded, positions = mlx_encoder(prompts, use_system)
            np.testing.assert_array_equal(np.array(positions), pos.cpu().numpy())
            actual = np.array(encoded.astype(mx.float32))
            expected = ref.float().cpu().numpy()
            valid = mask.cpu().numpy()
            for i, tokens in enumerate(valid):

                # Score real tokens and padding separately because HART consumes both.
                errors = {
                    "full": relative_l2(actual[i], expected[i]),
                    "valid": relative_l2(actual[i, tokens], expected[i, tokens]),
                    "pad": relative_l2(actual[i, ~tokens], expected[i, ~tokens]),
                }
                if not use_system and not tokens[0]:

                    # A leading pad has no visible key. Its error can be lost in the average over 300 slots.
                    before_first_token = ~np.logical_or.accumulate(tokens)
                    errors["no_key"] = relative_l2(
                        actual[i, before_first_token], expected[i, before_first_token]
                    )
                print(
                    f"batch={len(prompts)} system={use_system} tokens={tokens.sum()}",
                    " ".join(f"{name}={value:.6f}" for name, value in errors.items()),
                )
                for name, value in errors.items():
                    if not np.isfinite(value) or value > max_relative_error:
                        raise AssertionError(
                            f"{name} relative L2 {value:g} exceeds {max_relative_error:g}"
                        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text_model_path", type=Path, required=True)
    parser.add_argument("--max-relative-error", type=float, default=0.01)
    args = parser.parse_args()
    main(args.text_model_path, args.max_relative_error)
