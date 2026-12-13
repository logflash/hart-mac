#!/usr/bin/env python3
"""Local HART demo using native MLX, FastVAR, and 8-bit weights.

The pipeline is intentionally loaded on the first request. This makes the first
result a real cold-start measurement while later requests reuse the loaded model.
"""

import argparse
import gc
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import gradio as gr
import numpy as np
from PIL import Image

EXAMPLES = [
    "A small cactus with a happy face in the Sahara desert.",
    "An astronaut riding a horse on the moon, oil painting by Van Gogh.",
    "A lighthouse in a giant wave, origami style.",
]

OPTIMIZED = "Optimized · FastVAR + W8"
UNOPTIMIZED = "Unoptimized · FP16 (no FastVAR or W8)"
VARIANTS = {
    OPTIMIZED: {"fastvar": True, "quant_bits": 8},
    UNOPTIMIZED: {"fastvar": False, "quant_bits": 0},
}

CSS = """
.gradio-container {
    max-width: 1120px !important;
    margin: 0 auto !important;
}
.hero {
    padding: 1.25rem 0 0.5rem;
}
.hero h1 {
    font-size: clamp(2.2rem, 5vw, 4rem);
    line-height: 1.02;
    letter-spacing: -0.045em;
    margin: 0 0 0.7rem;
}
.hero p {
    color: var(--body-text-color-subdued);
    font-size: 1.08rem;
    max-width: 52rem;
}
.badges {
    display: flex;
    flex-wrap: wrap;
    gap: 0.55rem;
    margin: 1rem 0 1.4rem;
}
.badge {
    background: color-mix(in srgb, var(--primary-500) 12%, transparent);
    border: 1px solid color-mix(in srgb, var(--primary-500) 28%, transparent);
    border-radius: 999px;
    color: var(--body-text-color);
    font-size: 0.9rem;
    font-weight: 600;
    padding: 0.35rem 0.7rem;
}
.prompt-panel, .result-panel {
    border-radius: 18px !important;
}
.generate-button {
    min-height: 48px;
    font-weight: 600;
}
.status {
    color: var(--body-text-color-subdued);
    min-height: 2rem;
    padding-top: 0.25rem;
}
.status strong {
    color: var(--body-text-color);
}
footer { display: none !important; }
"""


class DemoRuntime:
    """Own the single large pipeline and serialize access to unified memory."""

    def __init__(self, cli_args: argparse.Namespace):
        self.cli_args = cli_args
        self.pipeline = None
        self.loaded_variant = None
        self.options = SimpleNamespace(
            model_path=cli_args.model_path,
            text_model_path=cli_args.text_model_path,
            max_token_length=300,
            use_ema=True,
            use_llm_system_prompt=True,
            cfg=4.5,
            more_smooth=True,
            seed=0,
            fastvar=True,
            quant_bits=8,
        )
        self.lock = threading.Lock()

    def _load(self, variant: str):
        """Load the requested variant, replacing an incompatible pipeline."""

        if variant not in VARIANTS:
            raise gr.Error(f"Unknown inference mode: {variant}")
        if self.pipeline is not None and self.loaded_variant == variant:
            return False, 0.0

        required_paths = (
            Path(self.options.model_path) / "config.json",
            Path(self.options.model_path).parent / "tokenizer" / "pytorch_model.bin",
            Path(self.options.text_model_path) / "config.json",
        )
        missing = [str(path) for path in required_paths if not path.is_file()]
        if missing:
            raise gr.Error("Missing local checkpoint file: " + missing[0])

        started = time.perf_counter()
        import mlx.core as mx

        from hart.mlx_inference import Pipeline

        # Retain only one checkpoint variant. Holding both the FP16 baseline and
        # the quantized pipeline would needlessly consume unified memory.
        if self.pipeline is not None:
            self.pipeline = None
            self.loaded_variant = None
            gc.collect()
            mx.clear_cache()

        settings = VARIANTS[variant]
        self.options.fastvar = settings["fastvar"]
        self.options.quant_bits = settings["quant_bits"]
        mx.set_cache_limit(int(self.cli_args.mlx_cache_limit_gb * 1_000_000_000))
        mx.clear_cache()
        self.pipeline = Pipeline(self.options)
        self.loaded_variant = variant
        return True, time.perf_counter() - started

    def generate(self, prompt: str, seed: float, variant: str, progress=gr.Progress()):
        """Generate one image and return it with cold-start timing metadata."""

        prompt = prompt.strip()
        if not prompt:
            raise gr.Error("Enter a prompt before generating an image.")

        with self.lock:
            progress(0.02, desc=f"Loading {variant}")
            request_started = time.perf_counter()
            cold, load_seconds = self._load(variant)

            self.options.seed = int(seed)
            progress(0.20, desc="Encoding prompt and generating image")
            generation_started = time.perf_counter()
            pixels = self.pipeline.generate([prompt], self.options)

            # MLX returns RGB in [0, 1]. Convert only after all queued Metal work
            # has completed so the image can be handed directly to Gradio.
            array = np.clip(np.array(pixels[0]), 0, 1)
            image = Image.fromarray((array * 255).astype(np.uint8), mode="RGB")
            generation_seconds = time.perf_counter() - generation_started
            total_seconds = time.perf_counter() - request_started

        if cold:
            setup = "load + W8 quantization" if variant == OPTIMIZED else "model load"
            status = (
                f'<div class="status"><strong>Cold result ready in {total_seconds:.2f} s</strong>'
                f" &nbsp;·&nbsp; {setup} {load_seconds:.2f} s"
                f" &nbsp;·&nbsp; generation {generation_seconds:.2f} s</div>"
            )
        else:
            status = (
                f'<div class="status"><strong>Result ready in {generation_seconds:.2f} s</strong>'
                f" &nbsp;·&nbsp; {variant} pipeline reused</div>"
            )
        return image, status


def build_demo(runtime: DemoRuntime) -> gr.Blocks:
    """Construct the local single-image demo."""

    with gr.Blocks(title="HART on Apple Silicon") as demo:
        gr.HTML("""
            <section class="hero">
              <h1>HART on Apple Silicon</h1>
              <p>Generate a 1024×1024 image locally with the native MLX port.
              Compare the optimized pipeline with an unoptimized FP16 baseline.</p>
              <div class="badges" aria-label="Active inference settings">
                <span class="badge">MLX</span>
                <span class="badge">FastVAR + W8</span>
                <span class="badge">FP16 baseline</span>
                <span class="badge">Seeded generation</span>
              </div>
            </section>
            """)

        with gr.Row(equal_height=False):
            with gr.Column(scale=5, min_width=320, elem_classes="prompt-panel"):
                prompt = gr.Textbox(
                    label="Prompt",
                    placeholder="Describe the image you want to generate…",
                    lines=5,
                    max_lines=8,
                    max_length=2000,
                    autofocus=True,
                )
                variant = gr.Radio(
                    choices=[OPTIMIZED, UNOPTIMIZED],
                    value=OPTIMIZED,
                    label="Inference mode",
                )
                seed = gr.Number(label="Seed", value=0, precision=0, minimum=0)
                generate_button = gr.Button(
                    "Generate image", variant="primary", elem_classes="generate-button"
                )
                gr.Examples(
                    examples=EXAMPLES, inputs=prompt, label="HART paper prompts"
                )

            with gr.Column(scale=7, min_width=420, elem_classes="result-panel"):
                image = gr.Image(
                    label="Generated image",
                    type="pil",
                    format="png",
                    height=620,
                    buttons=["download", "fullscreen"],
                    interactive=False,
                )
                status = gr.HTML(
                    '<div class="status">The first generation will cold-load the selected pipeline.</div>'
                )

        event_options = dict(
            fn=runtime.generate,
            inputs=[prompt, seed, variant],
            outputs=[image, status],
            show_progress="full",
            concurrency_limit=1,
            concurrency_id="hart-generation",
        )
        generate_button.click(**event_options, api_name="generate")
        prompt.submit(**event_options, api_visibility="private")

    return demo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Local cold-start demo for HART with MLX + FastVAR + W8."
    )
    parser.add_argument(
        "--model-path",
        default="models/hart-0.7b-1024px/llm",
        help="Path to the HART llm checkpoint directory.",
    )
    parser.add_argument(
        "--text-model-path",
        default="models/Qwen2-VL-1.5B-Instruct",
        help="Path to the Qwen2-VL text encoder.",
    )
    parser.add_argument(
        "--mlx-cache-limit-gb",
        type=float,
        default=2.0,
        help="Maximum MLX reusable-buffer cache in decimal GB (default: %(default)s).",
    )
    parser.add_argument("--server-name", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument(
        "--share", action="store_true", help="Create a temporary Gradio share URL."
    )
    args = parser.parse_args()
    if args.mlx_cache_limit_gb < 0:
        parser.error("--mlx-cache-limit-gb cannot be negative")
    return args


def main() -> None:
    args = parse_args()
    runtime = DemoRuntime(args)
    demo = build_demo(runtime)
    demo.queue(max_size=8, default_concurrency_limit=1).launch(
        server_name=args.server_name,
        server_port=args.port,
        share=args.share,
        show_error=True,
        footer_links=[],
        theme=gr.themes.Base(primary_hue="blue", neutral_hue="slate"),
        css=CSS,
    )


if __name__ == "__main__":
    main()
