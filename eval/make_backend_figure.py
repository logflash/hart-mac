"""Create the two-prompt CUDA/CPU/MPS/MLX comparison figure."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

BACKENDS = (
    ("CUDA", "cuda_paper16_seed0"),
    ("CPU", "cpu_paper16_seed0"),
    ("MPS", "mps_paper16_seed0"),
    ("MLX", "mlx_paper16_seed0_cache2gb"),
)
FONT_DIR = Path("/System/Library/Fonts/Supplemental")


def centered_text(draw, position, text, font, fill="#111111"):
    box = draw.textbbox((0, 0), text, font=font)
    width = box[2] - box[0]
    height = box[3] - box[1]
    draw.text(
        (position[0] - width / 2, position[1] - height / 2 - box[1]),
        text,
        font=font,
        fill=fill,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-root", type=Path, default=Path("results/quality_benchmark")
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/figures/hart_backend_samples_2x4.png"),
    )
    parser.add_argument(
        "--rows",
        type=int,
        nargs=2,
        default=(0, 2),
        metavar=("FIRST", "SECOND"),
        help="Zero-based prompt indices from the matched test (default: 0 2).",
    )
    args = parser.parse_args()

    manifest_path = args.results_root / BACKENDS[0][1] / "manifest.json"
    prompts = json.loads(manifest_path.read_text())["prompts"]
    selected = [prompts[index] for index in args.rows]

    tile = 512
    margin = 30
    gutter = 18
    header_height = 82
    prompt_height = 78
    row_gap = 24
    width = 2 * margin + 4 * tile + 3 * gutter
    height = header_height + 2 * (prompt_height + tile) + row_gap + margin
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    heading = ImageFont.truetype(str(FONT_DIR / "Arial Bold.ttf"), 42)
    prompt_label = ImageFont.truetype(str(FONT_DIR / "Arial Bold.ttf"), 28)
    prompt_text = ImageFont.truetype(str(FONT_DIR / "Arial.ttf"), 29)

    for column, (label, _) in enumerate(BACKENDS):
        x = margin + column * (tile + gutter) + tile / 2
        centered_text(draw, (x, header_height / 2), label, heading)

    for row, record in enumerate(selected):
        prompt_y = header_height + row * (prompt_height + tile + row_gap)
        image_y = prompt_y + prompt_height
        label = f"Prompt {row + 1}:"
        label_box = draw.textbbox((0, 0), label, font=prompt_label)
        text_y = prompt_y + prompt_height / 2
        draw.text(
            (margin, text_y - (label_box[3] - label_box[1]) / 2 - label_box[1]),
            label,
            font=prompt_label,
            fill="#111111",
        )
        prompt_x = margin + label_box[2] - label_box[0] + 14
        prompt = f"“{record['prompt']}”"
        prompt_box = draw.textbbox((0, 0), prompt, font=prompt_text)
        draw.text(
            (
                prompt_x,
                text_y - (prompt_box[3] - prompt_box[1]) / 2 - prompt_box[1],
            ),
            prompt,
            font=prompt_text,
            fill="#222222",
        )

        draw.line(
            (margin, image_y - 1, width - margin, image_y - 1),
            fill="#D8D8D8",
            width=2,
        )
        for column, (_, directory) in enumerate(BACKENDS):
            source = args.results_root / directory / "images" / record["file"]
            image = Image.open(source).convert("RGB")
            image = image.resize((tile, tile), Image.Resampling.LANCZOS)
            x = margin + column * (tile + gutter)
            canvas.paste(image, (x, image_y))
            draw.rectangle(
                (x, image_y, x + tile - 1, image_y + tile - 1),
                outline="#B8B8B8",
                width=2,
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output, dpi=(300, 300), optimize=True)
    print(args.output)


if __name__ == "__main__":
    main()
