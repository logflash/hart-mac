"""Side-by-side comparison figure of the HART paper Figures 11-12 prompts across configurations.

  python -m paper_figs.make_figure            # every configuration folder present in results/paper_figs
  python -m paper_figs.make_figure --columns paper_hart cuda_fp16_half_offload cuda_fp16_half_fastvar_offload mlx_fp16

A configuration folder is any results/paper_figs/<name>/ holding run.json and <id>.png for the ten prompts (CUDA:
paper_figs/generate_cuda.py, Mac: paper_figs/generate_mac.py), plus paper_hart/ (the paper's own panels,
paper_figs/extract_paper.py). Default column order: paper_figs/prompts.py ORDER (paper, CUDA HART, CUDA + FastVAR, MPS, MLX), others after. Each generated tile
is annotated with that image's median end-to-end latency from run.json.

Writes results/paper_figs/comparison.png (all ten prompts) and comparison_fig11.png / comparison_fig12.png.
"""
import argparse
import json
import os
import textwrap

from PIL import Image, ImageDraw, ImageFont

from paper_figs.prompts import OUT, PROMPTS, order_key

TITLES = {
    "paper_hart": "HART paper figure\n(authors' image; seed n/a)",
    "cuda_fp16_half_offload": "Official CUDA HART\n(RTX 4070 Laptop, fp16)",
    "cuda_fp16_half_fastvar_offload": "Official CUDA HART + FastVAR\n(RTX 4070 Laptop, fp16)",
    "mlx_fp16": "MLX HART (fp16)",
    "mlx_fp16_fastvar": "MLX HART + FastVAR (fp16)",
    "torch_mps_fp16": "PyTorch MPS HART\n(fp16 autocast)",
    "torch_mps_fp16_fastvar": "PyTorch MPS HART + FastVAR\n(fp16 autocast)",
}


def font(size, bold=False):
    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf" % ("-Bold" if bold else ""),
              "/System/Library/Fonts/Supplemental/Arial%s.ttf" % (" Bold" if bold else ""),
              "/System/Library/Fonts/Helvetica.ttc", "/Library/Fonts/Arial.ttf"):
        if os.path.exists(f):
            return ImageFont.truetype(f, size)
    return ImageFont.load_default(size)


def columns_present():
    names = []
    for n in sorted(os.listdir(OUT)):
        d = os.path.join(OUT, n)
        if not os.path.isdir(d):
            continue
        if n == "paper_hart" or os.path.exists(os.path.join(d, "run.json")):
            names.append(n)
    return sorted(names, key=order_key)


def tile_path(col, pid):
    for ext in ("png", "jpg"):
        p = os.path.join(OUT, col, f"{pid}.{ext}")
        if os.path.exists(p):
            return p
    return None


def latencies(col):
    p = os.path.join(OUT, col, "run.json")
    if not os.path.exists(p):
        return {}, None
    run = json.load(open(p, encoding="utf-8"))
    lat = {r["id"]: r["latency_s"]["total"] for r in run.get("images", [])}
    return lat, run.get("summary_median_over_prompts_s", {}).get("total")


def build(cols, prompts, path, tile=300):
    label_w, head_h, gap, foot_h = 270, 64, 6, 54
    W = label_w + len(cols) * (tile + gap)
    H = head_h + len(prompts) * (tile + gap) + foot_h
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    f_head, f_lab, f_id, f_lat, f_foot = font(15, True), font(14), font(15, True), font(16, True), font(13)
    lats = {c: latencies(c) for c in cols}
    for j, c in enumerate(cols):
        x = label_w + j * (tile + gap)
        title = TITLES.get(c, c)
        med = lats[c][1]
        if med:
            title += f"\nmedian {med:.2f} s / image"
        d.multiline_text((x + 4, 4), title, font=f_head, fill="black", spacing=2)
    for i, p in enumerate(prompts):
        y = head_h + i * (tile + gap)
        d.text((8, y + 4), f"Fig. {p['figure']}, ex. {p['example']} (seed {p['seed']})", font=f_id, fill="black")
        d.multiline_text((8, y + 28), "\n".join(textwrap.wrap(p["prompt"], 34)[:12]), font=f_lab, fill="#333333",
                         spacing=3)
        for j, c in enumerate(cols):
            x = label_w + j * (tile + gap)
            tp = tile_path(c, p["id"])
            if tp is None:
                d.rectangle([x, y, x + tile, y + tile], outline="#999999")
                d.text((x + 10, y + tile // 2), "missing", font=f_lab, fill="#999999")
                continue
            im.paste(Image.open(tp).convert("RGB").resize((tile, tile), Image.LANCZOS), (x, y))
            t = lats[c][0].get(p["id"])
            if t:
                s = f"{t:.2f} s"
                bx = d.textbbox((0, 0), s, font=f_lat)
                d.rectangle([x + tile - bx[2] - 14, y + tile - bx[3] - 12, x + tile - 2, y + tile - 2], fill="black")
                d.text((x + tile - bx[2] - 8, y + tile - bx[3] - 8), s, font=f_lat, fill="white")
    d.multiline_text((8, H - foot_h + 6),
                     "Prompts verbatim from HART (arXiv:2410.10812v1) Figs. 11-12, caption-expanded where given; "
                     "1024x1024, cfg 4.5, more_smooth, 8 diffusion steps; seed = index in figure order.\n"
                     "Latency: median of timed repeats, end to end (incl. text encoder). The same seed does not give the "
                     "same image on different devices (different RNG streams).",
                     font=f_foot, fill="#333333", spacing=3)
    im.save(path, optimize=True)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--columns", nargs="*", default=None)
    ap.add_argument("--tile", type=int, default=300)
    a = ap.parse_args()
    cols = a.columns or columns_present()
    print("columns:", cols)
    print(build(cols, PROMPTS, os.path.join(OUT, "comparison.png"), a.tile))
    for fig in (11, 12):
        print(build(cols, [p for p in PROMPTS if p["figure"] == fig], os.path.join(OUT, f"comparison_fig{fig}.png"),
                    a.tile))


if __name__ == "__main__":
    main()
