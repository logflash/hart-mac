"""Figures of the report's appendix, from the committed results (no GPU needed; needs numpy and matplotlib).

    python scripts/report_figures.py        # -> docs/figures/error_per_scale.{pdf,png}, docs/figures/roofline_report.{pdf,png}
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import roofline  # noqa: E402

OUT = ROOT / "docs/figures"
INK, MUTED, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
SIDES = [1, 2, 3, 4, 5, 7, 9, 12, 16, 21, 27, 36, 48, 64]
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 9, "pdf.fonttype": 42, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})


def clean(ax):
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.minorticks_off()
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#b5b5b5")


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=220)


def replay_error(mode):
    runs = [json.loads((ROOT / f"results/m4pro/teacher_forcing/cuda_fp16/{p:03d}_{mode}.json").read_text())
            for p in range(4)]
    return 100 * np.mean([[s["relative_l2"] for s in r["stages"]] for r in runs], 0)


def error_per_scale():
    budget = json.loads((ROOT / "results/cuda/crosscheck/cuda_fp32__cuda_fp16_strict.json").read_text())
    budget = 100 * np.mean([[x["rel"] for x in r["logits"]] for r in budget["rows"]], 0)
    x = np.arange(14)
    fig, ax = plt.subplots(figsize=(5.5, 2.7))
    ports = (("mps", BLUE, "o", "MPS"), ("mlx", ORANGE, "s", "MLX"))
    for port, color, marker, name in ports:
        ax.plot(x, replay_error(port + "_accumulated"), "-" + marker, color=color, lw=1.6, ms=4.6, mec="white", mew=.6,
                label=name + ", accumulated")
    for port, color, marker, name in ports:
        ax.plot(x, replay_error(port + "_strict"), "--" + marker, color=color, lw=1.3, ms=4.6, mfc="white", mec=color,
                mew=1.1, label=name + ", strict")
    ax.plot(x, budget, color=MUTED, lw=1.5, ls=(0, (1.2, 1.2)), label="Rounding budget", zorder=1)
    ax.set_yscale("log")
    ax.set_ylim(.1, 300)
    ax.set_yticks([.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    ax.set_xticks(x, [str(s) for s in SIDES])
    ax.set_xlabel("Scale (side of the token grid)")
    ax.set_ylabel("Relative error of the logits (%)")
    ax.grid(axis="y", color="#e6e6e6", lw=.6)
    clean(ax)
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=1, loc="upper left", fontsize=8.5,
              handlelength=2.8, labelspacing=.25, borderaxespad=0, borderpad=.15)
    fig.tight_layout(pad=.3)
    save(fig, "error_per_scale")


def roofline_figure():
    peak = json.loads((ROOT / "results/matmul_peak.json").read_text())
    compute, bandwidth = peak["fp16_tflops"], peak["bandwidth_gbs"]
    ridge = compute * 1e3 / bandwidth
    fig, ax = plt.subplots(figsize=(5.5, 3.0))
    ax.plot([.1, ridge], [.1 * bandwidth / 1e3, compute], color=INK, lw=1.6, ls=(0, (4, 1.5)),
            label=f"Memory bandwidth limit ({bandwidth:.0f} GB/s)")
    ax.plot([ridge, 1e5], [compute, compute], color=INK, lw=1.6, label=f"Compute limit ({compute:.1f} TFLOPS)")
    for variant, bytes_per_weight, name, color, marker in (
            ("mlx_fp16", 2., "MLX, fp16", BLUE, "o"), ("mlx_fp16_w4", 4.5 / 8, "MLX, 4-bit weights (W4)", ORANGE, "s")):
        seconds = roofline.per_scale(variant)
        flops = [2 * roofline.transformer_scale_macs(i) for i in range(14)]
        intensity = [f / roofline.bytes_lower_bound(i, bytes_per_weight) for i, f in enumerate(flops)]
        tflops = [f / t / 1e12 for f, t in zip(flops, seconds)]
        hollow = variant.endswith("w4")
        ax.plot(intensity[1:], tflops[1:], "-" + marker, color=color, lw=1.1, ms=5, mfc="white" if hollow else color,
                mec=color if hollow else "white", mew=1.1 if hollow else .6, label=name, zorder=3 if hollow else 4)
        if hollow:
            continue
        for x, y, side in zip(intensity, tflops, SIDES):
            label = rf"${side}\times{side}$"
            if side == 64:
                ax.annotate(label, (x, y), xytext=(x, 8.6), ha="center", fontsize=7.5, color=MUTED,
                            arrowprops=dict(arrowstyle="-", color=MUTED, lw=.6, shrinkA=1, shrinkB=3))
            elif side == 2:
                ax.annotate(label, (x, y), textcoords="offset points", xytext=(1, -11), ha="center", fontsize=7.5,
                            color=MUTED)
            elif side in (3, 4, 9, 16):
                ax.annotate(label, (x, y), textcoords="offset points", xytext=(-4, 4), ha="right", fontsize=7.5,
                            color=MUTED)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1, 1.5e4)
    ax.set_ylim(.5, 11)
    ax.set_yticks([.5, 1, 2, 5, 10], ["0.5", "1", "2", "5", "10"])
    ax.set_xticks([1, 10, 100, 1000, 10000], ["1", "10", "100", "1,000", "10,000"])
    ax.set_xlabel("Arithmetic intensity (FLOPs per byte read)")
    ax.set_ylabel("Measured TFLOPS")
    ax.grid(color="#e6e6e6", lw=.6)
    clean(ax)
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=1, loc="lower right", fontsize=8.5,
              handlelength=2.6, labelspacing=.25)
    fig.tight_layout(pad=.3)
    save(fig, "roofline_report")


if __name__ == "__main__":
    error_per_scale()
    roofline_figure()
