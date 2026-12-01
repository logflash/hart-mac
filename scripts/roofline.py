"""Roofline of HART's 14 transformer scales on the Apple GPU (MLX), from existing measurements only.

  .venv/bin/python scripts/roofline.py        # -> docs/figures/roofline.pdf, docs/figures/roofline.jpg

Roofs: the measured fp16 matmul peak and copy bandwidth (results/matmul_peak.json, bench/matmul_peak.py).
Points: one per scale; FLOPs = 2 x the analytic MACs of bench/macs.py (both CFG sequences, attention, head);
achieved TFLOPS = FLOPs / measured per-scale latency (results/v2/bench_repro.jsonl, MLX fp16 and W4).
Bytes = a *lower bound* on DRAM traffic: the transformer weights read once per scale (fp16, or 4-bit + group scales for
W4) plus the KV cache read by attention (K and V, both CFG sequences, fp16). Real traffic is higher (activations), so
the true intensity is lower than plotted; the conclusion (large scales far right of the ridge point) holds even at 10x
the traffic.
"""
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from bench.macs import FFN, HEAD_PER_TOKEN, LIN_PER_TOKEN, transformer_scale_macs  # noqa: E402
from bench.hart_dims import C, CTX, DEPTH, PATCH_NUMS  # noqa: E402

R = os.path.join(ROOT, "results")


def per_scale(variant):
    for line in open(os.path.join(R, "v2", "bench_repro.jsonl")):
        r = json.loads(line)
        if r["variant"] == variant:
            return r["per_scale_median"] + [r["stages"]["final_scale"]["median"]]
    raise KeyError(variant)


def bytes_lower_bound(si, weight_bytes_per_param):
    weights = (DEPTH * LIN_PER_TOKEN + HEAD_PER_TOKEN) * weight_bytes_per_param
    kv = CTX + sum(p * p for p in PATCH_NUMS[1:si + 1]) if si > 0 else CTX
    kv_read = 2 * kv * C * DEPTH * 2 * 2  # K and V, 2 CFG sequences, fp16
    return weights + kv_read


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    peak = json.load(open(os.path.join(R, "matmul_peak.json")))
    P, BW = peak["fp16_tflops"] * 1e12, peak["bandwidth_gbs"] * 1e9
    ridge = P / BW
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    xs = [10 ** (i / 20) for i in range(0, 101)]  # 1 .. 1e5 FLOP/byte
    ax.plot(xs, [min(P, x * BW) / 1e12 for x in xs], color="#333", lw=1.4)
    ax.text(1.15, 1.9, f"memory bandwidth\n{peak['bandwidth_gbs']:.0f} GB/s (measured)", fontsize=7, color="#333")
    ax.text(1.15, P / 1e12 * 1.12, f"fp16 matmul peak {P / 1e12:.1f} TFLOPS (measured)", fontsize=7, color="#333")
    ax.axvline(ridge, ls=":", lw=0.8, color="#888")
    ax.text(ridge * 1.05, 0.32, f"ridge {ridge:.0f} FLOP/B", fontsize=6.5, color="#666", rotation=90, va="bottom")
    series = [("mlx_fp16", 2.0, "MLX fp16", "#2b6cb0", "o", "full"),
              ("mlx_fp16_w4", 4.5 / 8, "MLX W4 weights (4-bit + scales)", "#dd6b20", "s", "none")]
    out = {}
    for var, bpp, lab, col, mk, fill in series:
        t = per_scale(var)
        pts = []
        for si, pn in enumerate(PATCH_NUMS):
            flops = 2 * transformer_scale_macs(si)
            ai = flops / bytes_lower_bound(si, bpp)
            pts.append((ai, flops / t[si] / 1e12, pn))
        out[var] = pts
        img = pts[1:]  # image scales 2..64; pts[0] is scale 1 together with the 300-token text context
        ax.plot([p[0] for p in img], [p[1] for p in img], ls="-", lw=0.6, color=col, alpha=0.5)
        ax.scatter([p[0] for p in img], [p[1] for p in img], s=22, marker=mk, label=lab, edgecolors=col,
                   facecolors=col if fill == "full" else "white", zorder=3, linewidths=1.0)
        ax.scatter([pts[0][0]], [pts[0][1]], s=30, marker="^", edgecolors=col,
                   facecolors=col if fill == "full" else "white", zorder=3, linewidths=1.0)
    for ai, tf, pn in out["mlx_fp16"]:
        if pn in (1, 2, 3, 4, 9, 16, 36, 64):
            if pn == 1:
                ax.annotate("scale 1 + 300 text tokens", (ai, tf), textcoords="offset points", xytext=(-10, -30),
                            fontsize=6.5, color="#2b6cb0", arrowprops=dict(arrowstyle="-", color="#2b6cb0", lw=0.6))
            else:
                ax.annotate(f"{pn}²", (ai, tf), textcoords="offset points",
                            xytext=(-16, 2) if pn in (2, 3) else (4, -10), fontsize=6.5, color="#2b6cb0")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1, 1e5)
    ax.set_ylim(0.3, 15)
    ax.set_xlabel("arithmetic intensity (FLOP per byte; bytes = weights + KV cache, a lower bound on traffic)",
                  fontsize=7)
    ax.set_ylabel("achieved TFLOPS (per scale)", fontsize=7.5)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.set_title("HART 1024px transformer scales, M4 Pro GPU (MLX): the small scales sit under the bandwidth roof,\n"
                 "the large scales (where the time goes) run at about 85% of the measured compute peak", fontsize=7.5)
    fig.tight_layout()
    os.makedirs(os.path.join(ROOT, "docs", "figures"), exist_ok=True)  # (upstream's assets/ is left alone)
    fig.savefig(os.path.join(ROOT, "docs", "figures", "roofline.pdf"))
    fig.savefig(os.path.join(ROOT, "docs", "figures", "roofline.jpg"), dpi=220, pil_kwargs={"quality": 88})
    plt.close(fig)
    for var in out:
        print(var, [(pn, round(ai), round(tf, 2)) for ai, tf, pn in out[var]])
    print("ridge", round(ridge, 1))


if __name__ == "__main__":
    main()
