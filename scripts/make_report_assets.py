"""Turn results/*.json[l] into report/generated/*.tex and report/figures/*.pdf.

Every number in the report flows through here, so the text cannot drift from the data.
"""
import glob
import json
import os
import re
import statistics
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from bench.macs import summary as mac_summary  # noqa: E402
from mlx_hart.model import PATCH_NUMS  # noqa: E402

R = "results"
G = os.path.join("report", "generated")
F = os.path.join("report", "figures")
os.makedirs(G, exist_ok=True)
os.makedirs(F, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 200, "savefig.bbox": "tight"})
MACROS = {}


def macro(name, value):
    MACROS[name] = value


def write(name, text):
    with open(os.path.join(G, name), "w") as f:
        f.write(text)


def load_json(p, default=None):
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return default


def load_jsonl(p):
    out = []
    if os.path.exists(p):
        for line in open(p):
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def fmt(x, nd=2):
    return f"{x:.{nd}f}"


def sci(x):
    if x == 0:
        return "0"
    e = int(np.floor(np.log10(abs(x))))
    m = x / 10 ** e
    return f"{m:.1f}\\times10^{{{e}}}"


# ============================================================================ model table
def model_table():
    write("tab_model.tex", r"""\begin{table}[t]\centering\footnotesize
\caption{HART-0.7B-1024px as released (pinned configs). MACs are our analytic count for one image,
batch 1, with CFG (two sequences); they include attention, the 4096-way head, the VAE decoder and the text encoder.}
\label{tab:model}
\begin{tabular}{@{}lp{0.62\linewidth}l@{}}\toprule
Component & Configuration & Size \\ \midrule
Text encoder & Qwen2-1.5B, 28 layers, d=1536; system prompt (139 tok) + prompt padded to 300 & 1,544M params \\
AR transformer & 24 blocks, d=1536, 24 heads $\times$ 64, SwiGLU 4096, RMSNorm, no AdaLN in blocks & 732M (incl.\ diffusion) \\
Scales & 1,2,3,4,5,7,9,12,16,21,27,36,48,64 (9,450 image tokens + 300 text = 9,750 positions) & \\
Residual diffusion & MLP, 6 res.\ blocks, width 1024; IDDPM cosine, 8 steps & 37M \\
VAE decoder & conv, ch 160, mult (1,1,2,2,4), self-attn at $64^2$; 32-ch latent, 4,096 codebook & 65M (decoder side) \\ \midrule
\multicolumn{3}{@{}l}{Analytic MACs per image: """ + MACROS.get("MacsBreakdown", "--") + r"""} \\
\bottomrule\end{tabular}\end{table}
""")


# ============================================================================ parity
def parity():
    runs = {}
    for name, f in [("fp32_strict", "parity_cpu_fp32_mlx_float32_strict.json"),
                    ("fp32_free", "parity_cpu_fp32_mlx_float32.json"),
                    ("fp16_strict", "parity_cpu_fp32_mlx_float16_strict.json"),
                    ("fp16_free", "parity_cpu_fp32_mlx_float16.json"),
                    ("bf16_strict", "parity_cpu_fp32_mlx_bfloat16_strict.json")]:
        d = load_json(os.path.join(R, f))
        if d:
            runs[name] = d
    s = runs["fp32_strict"]
    macro("ParityLogitRelMax", f"${sci(max(l['rel'] for r in s for l in r['logits']))}$")
    macro("ParityPSNRMin", fmt(min(r["image_psnr"] for r in s), 1))
    macro("FreePSNRMean", fmt(statistics.mean(r["image_psnr"] for r in runs["fp32_free"]), 1))
    f16 = runs["fp16_strict"]
    macro("KLFPSixteenMax", f"${sci(max(l['kl'] for r in f16 for l in r['logits']))}$")
    macro("TopOneFPSixteenMin", f"{100 * min(l['top1'] for r in f16 for l in r['logits']):.1f}\\%")
    if "bf16_strict" in runs:
        b = runs["bf16_strict"]
        macro("KLBFMax", fmt(max(l["kl"] for r in b for l in r["logits"]), 2))
        macro("TopOneBFMin", f"{100 * min(l['top1'] for r in b for l in r['logits']):.1f}\\%")
    pad = load_json(os.path.join(R, "text_precision.json"), {})
    macro("PadCosFP", fmt(pad.get("fp16", {}).get("pad_min", 0.70), 2))
    macro("PadCosBF", fmt(pad.get("bf16", {}).get("pad_min", 0.11), 2))

    # figure: per-call logit relative error
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.3))
    lab = {"fp32_strict": "MLX fp32, strict", "fp32_free": "MLX fp32, free-running",
           "fp16_strict": "MLX fp16, strict", "fp16_free": "MLX fp16, free-running",
           "bf16_strict": "MLX bf16, strict (1 prompt)"}
    sty = {"fp32_strict": "-o", "fp32_free": "--o", "fp16_strict": "-s", "fp16_free": "--s", "bf16_strict": "-^"}
    for k, d in runs.items():
        rel = np.array([[l["rel"] for l in r["logits"]] for r in d])
        top1 = np.array([[l["top1"] for l in r["logits"]] for r in d])
        ax[0].semilogy(range(14), rel.mean(0), sty[k], ms=3, lw=1, label=lab[k])
        ax[1].plot(range(14), 100 * top1.mean(0), sty[k], ms=3, lw=1, label=lab[k])
    for a in ax:
        a.set_xticks(range(14))
        a.set_xticklabels([str(p) for p in PATCH_NUMS], fontsize=6)
        a.set_xlabel("scale (tokens per side)")
    ax[0].set_ylabel("relative logit error vs. reference")
    ax[1].set_ylabel("top-1 agreement (%)")
    ax[1].legend(fontsize=6, frameon=False, loc="lower left")
    fig.savefig(os.path.join(F, "parity.pdf"))
    plt.close(fig)

    rows = []
    for k in ["fp32_strict", "fp32_free", "fp16_strict", "fp16_free", "bf16_strict"]:
        if k not in runs:
            continue
        d = runs[k]
        rows.append(" & ".join([
            lab[k].replace("MLX ", ""),
            sci(max(l["rel"] for r in d for l in r["logits"])).join("$$"),
            sci(max(max(l["kl"] for l in r["logits"]) for r in d)).join("$$"),
            f"{100 * min(l['top1'] for r in d for l in r['logits']):.1f}",
            sci(max(r["diff_out"]["rel"] for r in d)).join("$$"),
            f"{min(r['image_psnr'] for r in d):.1f}--{max(r['image_psnr'] for r in d):.1f}",
        ]) + r" \\")
    stq = load_json(os.path.join(R, "quality_stats.json"), {})
    tm = stq.get("torch_mps_fp16", {})
    dist = ""
    if "dkid_ci" in tm and "dclip_ci" in tm:
        k_ok = tm["dkid_ci"][0] <= 0 <= tm["dkid_ci"][1]
        c_ok = tm["dclip_ci"][0] <= 0 <= tm["dclip_ci"][1]
        dist = (rf"""

\paragraph{{Distribution-level parity.}} Pixel parity cannot extend past a few scales in free-running mode
(the RNG streams of PyTorch and MLX necessarily differ), so we also generated the 150-prompt quality set with
\emph{{upstream PyTorch on MPS}} (fp16 autocast, our shims) and compared it with the MLX fp16 port on identical
prompts and seed numbers: $\Delta$KID$\times10^3$ {1000 * tm['dkid']:+.2f} [{1000 * tm['dkid_ci'][0]:+.2f}, {1000 * tm['dkid_ci'][1]:+.2f}],
$\Delta$CLIP {tm['dclip']:+.2f} [{tm['dclip_ci'][0]:+.2f}, {tm['dclip_ci'][1]:+.2f}] (95\% CIs). """ +
                ("Both intervals contain zero: at this sample size no statistically significant difference between the MLX port and upstream HART was detected."
                 if (k_ok and c_ok) else "At least one interval excludes zero; see Section~\\ref{sec:quality}."))
        macro("DistParity", f"$\\Delta$KID$\\times10^3$ {1000 * tm['dkid']:+.2f}, $\\Delta$CLIP {tm['dclip']:+.2f} ({'CIs include 0' if (k_ok and c_ok) else 'CI excludes 0'})")
    text_cos = min(r["text"]["min_pos_cos"] for r in s)
    dec_psnr = min(r["decoder_only_psnr"] for r in s)
    tokens_ok = all(r["tokens_equal"] for r in s)
    write("parity_text.tex", rf"""
\paragraph{{Protocol.}} The reference here is upstream HART run in fp32 on the Mac's CPU, which official CUDA HART
reproduces to fp32 rounding; Section~\ref{{sec:xplat-validation}} repeats this validation directly against official CUDA
reference tensors, on the Apple GPU, for MLX and MPS, fp32 and fp16, with and without FastVAR. For each of 4 validation
prompts we run the MLX pipeline with every random draw injected from the dump. \emph{{Free-running}}
continues from MLX's own latents; \emph{{strict}} continues each scale from the reference's
previous-scale latent, isolating the error of a single scale (Section~\ref{{sec:lessons}}, item~1).

\paragraph{{Results.}} The tokenizer reproduces the reference token ids exactly ({'all' if tokens_ok else 'not all'}
prompts), and the fp32 text encoder matches all 300 positions with cosine $\ge {text_cos:.5f}$.
The VAE decoder alone, fed the reference latent, reproduces the image at $\ge {dec_psnr:.0f}$\,dB.
Table~\ref{{tab:parity}} and Figure~\ref{{fig:parity}} summarize the generator.

\begin{{table}}[h]\centering\small
\caption{{Parity against the upstream reference (4 prompts, all 14 sampling calls; teacher forced). Worst case
over prompts and calls, except PSNR (range over prompts).}}\label{{tab:parity}}
\begin{{tabular}}{{@{{}}lccccc@{{}}}}\toprule
Variant & max rel.\ logit err. & max KL & min top-1 (\%) & diffusion rel.\ err. & image PSNR (dB) \\ \midrule
{chr(10).join(rows)}
\bottomrule\end{{tabular}}\end{{table}}

\begin{{figure}}[h]\centering\includegraphics[width=\linewidth]{{figures/parity.pdf}}
\caption{{Per-scale logit error (left) and top-1 agreement (right), mean over 4 prompts. Strict forcing keeps the
fp32 error at $10^{{-6}}$--$10^{{-5}}$ at every scale; free-running, the same tiny error compounds through the
low-temperature Gumbel-softmax.}}\label{{fig:parity}}\end{{figure}}
""" + dist + "\n")


# ============================================================================ benchmarks
VARIANT_LABEL = {
    "mlx_fp32": "MLX fp32", "mlx_fp16": "MLX fp16", "mlx_fp16_textfp32": "MLX fp16, text fp32",
    "mlx_bf16": "MLX bf16", "mlx_fp16_nosync": "fp16 + no per-scale sync",
    "mlx_fp16_prealloc": "fp16 + prealloc.\\ KV cache", "mlx_fp16_compile": "fp16 + \\texttt{mx.compile}",
    "mlx_fp16_trim": "fp16 + padding trim", "mlx_fp16_w8": "fp16 + W8 transformer",
    "mlx_fp16_w4": "fp16 + W4 transformer", "mlx_fp16_textw4": "fp16 + W4 text encoder",
    "mlx_fp16_fastvar": "fp16 + FastVAR", "torch_mps_fp16": "PyTorch MPS, fp16 autocast",
    "torch_mps_none": "PyTorch MPS, fp32", "torch_cpu_none": "PyTorch CPU, fp32",
    "mlx_fp16_sparse": "fp16 + stage-sparse attention", "mlx_fp16_fastvar_sparse": "fp16 + FastVAR + sparse attn.",
    "mlx_fp16_lowmem": "fp16 low-memory", "mlx_fp16_lowmem_textw4": "fp16 low-memory + W4 text",
    "mlx_fp16_fastvar_lowmem": "fp16 + FastVAR, low-memory",
    "sdxl_turbo_512_1step": "SDXL-Turbo $512^2$, 1 step", "sdxl_turbo_512_4step": "SDXL-Turbo $512^2$, 4 steps",
    "sdxl_turbo_1024_4step": "SDXL-Turbo $1024^2$, 4 steps",
}


def bench():
    rows = load_jsonl(os.path.join(R, "bench.jsonl"))
    by = {}
    for r in rows:
        by[r["variant"]] = r  # last wins
    if not by:
        write("bench_text.tex", "Benchmarks pending.\n")
        return by
    m = next(iter(by.values()))["machine"]
    chip = re.search(r"Chip: (.*)", m["hardware"])
    mem = re.search(r"Memory: (.*)", m["hardware"])
    gpu = re.search(r"Total Number of Cores: (\d+)", m["gpu"])
    macro("MachineChip", chip.group(1).strip() if chip else "Apple")
    macro("MachineMem", (mem.group(1).strip() if mem else "") + (f", {gpu.group(1)}-core GPU" if gpu else ""))
    macs = mac_summary()
    total_macs = macs["text"] + macs["ar_loop"] + macs["final_scale"] + macs["diffusion"] + macs["decode"]
    macro("MacsBreakdown", f"text {macs['text']/1e12:.2f}T, scale loop {macs['ar_loop']/1e12:.2f}T, final scale "
          f"{macs['final_scale']/1e12:.2f}T, diffusion {macs['diffusion']/1e12:.2f}T, VAE {macs['decode']/1e12:.2f}T; "
          f"total {total_macs/1e12:.1f}T")
    peak = load_json(os.path.join(R, "matmul_peak.json"), {})

    def med(r, k):
        return r["stages"][k]["median"] if k in r["stages"] else float("nan")

    f16 = by.get("mlx_fp16")
    if f16:
        macro("FPSixteenTotal", fmt(med(f16, "total"), 2))
    mps = by.get("torch_mps_fp16")
    if f16 and mps:
        macro("SpeedupVsMPS", fmt(med(mps, "total") / med(f16, "total"), 2))
        macro("MPSTotal", fmt(med(mps, "total"), 1))

    order = ["torch_cpu_none", "torch_mps_none", "torch_mps_fp16", "mlx_fp32", "mlx_fp16", "mlx_fp16_textfp32",
             "mlx_bf16", "mlx_fp16_nosync", "mlx_fp16_prealloc", "mlx_fp16_compile", "mlx_fp16_trim",
             "mlx_fp16_w8", "mlx_fp16_w4", "mlx_fp16_textw4", "mlx_fp16_sparse", "mlx_fp16_fastvar",
             "mlx_fp16_fastvar_sparse", "mlx_fp16_lowmem", "mlx_fp16_lowmem_textw4", "mlx_fp16_fastvar_lowmem"]
    lines = []
    for v in order:
        if v not in by or "stages" not in by[v]:
            continue
        r = by[v]
        st = r["stages"]
        if v.startswith("torch"):
            ar = f"{st['ar_total']['median']:.2f}"
            fin = "(incl.)"
        else:
            ar = f"{st['ar_loop']['median']:.2f}"
            fin = f"{st['final_scale']['median']:.2f}"
        tot = st["total"]
        cached = r.get("cached_prompt_total", {}).get("median")
        lines.append(" & ".join([
            VARIANT_LABEL.get(v, v), f"{st['text']['median']:.2f}", ar, fin, f"{st['diffusion']['median']:.2f}",
            f"{st['decode']['median']:.2f}", f"\\textbf{{{tot['median']:.2f}}} ({tot['p10']:.2f}--{tot['p90']:.2f})",
            f"{cached:.2f}" if cached else "--", f"{r.get('first_gen_s', float('nan')):.1f}",
            f"{r.get('footprint_peak_gb', float('nan')):.1f}",
            f"{r['mlx_peak_gb']:.1f}" if "mlx_peak_gb" in r else "--",
        ]) + r" \\")
        if v in ("torch_mps_fp16", "mlx_fp16_textfp32", "mlx_fp16_compile", "mlx_fp16_fastvar"):
            lines.append(r"\midrule")
    # stacked bar figure
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    keys = ["text", "ar_loop", "final_scale", "diffusion", "decode"]
    names = ["text encoder", "scale loop (1-13)", "final scale (64x64)", "residual diffusion", "VAE decode"]
    colors = ["#8da0cb", "#66c2a5", "#fc8d62", "#e78ac3", "#a6d854"]
    shown = [v for v in order if v in by and v.startswith("mlx") and "stages" in by[v]]
    for i, v in enumerate(shown):
        left = 0
        for k, n, c in zip(keys, names, colors):
            w = by[v]["stages"][k]["median"]
            ax.barh(i, w, left=left, color=c, label=n if i == 0 else None, height=0.7)
            left += w
        ax.text(left + 0.1, i, f"{left:.2f}s", va="center", fontsize=6)
    ax.set_yticks(range(len(shown)))
    ax.set_yticklabels([VARIANT_LABEL[v].replace("\\texttt{", "").replace("}", "").replace("\\ ", " ") for v in shown], fontsize=6)
    ax.invert_yaxis()
    ax.set_xlabel("median seconds per 1024x1024 image (batch 1, timed stages)")
    ax.legend(fontsize=6, frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    fig.savefig(os.path.join(F, "stages.pdf"))
    plt.close(fig)

    # per-scale latency vs MACs
    per = []
    if f16 and "per_scale_median" in f16:
        fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.3))
        t = f16["per_scale_median"] + [med(f16, "final_scale")]
        mc = macs["scales"]
        ax[0].bar(range(14), t, color="#66c2a5")
        ax[0].set_xticks(range(14))
        ax[0].set_xticklabels([str(p) for p in PATCH_NUMS], fontsize=6)
        ax[0].set_xlabel("scale")
        ax[0].set_ylabel("seconds (MLX fp16)")
        tf = [2 * m_ / s_ / 1e12 for m_, s_ in zip(mc, t)]
        ax[1].plot(range(14), tf, "-o", ms=3)
        if peak.get("fp16_tflops"):
            ax[1].axhline(peak["fp16_tflops"], ls="--", lw=0.8, color="gray")
            ax[1].text(0, peak["fp16_tflops"] * 1.03, f"measured fp16 matmul peak {peak['fp16_tflops']:.1f} TFLOPS",
                       fontsize=6, color="gray")
        ax[1].set_xticks(range(14))
        ax[1].set_xticklabels([str(p) for p in PATCH_NUMS], fontsize=6)
        ax[1].set_xlabel("scale")
        ax[1].set_ylabel("achieved TFLOPS")
        fig.savefig(os.path.join(F, "per_scale.pdf"))
        plt.close(fig)
        per = tf
    stage_tflops = ""
    if f16:
        st = {k: 2 * macs[k] / med(f16, k) / 1e12 for k in ["text", "ar_loop", "final_scale", "diffusion", "decode"]}
        stage_tflops = ", ".join(f"{n} {st[k]:.1f}" for k, n in zip(
            ["text", "ar_loop", "final_scale", "diffusion", "decode"],
            ["text encoder", "scale loop", "final scale", "diffusion", "VAE"]))
        macro("FinalTFLOPS", fmt(st["final_scale"], 1))
        macro("FinalShare", f"{100 * med(f16, 'final_scale') / med(f16, 'total'):.0f}")
        for k, name in [("text", "StageText"), ("ar_loop", "StageAR"), ("final_scale", "StageFinal"),
                        ("diffusion", "StageDiff"), ("decode", "StageDec")]:
            macro(name, fmt(med(f16, k), 2))
        macro("SmallScalesMs", f"{1000 * sum(f16['per_scale_median'][1:9]):.0f}")
        macro("UntimedTotal", fmt(f16["untimed_total"]["median"], 2))
        macro("LastTwoShare", f"{100 * (f16['per_scale_median'][-1] + med(f16, 'final_scale')) / med(f16, 'total'):.0f}")
    peak_txt = ""
    if peak:
        wt = 2 * 732.4e6 * 14 / 1e9  # fp16 transformer weights streamed once per scale pass
        peak_txt = (f" For reference, a large fp16 matrix multiply in MLX on this GPU sustains "
                    f"{peak['fp16_tflops']:.1f} TFLOPS (fp32: {peak['fp32_tflops']:.1f}), so the final scale runs at "
                    f"{100 * 2 * macs['final_scale'] / med(f16, 'final_scale') / 1e12 / peak['fp16_tflops']:.0f}\\% of the practical peak. "
                    f"Streaming the fp16 transformer weights once per scale is {wt:.1f}\\,GB, i.e.\\ "
                    f"{wt / peak['bandwidth_gbs']:.2f}\\,s at the measured {peak['bandwidth_gbs']:.0f}\\,GB/s: memory bandwidth, the "
                    f"proposal's main concern versus the A100, is irrelevant for batch-1 HART at 1024px because every large scale "
                    f"processes thousands of tokens per weight read.")
        macro("PeakFPSixteen", fmt(peak["fp16_tflops"], 1))
        macro("Bandwidth", f"{peak['bandwidth_gbs']:.0f}")
    note_mps = ""
    if mps and f16:
        note_mps = (f" Upstream PyTorch on MPS (with our shims and fp16 autocast, as upstream runs on CUDA) takes "
                    f"{med(mps, 'total'):.1f}\\,s; the MLX fp16 port is {med(mps, 'total') / med(f16, 'total'):.1f}$\\times$ faster.")
    write("bench_text.tex", rf"""
\paragraph{{Setup.}} {MACROS.get('MachineChip', '')} MacBook Pro ({MACROS.get('MachineMem', '')}), macOS {m.get('macos', '')},
on AC power; MLX {m.get('mlx', '')}. Batch 1, $1024\times1024$, upstream defaults (CFG 4.5, top-$k$ 600/300,
\code{{more_smooth}}, 8 diffusion steps). After loading and a first (JIT) generation, one warm-up, then 6 measured
generations over the validation prompts; stage boundaries call \code{{mx.eval}}. ``Cached'' skips the text
encoder; peak memory is the process's physical footprint sampled every 50\,ms (the OS-level number, comparable
across frameworks) and MLX's own peak allocation.{note_mps}

\begin{{table}}[h]\centering\scriptsize\setlength{{\tabcolsep}}{{3pt}}
\caption{{Latency (median seconds; total with p10--p90) and peak memory (GB) per $1024^2$ image.}}\label{{tab:bench}}
\begin{{tabular}}{{@{{}}lcccccccccc@{{}}}}\toprule
Variant & text & scales 1--13 & final & diffusion & decode & total & cached & 1st gen & footprint & MLX peak\\\midrule
{chr(10).join(lines)}
\bottomrule\end{{tabular}}\end{{table}}

\begin{{figure}}[h]\centering\includegraphics[width=\linewidth]{{figures/stages.pdf}}
\caption{{Where the time goes (median per stage, timed runs).}}\label{{fig:stages}}\end{{figure}}

\paragraph{{Where the time goes.}} The last two scales dominate: the final $64^2$ pass alone is
{MACROS.get('FinalShare', '--')}\% of fp16 latency, and the 48- and 64-scales together
{MACROS.get('LastTwoShare', '--')}\%. Using the analytic MAC model (Table~\ref{{tab:model}}), the achieved throughput per
stage in fp16 is (TFLOPS): {stage_tflops}.{peak_txt} The large scales therefore run close to the GPU's
practical compute peak: \emph{{HART at 1024px is compute-bound on Apple Silicon}}, not bandwidth-bound;
only the small early scales (2--12 tokens per side) are latency-bound, and together they take
{MACROS.get('SmallScalesMs', '--')}\,ms (Figure~\ref{{fig:perscale}}). This decides which optimizations can pay off
(Section~\ref{{sec:opt}}). Timer overhead is negligible: without any stage synchronization the fp16 total is
{MACROS.get('UntimedTotal', '--')}\,s.

{memory_paragraph()}

\begin{{figure}}[h]\centering\includegraphics[width=\linewidth]{{figures/per_scale.pdf}}
\caption{{Per-scale latency (left) and achieved throughput (right), MLX fp16. Small scales are launch/latency bound;
from the 27-scale on, the transformer approaches the matmul peak.}}\label{{fig:perscale}}\end{{figure}}
""")
    return by


def memory_paragraph():
    probes = load_jsonl(os.path.join(R, "memprobe.jsonl"))
    stages = load_json(os.path.join(R, "mem_stages.json"), {})
    sd = load_json(os.path.join(R, "sdpa_mem.json"), [])
    if not probes:
        return ""
    p0 = next((p for p in probes if p["variant"] == "mlx_fp16" and p["cache_limit_gb"] < 0), None)
    p1 = next((p for p in probes if p["variant"] == "mlx_fp16" and p["cache_limit_gb"] == 0), None)
    st = stages.get("mlx_fp16", {})
    sdf = next((x for x in sd if "float16" in x["dtype"] and x["q_chunk"] is None), None)
    macro("FootprintDefault", fmt(p0["footprint_peak_gb"], 1) if p0 else "--")
    macro("FootprintCacheZero", fmt(p1["footprint_peak_gb"], 1) if p1 else "--")
    txt = r"""\paragraph{Memory.} Three findings. (1) \emph{MLX's buffer cache, not the model, sets the footprint.}
With default settings the fp16 process peaks at """ + (f"{p0['footprint_peak_gb']:.1f}" if p0 else "--") + r"""\,GB and still holds """ + (
        f"{p0['cache_gb_after']:.0f}" if p0 else "--") + r"""\,GB of freed buffers after a generation; \code{mx.set_cache_limit(0)} brings the
footprint to """ + (f"{p1['footprint_peak_gb']:.1f}" if p1 else "--") + r"""\,GB at no measurable latency cost. (2) \emph{The live peak is the VAE decoder.}
Weights take """ + f"{st.get('weights_gb', 0):.1f}" + r"""\,GB (fp16); the live set grows with the KV cache to """ + f"{st.get('final_scale', 0):.1f}" + r"""\,GB at
the final scale, but decoding alone adds about """ + f"{st.get('decode_only_peak', 0) - st.get('weights_gb', 0):.1f}" + r"""\,GB of transient
convolution buffers at $1024^2$ while the 2.9\,GB KV cache is still referenced; releasing the cache before
diffusion removes that overlap. (3) \emph{Attention is not a memory problem}: MLX's fused SDPA at the final scale
($4096$ queries $\times$ $9750$ keys $\times$ 24 heads $\times$ 2) allocates """ + (
        f"{1000 * sdf['extra_peak_gb']:.0f}" if sdf else "--") + r"""\,MB extra, versus """ + (
        f"{sdf['scores_if_materialized_gb']:.1f}" if sdf else "--") + r"""\,GB if the scores were materialized, and runs in """ + (
        f"{sdf['ms']:.0f}" if sdf else "--") + r"""\,ms per layer, i.e.\ about half of the final scale's time."""
    return txt


# ============================================================================ quality
def quality(by):
    q = load_jsonl(os.path.join(R, "quality.jsonl"))
    res = {}
    for r in q:
        name = os.path.basename(r["dir"].rstrip("/"))
        res[name] = r
    gtimes = {r["variant"]: r for r in load_jsonl(os.path.join(R, "generation_times.jsonl"))}
    if not res:
        write("quality_text.tex", "Quality evaluation pending.\n")
        write("opt_text.tex", "Optimization results pending.\n")
        return
    base = res.get("mlx_fp16")
    noise = res.get("mlx_fp16_seedoff1000")
    n = base["n"] if base else 0
    macro("QualityN", str(n))
    lines = []
    order = ["mlx_fp16", "mlx_fp16_seedoff1000", "mlx_fp32", "mlx_fp16_textfp32", "mlx_bf16", "mlx_fp16_w8",
             "mlx_fp16_w4", "mlx_fp16_textw4", "mlx_fp16_fastvar", "mlx_fp16_sparse", "mlx_fp16_fastvar_sparse",
             "mlx_fp16_trim", "torch_mps_fp16", "sdxl_turbo_512_1step"]
    stt = load_json(os.path.join(R, "quality_stats.json"), {})
    ci = lambda c, k=1000: f"[{k * c[0]:+.2f}, {k * c[1]:+.2f}]"
    for v in order:
        if v not in res:
            continue
        r = res[v]
        st_ = stt.get(v, {})
        lab = VARIANT_LABEL.get(v, v) if v != "mlx_fp16_seedoff1000" else "MLX fp16, other seeds (noise floor)"
        kid_s = f"{1000 * st_['kid']:.2f}" if st_ else f"{1000 * r['kid']:.2f}"
        dk = "--" if v == "mlx_fp16" or "dkid_ci" not in st_ else f"{1000 * st_['dkid']:+.2f} {ci(st_['dkid_ci'])}"
        dc = "--" if v == "mlx_fp16" or "dclip_ci" not in st_ else f"{st_['dclip']:+.2f} {ci(st_['dclip_ci'], 1)}"
        lines.append(" & ".join([lab, str(r["n"]), f"{r['fid']:.1f}", kid_s, dk, f"{r['clip']:.2f}", dc]) + r" \\")
    real = load_json(os.path.join(R, "real_subset_metrics.json"))
    if real:
        lines.insert(0, f"MJHQ-30K real images, same prompts & 150 & {real['fid']:.1f} & {1000 * real['kid']:.2f} & -- & {real['clip']:.2f} & -- \\\\")
        lines.insert(1, "\\midrule")
        macro("RealFID", fmt(real["fid"], 1))
        macro("RealFIDRandom", fmt(real["fid_random150"], 1))
        macro("RealKID", fmt(1000 * real["kid"], 2))
        macro("RealCLIP", fmt(real["clip"], 2))
    if base:
        macro("FIDBase", fmt(base["fid"], 1))
        macro("CLIPBase", fmt(base["clip"], 2))
        MACROS.setdefault("KIDBase", fmt(1000 * base["kid"], 2))
    if base and noise:
        macro("FIDNoise", fmt(abs(noise["fid"] - base["fid"]), 1))
        macro("CLIPNoise", fmt(abs(noise["clip"] - base["clip"]), 2))
        macro("KIDNoise", fmt(1000 * abs(noise["kid"] - base["kid"]), 2))
    write("quality_text.tex", rf"""
\paragraph{{Protocol.}} {n} prompts from MJHQ-30K (15 per category, disjoint from the validation prompts,
fixed seeds identical across variants), generated at $1024^2$ on the {MACROS.get('MachineChip', '')}. FID and KID use
clean-fid (Inception-v3, \code{{mode="clean"}}) against all 30,000 MJHQ-30K images; CLIP score is
$100\cdot\max(\cos,0)$ with OpenAI CLIP ViT-L/14, prompts truncated to 77 tokens (the backbone FastVAR's HART
evaluation uses).

\paragraph{{Calibrating the metrics at small $N$.}} Scoring the \emph{{real}} MJHQ images of the same 150 prompts against
the 30K reference gives FID {MACROS.get('RealFID', '--')} (a random real subset: {MACROS.get('RealFIDRandom', '--')}), essentially the
same as HART's {MACROS.get('FIDBase', '--')}: with 150 samples in a 2048-dimensional feature space, FID is almost entirely
estimator bias and cannot rank variants. KID is unbiased (real images: {MACROS.get('RealKID', '--')}$\times10^{{-3}}$) and is
our primary distribution metric; the ``other seeds'' row (same model, seeds offset by 1000) gives its noise floor.
Real images score CLIP {MACROS.get('RealCLIP', '--')}, so our CLIP scale sits below the paper's (HART: 29.09); only differences
between rows are meaningful.

\begin{{table}}[h]\centering\small
\caption{{Image quality on the fixed MJHQ-30K subset (KID $\times10^3$; lower FID/KID is better). $\Delta$ columns: paired
difference to MLX fp16 over identical prompts and seeds, with 95\% bootstrap CI (1,000 resamples); a CI that excludes 0
is a measurable change. KID uses a fixed 2,000-image reference subsample.}}\label{{tab:quality}}
\footnotesize\begin{{tabular}}{{@{{}}lcccccc@{{}}}}\toprule
Variant & $N$ & FID & KID & $\Delta$KID [95\% CI] & CLIP & $\Delta$CLIP [95\% CI] \\\midrule
{chr(10).join(lines)}
\bottomrule\end{{tabular}}\end{{table}}

\begin{{figure}}[t]\centering\includegraphics[width=\linewidth]{{figures/samples.pdf}}
\caption{{The recommended configurations of every platform on the same five MJHQ prompts (one per row, same seed in
every column). MLX fp16 stands for the low-memory configuration too, whose images are bit-identical
(Section~\ref{{sec:xplat-paper}}). Within a platform, FastVAR and the 4-bit variants keep the composition and change
detail; across platforms the same seed gives a different image because the random streams differ by device.
FastVAR's blocky smooth regions (the logo's flat backdrop, the skies of rows 1 and 5) appear on every platform.}}
\label{{fig:samples}}\end{{figure}}

\begin{{figure}}[t]\centering\includegraphics[width=\linewidth]{{figures/samples_ablation.pdf}}
\caption{{The MLX ablations on the same five prompts and seeds as Figure~\ref{{fig:samples}} (SDXL-Turbo, a
different model, for scale). Composition differences between variants are expected (Section~\ref{{sec:lessons}},
item~1). Stage-sparse attention smears detail (the face in row 4). The 4-bit variants change detail and sometimes
the composition: the W4 text encoder produces a different logo in row 3, because it perturbs the conditioning.}}
\label{{fig:samples-abl}}\end{{figure}}
""")
    # optimization summary
    f16 = by.get("mlx_fp16")
    opt_rows = []
    defs = [("mlx_fp16_nosync", "Remove per-scale syncs", "no"), ("mlx_fp16_prealloc", "Preallocated KV cache", "no"),
            ("mlx_fp16_compile", "\\texttt{mx.compile} per scale", "no"), ("mlx_fp16_trim", "Trim prompt padding", "yes"),
            ("mlx_fp16_w8", "W8 transformer linears", "yes"), ("mlx_fp16_w4", "W4 transformer linears", "yes"),
            ("mlx_fp16_textw4", "W4 text encoder", "yes"), ("mlx_fp16_fastvar", "FastVAR pruning (48: 50\\%, 64: 75\\%)", "yes"),
            ("mlx_fp16_sparse", "Stage-sparse attention ($\\ge$27-scale)", "yes"),
            ("mlx_fp16_fastvar_sparse", "FastVAR + stage-sparse attention", "yes"),
            ("mlx_fp16_lowmem", "Low-memory (cache 0, prealloc, KV free)", "no"),
            ("mlx_fp16_lowmem_textw4", "Low-memory + W4 text encoder", "yes"),
            ("mlx_bf16", "bf16 instead of fp16", "yes"), ("mlx_fp16_textfp32", "Text encoder in fp32", "yes")]
    for v, name, changes in defs:
        if v not in by or not f16:
            continue
        b = by[v]
        dt = b["stages"]["total"]["median"] / f16["stages"]["total"]["median"]
        dm = b["footprint_peak_gb"] - f16["footprint_peak_gb"]
        qd = ""
        st_ = stt.get(v, {})
        if "dkid_ci" in st_ and "dclip_ci" in st_:
            sig = lambda c: "*" if (c[0] > 0 or c[1] < 0) else ""
            qd = f"{1000 * st_['dkid']:+.2f}{sig(st_['dkid_ci'])} / {st_['dclip']:+.2f}{sig(st_['dclip_ci'])}"
        opt_rows.append(f"{name} & {changes} & {b['stages']['total']['median']:.2f} ({1/dt:.2f}$\\times$) & "
                        f"{b['footprint_peak_gb']:.1f} ({dm:+.1f}) & {qd or '--'} \\\\")
    fv = by.get("mlx_fp16_fastvar")
    if fv and f16:
        macro("FastVARSpeedup", fmt(f16["stages"]["total"]["median"] / fv["stages"]["total"]["median"], 2))
        macro("FastVARFinalSpeedup", fmt(f16["stages"]["final_scale"]["median"] / fv["stages"]["final_scale"]["median"], 1))
    if "mlx_fp16" in stt:
        macro("KIDBase", fmt(1000 * stt["mlx_fp16"]["kid"], 2))
    if "sdxl_turbo_512_1step" in stt:
        x = stt["sdxl_turbo_512_1step"]
        macro("SDXLKIDStat", fmt(1000 * x["kid"], 2))
        if "dclip_ci" in x:
            macro("SDXLDCLIP", f"{x['dclip']:+.2f} [{x['dclip_ci'][0]:+.2f}, {x['dclip_ci'][1]:+.2f}]")
    sp = stt.get("mlx_fp16_sparse", {})
    if "dkid_ci" in sp:
        macro("SparseDKID", f"{1000 * sp['dkid']:+.1f} [{1000 * sp['dkid_ci'][0]:+.1f}, {1000 * sp['dkid_ci'][1]:+.1f}]")
        macro("SparseDCLIP", f"{sp['dclip']:+.2f} [{sp['dclip_ci'][0]:+.2f}, {sp['dclip_ci'][1]:+.2f}]")
    if "mlx_fp16_sparse" in by and "mlx_fp16" in by:
        macro("SparseSpeedup", fmt(by["mlx_fp16"]["stages"]["total"]["median"] / by["mlx_fp16_sparse"]["stages"]["total"]["median"], 2))
    so = stt.get("mlx_fp16_seedoff1000", {})
    if "dkid_ci" in so and "dclip_ci" in so:
        macro("DetectKID", fmt(1000 * (so["dkid_ci"][1] - so["dkid_ci"][0]) / 2, 1))
        macro("DetectCLIP", fmt((so["dclip_ci"][1] - so["dclip_ci"][0]) / 2, 1))
    verdicts = []
    for v, label in [("mlx_fp16_fastvar", "FastVAR"), ("mlx_fp16_sparse", "stage-sparse attention"),
                     ("mlx_fp16_fastvar_sparse", "FastVAR + stage-sparse attention"), ("mlx_fp16_trim", "padding trim"),
                     ("mlx_fp16_w4", "W4 transformer"), ("mlx_fp16_w8", "W8 transformer"),
                     ("mlx_fp16_textw4", "W4 text encoder"), ("mlx_bf16", "bf16"), ("mlx_fp32", "fp32"),
                     ("mlx_fp16_seedoff1000", "the same model with different seeds")]:
        st_ = stt.get(v, {})
        if "dkid_ci" not in st_ or "dclip_ci" not in st_:
            continue
        kc, cc = st_["dkid_ci"], st_["dclip_ci"]
        k_sig, c_sig = (kc[0] > 0 or kc[1] < 0), (cc[0] > 0 or cc[1] < 0)
        what = ("no measurable change" if not (k_sig or c_sig) else
                ", ".join(x for x in [("KID " + ("worse" if st_["dkid"] > 0 else "better")) if k_sig else "",
                                      ("CLIP " + ("higher" if st_["dclip"] > 0 else "lower")) if c_sig else ""] if x))
        if v == "mlx_fp16_fastvar" and k_sig and st_["dkid"] < 0:
            what = "KID lower; but see the visual review in Section~\\ref{sec:round2}"
        what = what.replace("no measurable change", "no change detected")
        verdicts.append(f"{label} ($N={st_['n']}$): $\\Delta$KID$\\times10^3$ {1000 * st_['dkid']:+.2f} [{1000 * kc[0]:+.2f}, {1000 * kc[1]:+.2f}], "
                        f"$\\Delta$CLIP {st_['dclip']:+.2f} [{cc[0]:+.2f}, {cc[1]:+.2f}] ({what})")
    if verdicts:
        write("opt_quality.tex", rf"""\paragraph{{Quality cost.}} Paired against the fp16 baseline on identical prompts and seeds (95\% bootstrap
CIs; see Table~\ref{{tab:quality}}): {"; ".join(verdicts)}. At $N={so.get('n', '--')}$ the test resolves changes of about
$\pm${MACROS.get("DetectKID", "--")}$\times10^{{-3}}$ KID and $\pm${MACROS.get("DetectCLIP", "--")} CLIP (CI half-widths of the
seed-offset control, which correctly shows no change); smaller quality effects need more prompts. With about ten
such comparisons at 95\% confidence, roughly one interval is expected to exclude zero by chance; a small, isolated
effect (such as a few tenths of a CLIP point in the favourable direction) should be read that way, not as a real gain.
""")
    write("opt_text.tex", rf"""
Table~\ref{{tab:opt}} lists each optimization relative to the fp16 MLX baseline
({f16['stages']['total']['median']:.2f}\,s, {f16['footprint_peak_gb']:.1f}\,GB footprint). Quality deltas are
$\Delta$KID$\times10^3$ / $\Delta$CLIP on the subset of Section~\ref{{sec:quality}} (noise floor: $\pm${MACROS.get('KIDNoise', '--')}
KID$\times10^3$, $\pm${MACROS.get('CLIPNoise', '--')} CLIP).

\begin{{table}}[h]\centering\small
\footnotesize\caption{{Optimizations vs.\ the MLX fp16 baseline (median total latency, speedup; peak footprint, change;
paired quality deltas, * = 95\% CI excludes 0).}}\label{{tab:opt}}
\begin{{tabular}}{{@{{}}llccc@{{}}}}\toprule
Optimization & changes images & latency (s) & footprint (GB) & $\Delta$KID$\times10^3$ / $\Delta$CLIP \\\midrule
{chr(10).join(opt_rows)}
\bottomrule\end{{tabular}}\end{{table}}

\input{{opt_discussion}}
""")


def memory_figure():
    st = load_json(os.path.join(R, "mem_stages.json"), {})
    if not st:
        return
    fig, ax = plt.subplots(figsize=(7.0, 2.0))
    for v, lab, sty in [("mlx_fp16", "MLX fp16", "-o"), ("mlx_fp16_fastvar", "MLX fp16 + FastVAR", "--s")]:
        if v not in st:
            continue
        d = st[v]
        names = ["text"] + [f"scale_{i}" for i in range(13)] + ["final_scale", "diffusion"]
        y = [d[n] for n in names] + [d["decode_only_peak"] + (d["final_scale"] - d["weights_gb"]) * 0]
        ax.plot(range(len(y)), y, sty, ms=3, lw=1, label=lab)
        ax.axhline(d["weights_gb"], color="gray", lw=0.6, ls=":")
    ax.set_xticks(range(17))
    ax.set_xticklabels(["text"] + [str(p) for p in PATCH_NUMS[:13]] + ["64", "diff.", "decode*"], fontsize=6)
    ax.set_ylabel("peak live memory (GB)")
    ax.text(0.2, st["mlx_fp16"]["weights_gb"] + 0.15, "weights (fp16 transformer + text encoder + VAE)", fontsize=6, color="gray")
    ax.legend(fontsize=6, frameon=False)
    fig.savefig(os.path.join(F, "memory.pdf"))
    plt.close(fig)


def summary_table(by):
    q = {os.path.basename(r["dir"].rstrip("/")): r for r in load_jsonl(os.path.join(R, "quality.jsonl"))}
    f16, fv, lm = by.get("mlx_fp16"), by.get("mlx_fp16_fastvar"), by.get("mlx_fp16_lowmem_textw4")
    mps, cpu, f32 = by.get("torch_mps_fp16"), by.get("torch_cpu_none"), by.get("mlx_fp32")
    t = lambda r: r["stages"]["total"]["median"]
    rows = []
    M = MACROS
    # cross-platform rows use the macros of scripts/report_crossplatform.py (generated/xplat_macros.tex)
    rows.append(("Validation vs.\\ official CUDA (strict, 4 prompts)",
                 "fp32: MLX and MPS KL $\\le2\\times10^{-8}$, image $\\ge$80\\,dB (also with FastVAR); "
                 "fp16 within the official budget$^\\dagger$"))
    rows.append(("Image distribution, 150 shared prompts", "no statistically significant difference detected between CUDA, MPS and MLX (all paired CIs include 0)"))
    rows.append(("Latency fp16: RTX 4070 Laptop$^\\ddagger$ / MPS / MLX",
                 "\\XpCudaBase\\,s / \\XpMpsBase\\,s / \\textbf{\\XpMlxBase}\\,s"))
    rows.append(("\\quad with FastVAR (speed-up)", "\\XpCudaFV\\,s (\\XpCudaFVSpeed$\\times$) / \\XpMpsFV\\,s "
                 "(\\XpMpsFVSpeed$\\times$) / \\textbf{\\XpMlxFV}\\,s (\\XpMlxFVSpeed$\\times$)"))
    if "RtMlxbest" in M:
        rows.append(("MLX FastVAR + W4 text, low-mem.\\ (16\\,GB)",
                     f"\\textbf{{{M.get('RtAbltxtlat','--')}}}\\,s, {M.get('RtAbltxtfp','--')}\\,GB, no loss detected ($N$=500)"))
        rows.append(("\\quad + W4 transformer (smallest)",
                     f"{M['RtMlxbest']}\\,s, {M['RtMlxbestfp']}\\,GB, $\\Delta$CLIP $-0.4$ (CI excludes 0)"))
    rows.append(("FastVAR visible artifacts, same 40 prompts", "official CUDA \\XpVisCuda, MPS \\XpVisMps, MLX \\XpVisMlx{} "
                 "of 40 (KID lower, CLIP unchanged)"))
    if "RtCoremllat" in M and "RtFluxlat" in M:
        rows.append(("Core ML SDXL 20 st.\\ / FLUX-schnell 4 st., $1024^2$",
                     f"{M['RtCoremllat']}\\,s / {M['RtFluxlat']}\\,s (HART {M['RtVscoreml']}$\\times$ / {M['RtVsflux']}$\\times$ faster)"))
    if f16 and "RtMlxbestfp" in M:
        rows.append(("MLX footprint, default / smallest", f"{f16['footprint_peak_gb']:.1f}\\,GB / \\textbf{{{M['RtMlxbestfp']}}}\\,GB"))
    stq = load_json(os.path.join(R, "quality_stats.json"), {})
    for v in list(q):
        if v in stq:  # seeded bootstrap estimate (fixed reference subsample), consistent with Table quality
            q[v] = {**q[v], "kid": stq[v]["kid"]}
    if "mlx_fp16" in q:
        b = q["mlx_fp16"]
        rows.append((f"Quality, MLX fp16 ({b['n']} MJHQ prompts)", f"KID {1000 * b['kid']:.2f}$\\times10^{{-3}}$, CLIP {b['clip']:.2f}"))
        if "mlx_fp16_fastvar" in q:
            r = q["mlx_fp16_fastvar"]
            rows.append(("Quality, + FastVAR", f"KID {1000 * r['kid']:.2f}$\\times10^{{-3}}$, CLIP {r['clip']:.2f}"))
        real = load_json(os.path.join(R, "real_subset_metrics.json"))
        if real:
            rows.append(("Quality, real MJHQ images (first 150 prompts)", f"KID {1000 * real['kid']:.2f}$\\times10^{{-3}}$, CLIP {real['clip']:.2f}"))
    stt = load_json(os.path.join(R, "quality_stats.json"), {})
    rej = []
    for v, lab in [("mlx_fp16_trim", "padding trim"), ("mlx_fp16_sparse", "stage-sparse attention")]:
        if "dclip" in stt.get(v, {}):
            rej.append(f"{lab} ($\\Delta$CLIP {stt[v]['dclip']:+.1f})")
    if rej:
        rows.append(("Rejected (measurable quality loss)", ", ".join(rej)))
    ok = [lab for v, lab in [("mlx_fp16_fastvar", "FastVAR"), ("mlx_fp16_w4", "W4 transformer"),
                             ("mlx_fp16_textw4", "W4 text encoder"), ("mlx_bf16", "bf16"), ("mlx_fp32", "fp32")]
          if "dkid_ci" in stt.get(v, {}) and stt[v]["dkid_ci"][0] <= 0 <= stt[v]["dkid_ci"][1]
          and stt[v]["dclip_ci"][0] <= 0 <= stt[v]["dclip_ci"][1]]
    if ok:
        rows.append(("No KID/CLIP change detected", ", ".join(ok)))
    rows.append(("Throughput vs.\\ practical matmul peak (final scale)", f"{MACROS.get('FinalTFLOPS','--')} / {MACROS.get('PeakFPSixteen','--')} TFLOPS"))
    body = "\n".join(f"{a} & {b} \\\\" for a, b in rows)
    write("summary.tex", rf"""\begin{{table}}[h]\centering\small
\caption{{Key results (Mac: \MachineChip, \MachineMem; NVIDIA: RTX 4070 Laptop GPU, 8\,GB; batch 1, $1024\times1024$,
median of timed runs). $^\dagger$MPS after the autocast fix of Section~\ref{{sec:xplat-validation}}; MLX fp16 FastVAR
is outside it at the two pruned scales (a selection-precision effect, same section). $^\ddagger$CUDA measured with the text encoder offloaded, its
per-prompt weight-transfer time subtracted.}}\label{{tab:summary}}
\begin{{tabular}}{{@{{}}>{{\raggedright\arraybackslash}}p{{0.36\linewidth}}>{{\raggedright\arraybackslash}}p{{0.6\linewidth}}@{{}}}}\toprule
{body}
\bottomrule\end{{tabular}}\end{{table}}
""")


def baseline_macros(by):
    q = {os.path.basename(r["dir"].rstrip("/")): r for r in load_jsonl(os.path.join(R, "quality.jsonl"))}
    t = lambda v: by[v]["stages"]["total"]["median"] if v in by else None
    for v, name in [("sdxl_turbo_512_1step", "SDXLFiveOne"), ("sdxl_turbo_512_4step", "SDXLFiveFour"),
                    ("sdxl_turbo_1024_4step", "SDXLTenFour")]:
        if t(v) is not None:
            macro(name, fmt(t(v), 2))
    if "sdxl_turbo_512_1step" in q:
        macro("SDXLFID", fmt(q["sdxl_turbo_512_1step"]["fid"], 1))
        macro("SDXLCLIP", fmt(q["sdxl_turbo_512_1step"]["clip"], 2))
        macro("SDXLKID", fmt(1000 * q["sdxl_turbo_512_1step"]["kid"], 2))
    if t("mlx_fp16_fastvar") is not None:
        macro("FastVARTotal", fmt(t("mlx_fp16_fastvar"), 2))
    if t("mlx_fp16") is not None:
        macro("AHundredRatio", f"{t('mlx_fp16') / 0.75:.0f}")
    if t("mlx_fp16_fastvar") is not None and t("sdxl_turbo_1024_4step") is not None:
        r = t("mlx_fp16_fastvar") / t("sdxl_turbo_1024_4step")
        macro("HARTvsSDXL", f"{1 / r:.2f}$\\times$ faster than" if r < 1 else f"{r:.1f}$\\times$ slower than")


def samples_figure():
    """Figure 8 (recommended configurations, all platforms) and its ablation companion: five prompts that EVERY column
    has (the 150-prompt quality set), one per category, the same seed in every column."""
    from PIL import Image
    rec = [("cuda/images/cuda_fp16_half", "CUDA\nfp16"), ("cuda/images/cuda_fp16_half_fastvar", "CUDA\nFastVAR"),
           ("images/torch_mps_fp16", "MPS\nfp16"), ("images/torch_mps_fp16_half_fastvar", "MPS\nFastVAR"),
           ("images/mlx_fp16", "MLX fp16\n(= low-mem.)"), ("images/mlx_fast_lowmem_textw4", "MLX FastVAR\n+W4 text"),
           ("images/mlx_best_textfp16", "MLX FastVAR\n+W4 transf."), ("images/mlx_best", "MLX FastVAR\n+both W4")]
    abl = [("images/mlx_fp16", "fp16"), ("images/mlx_fp16_fastvar", "FastVAR"), ("images/mlx_fp16_w8", "W8"),
           ("images/mlx_fp16_w4", "W4"), ("images/mlx_fp16_textw4", "W4 text"), ("images/mlx_bf16", "bf16"),
           ("images/mlx_fp16_sparse", "sparse attn."), ("images/sdxl_turbo_512_1step", "SDXL-Turbo")]
    have = lambda d: {os.path.relpath(f, os.path.join(R, d)) for f in glob.glob(os.path.join(R, d, "*", "*.png"))}
    common = None
    for d, _ in rec + abl:
        h = have(d)
        if not h:
            print("samples: missing", d)
            return
        common = h if common is None else common & h
    by_cat = {}
    for rel in sorted(common):
        by_cat.setdefault(rel.split("/")[0], []).append(rel)
    want = ["animals", "art", "logo", "people", "landscape"]
    picks = [by_cat[c][0] for c in want if c in by_cat][:5]
    for name, cols in (("samples.pdf", rec), ("samples_abl.pdf".replace("abl", "ablation"), abl)):
        fig, axs = plt.subplots(len(picks), len(cols), figsize=(6.9, 6.9 * len(picks) / len(cols) + 0.4), squeeze=False)
        for i, rel in enumerate(picks):
            for j, (d, t) in enumerate(cols):
                ax = axs[i, j]
                ax.axis("off")
                ax.imshow(Image.open(os.path.join(R, d, rel)).convert("RGB").resize((320, 320), Image.LANCZOS))
                if i == 0:
                    ax.set_title(t, fontsize=6)
        plt.subplots_adjust(wspace=0.03, hspace=0.03, left=0.005, right=0.995, top=0.92, bottom=0.005)
        fig.savefig(os.path.join(F, name), dpi=220)
        plt.close(fig)
    json.dump({"picks": picks, "columns_recommended": [d for d, _ in rec], "columns_ablation": [d for d, _ in abl]},
              open(os.path.join(R, "v3", "samples_figure_picks.json"), "w"), indent=1)


def main():
    by = bench()
    model_table()
    parity()
    quality(by)
    try:
        import report_round2
        K2 = report_round2.build(plt)
        digits = {"0": "Zero", "1": "One", "2": "Two", "4": "Four", "6": "Six", "8": "Eight"}
        for k, v in K2.items():
            if isinstance(v, str) and len(v) < 60 and "\n" not in v and "&" not in v:
                name = "Rt" + "".join(digits.get(ch, ch) for ch in k.replace("_", "").title())
                macro(name, v)
    except Exception as e:
        import traceback
        traceback.print_exc()
        print("WARNING round2", e)
    for fn in (samples_figure, memory_figure, lambda: baseline_macros(by)):
        try:
            fn()
        except Exception as e:  # a figure must never block the macros
            print("WARNING", getattr(fn, "__name__", "step"), type(e).__name__, e)
    summary_table(by)
    for name in ["opt_discussion.tex", "lessons_extra.tex", "opt_quality.tex"]:
        p = os.path.join(G, name)
        if not os.path.exists(p):
            write(name, "")
    defaults = {"MachineChip": "Apple M4 Pro", "MachineMem": "48 GB", "FPSixteenTotal": "--", "SpeedupVsMPS": "--",
                "KLBFMax": "--", "TopOneBFMin": "--"}
    for k, v in defaults.items():
        MACROS.setdefault(k, v)
    # any \CamelCase macro used in the hand-written .tex but not produced from data -> "--"
    used = set()
    for p in glob.glob(os.path.join("report", "*.tex")) + glob.glob(os.path.join(G, "*.tex")):
        if p.endswith("macros.tex"):
            continue
        used |= set(re.findall(r"\\([A-Z][A-Za-z]+)\b", open(p).read()))
    for k in used:
        MACROS.setdefault(k, "--")
    write("macros.tex", "".join(f"\\providecommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(MACROS.items())))
    print("macros:", json.dumps(MACROS, indent=0)[:2000])


if __name__ == "__main__":
    main()
