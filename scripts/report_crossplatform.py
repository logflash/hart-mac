"""Cross-platform section of the report (NVIDIA CUDA, PyTorch MPS, MLX): tables, macros and figures, generated only
from raw result files.

  .venv/bin/python scripts/report_crossplatform.py     # -> report/generated/xplat_*.tex, report/figures/xplat_*.pdf

Inputs: results/cuda/bench.jsonl (NVIDIA), results/v3/bench_mps_fixed.jsonl (MPS, after the autocast fix),
results/v2/bench_repro.jsonl + bench_ablation.jsonl (MLX), results/parity_cuda_*.json (MLX vs CUDA),
results/cuda/crosscheck/*.json (MPS vs CUDA and the NVIDIA budgets), results/crossplatform_quality.json,
results/fastvar_visual_crossplatform.json, results/paper_figs/<config>/run.json.
"""
import glob
import json
import os
import statistics

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
R = os.path.join(ROOT, "results")
G = os.path.join(ROOT, "report", "generated")
F = os.path.join(ROOT, "report", "figures")
PF = os.path.join(R, "paper_figs")


def jl(path, key="variant"):
    out = {}
    if os.path.exists(path):
        for line in open(path):
            if line.strip():
                r = json.loads(line)
                if "stages" in r:
                    out[r[key]] = r  # last record per variant wins
    return out


def j(path, d=None):
    return json.load(open(path)) if os.path.exists(path) else d


def med(r, k):
    s = (r or {}).get("stages", {}).get(k)
    return None if s is None else s["median"]


def f(x, nd=2, dash="--"):
    return dash if x is None else f"{x:.{nd}f}"


# ------------------------------------------------------------------------------------------------ latency + memory
def configs():
    cu = jl(os.path.join(R, "cuda", "bench.jsonl"))
    mps = jl(os.path.join(R, "v3", "bench_mps_fixed.jsonl")) or jl(os.path.join(R, "v2", "bench_mps.jsonl"))
    rep = jl(os.path.join(R, "v2", "bench_repro.jsonl"))
    abl = jl(os.path.join(R, "v2", "bench_ablation.jsonl"))
    rows = []

    def cuda(label, v, base):
        r = cu.get(v)
        if not r:
            return
        st = r["stages"]
        tot = st["total"]["median"] - st["text_load"]["median"]  # offloaded run with the per-prompt weight copy subtracted (not a resident-encoder measurement)
        rows.append(dict(platform="CUDA", label=label, key=v, base=base, text=med(r, "text"), ar=med(r, "ar_loop"),
                         final=med(r, "final_scale"), diff=med(r, "diffusion"), dec=med(r, "decode"), total=tot,
                         total_raw=st["total"]["median"], mem=r.get("torch_peak_allocated_gb"),
                         mem2=r.get("nvml_peak_gb"), memkind="allocated / NVML"))

    def mp(label, v, base):
        r = mps.get(v)
        if not r:
            return
        rows.append(dict(platform="MPS", label=label, key=v, base=base, text=med(r, "text"), ar=med(r, "ar_total"),
                         final=None, diff=med(r, "diffusion"), dec=med(r, "decode"), total=med(r, "total"),
                         mem=r.get("footprint_peak_gb"), mem2=r.get("mps_driver_gb"), memkind="footprint / driver"))

    def ml(label, r, v, base):
        if not r:
            return
        rows.append(dict(platform="MLX", label=label, key=v, base=base, text=med(r, "text"), ar=med(r, "ar_loop"),
                         final=med(r, "final_scale"), diff=med(r, "diffusion"), dec=med(r, "decode"),
                         total=med(r, "total"), mem=r.get("footprint_peak_gb"), mem2=r.get("mlx_peak_gb"),
                         memkind="footprint / MLX peak"))

    cuda("HART fp16 (baseline)", "cuda_fp16_half_offload", True)
    cuda("+ FastVAR (official fork)", "cuda_fp16_half_fastvar_offload", False)
    cuda("+ FastVAR (our \\code{mps_opts})", "cuda_fp16_half_macfastvar_offload", False)
    mp("fp16 autocast (baseline)", "torch_mps_fp16", True)
    mp("fp16 weights", "torch_mps_fp16_half", False)
    mp("fp16 weights + FastVAR", "torch_mps_fp16_half_fastvar", False)
    ml("fp16 (baseline)", rep.get("mlx_fp16"), "mlx_fp16", True)
    ml("+ FastVAR", rep.get("mlx_fp16_fastvar"), "mlx_fp16_fastvar", False)
    ml("+ FastVAR + low-memory", rep.get("mlx_fast_lowmem"), "mlx_fast_lowmem", False)
    ml("\\quad + W4 text encoder", abl.get("mlx_fast_lowmem_textw4"), "mlx_fast_lowmem_textw4", False)
    ml("\\quad + W4 transformer", abl.get("mlx_best_textfp16"), "mlx_best_textfp16", False)
    ml("\\quad + both W4", rep.get("mlx_best"), "mlx_best", False)
    base = {}
    for r in rows:
        if r["base"]:
            base[r["platform"]] = r["total"]
        r["speedup"] = base[r["platform"]] / r["total"]
    return rows, cu, mps, rep, abl


def latency_table(rows):
    L = [r"""\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{3.2pt}
\caption{One table for all three platforms: median latency per stage (s, batch 1, $1024^2$, 10 validation prompts)
and peak memory (GB). \emph{Totals exclude the CUDA laptop's per-prompt text-encoder weight copy} (0.29\,s, see
Section~\ref{sec:xplat-platforms}): CUDA was measured with the text encoder offloaded and the transfer time
subtracted; the Macs keep it resident. MPS times scales 1--64 as one
stage. Memory is \emph{not} comparable across platforms: CUDA reports PyTorch's peak allocated tensor memory and the
device total (NVML) of a discrete 8\,GB GPU; on the Macs' unified memory we report the process's peak physical
footprint (everything: text encoder, HART, CPU-side buffers) and, second, the MPS driver allocation or MLX's peak of
live arrays. Speed-ups are against each platform's own baseline.}\label{tab:xplat-latency}
\begin{tabular}{@{}llccccccccc@{}}\toprule
& Configuration & Text & Scales 1--48 & Scale 64 & Diffusion & Decode & \textbf{Total} & Speed-up & \multicolumn{2}{c}{Memory (GB)}\\\midrule"""]
    cur = None
    for r in rows:
        if r["platform"] != cur:
            if cur is not None:
                L.append(r"\midrule")
            cur = r["platform"]
            plat = {"CUDA": "RTX 4070 Laptop (CUDA)", "MPS": "M4 Pro, PyTorch MPS", "MLX": "M4 Pro, MLX"}[cur]
            L.append(rf"\multicolumn{{11}}{{@{{}}l}}{{\textit{{{plat}}} \quad memory: {r['memkind']}}}\\")
        ar = f(r["ar"]) if r["final"] is not None else r"\multicolumn{2}{c}{" + f(r["ar"]) + "}"
        fin = f(r["final"]) if r["final"] is not None else None
        cells = [r["label"], f(r["text"]), ar] + ([fin] if fin else []) + [f(r["diff"]), f(r["dec"]),
                                                                         r"\textbf{" + f(r["total"]) + "}",
                                                                         f"{r['speedup']:.2f}$\\times$",
                                                                         f(r["mem"], 1), f(r["mem2"], 1)]
        L.append(" & " + " & ".join(cells) + r" \\")
    L.append(r"\bottomrule\end{tabular}\end{table}")
    return "\n".join(L)


def stages_figure(plt, rows):
    pick = [r for r in rows if r["key"] in ("cuda_fp16_half_offload", "cuda_fp16_half_fastvar_offload", "torch_mps_fp16",
                                            "torch_mps_fp16_half_fastvar", "mlx_fp16", "mlx_fp16_fastvar",
                                            "mlx_fast_lowmem_textw4")]
    lab = {"cuda_fp16_half_offload": "CUDA fp16", "cuda_fp16_half_fastvar_offload": "CUDA FastVAR",
           "torch_mps_fp16": "MPS fp16", "torch_mps_fp16_half_fastvar": "MPS FastVAR\n(fp16 weights)",
           "mlx_fp16": "MLX fp16", "mlx_fp16_fastvar": "MLX FastVAR", "mlx_fast_lowmem_textw4": "MLX FastVAR\n+ W4 text"}
    parts = [("text", "text encoder", "#9aa5b1"), ("ar", "scales 1–48", "#3b6ea5"), ("final", "scale 64", "#7fb3e0"),
             ("diff", "residual diffusion", "#e39b3b"), ("dec", "VAE decode", "#6a9f58")]
    fig, ax = plt.subplots(figsize=(6.6, 2.6))
    for i, r in enumerate(pick):
        left = 0
        for k, name, c in parts:
            v = r[k] or 0
            hatch = "//" if (k == "ar" and r["final"] is None) else None
            ax.barh(i, v, left=left, color=c, edgecolor="white", linewidth=0.5, hatch=hatch,
                    label=name if i == 0 else None)
            left += v
        ax.text(left + 0.08, i, f"{r['total']:.2f} s", va="center", fontsize=7)
    ax.set_yticks(range(len(pick)))
    ax.set_yticklabels([lab[r["key"]] for r in pick], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("median latency per $1024^2$ image (s); CUDA: offloaded encoder, transfer time subtracted", fontsize=7)
    ax.tick_params(axis="x", labelsize=7)
    ax.legend(fontsize=6.5, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(0, max(r["total"] for r in pick) * 1.15)
    fig.text(0.99, 0.01, "hatched: MPS times scales 1–64 as one stage", fontsize=5.5, ha="right", color="#555")
    fig.tight_layout()
    fig.savefig(os.path.join(F, "xplat_stages.pdf"))
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ validation
def parity_rows(path):
    d = j(path)
    if d is None:
        return None
    rows = d["rows"] if isinstance(d, dict) else d
    out = {"n": len(rows)}
    out["rel_a"] = max(max(l["rel"] for l in r["logits"][:12]) for r in rows)
    out["rel_b"] = max(max(l["rel"] for l in r["logits"][12:]) for r in rows)
    out["kl"] = max(max(l["kl"] for l in r["logits"]) for r in rows)
    out["top1"] = min(min(l["top1"] for l in r["logits"]) for r in rows)
    out["psnr"] = min(r["image_psnr"] for r in rows)
    out["psnr_med"] = statistics.median(r["image_psnr"] for r in rows)
    return out


def sci(x):
    if x is None:
        return "--"
    if x >= 0.01:
        return f"{x:.3f}"
    m, e = f"{x:.1e}".split("e")
    return f"{m}e{int(e)}"


def validation_table():
    cc = os.path.join(R, "cuda", "crosscheck")
    B = {"fp32": parity_rows(os.path.join(cc, "cpu_fp32__cuda_fp32_strict.json")),
         "fp16": parity_rows(os.path.join(cc, "cuda_fp32__cuda_fp16_strict.json")),
         "fp16h": parity_rows(os.path.join(cc, "cuda_fp32__cuda_fp16_half_strict.json")),
         "fv32": parity_rows(os.path.join(cc, "cuda_fp32_fastvar__cuda_fp32_macfastvar_strict.json")),
         "fv16": parity_rows(os.path.join(cc, "cuda_fp32_fastvar__cuda_fp16_fastvar_strict.json"))}
    blab = {"fp32": "official CUDA vs.\\ Mac CPU", "fp16": "official fp16 autocast vs.\\ fp32",
            "fp16h": "official fp16 weights vs.\\ fp32", "fv32": "ours vs.\\ official, same GPU",
            "fv16": "official FastVAR fp16 vs.\\ fp32"}
    short = {"cuda_fp32": "fp32", "cuda_fp16": "fp16", "cuda_fp32_fastvar": "fp32 FV", "cuda_fp16_fastvar": "fp16 FV"}
    checks = [
        ("MLX fp32", "cuda_fp32", os.path.join(R, "parity_cuda_fp32_mlx_float32_strict.json"), "fp32"),
        ("MPS fp32", "cuda_fp32", os.path.join(cc, "cuda_fp32__mps_fp32_strict.json"), "fp32"),
        ("MLX fp16", "cuda_fp16", os.path.join(R, "parity_cuda_fp16_mlx_float16_strict.json"), "fp16"),
        ("MPS fp16 autocast", "cuda_fp16", os.path.join(cc, "cuda_fp16__mps_fp16_strict.json"), "fp16"),
        ("\\quad before the fix", "cuda_fp16", os.path.join(R, "v3", "mps_prefix", "cuda_fp16__mps_fp16_strict.json"), "fp16"),
        ("MPS fp16 weights", "cuda_fp16", os.path.join(cc, "cuda_fp16__mps_fp16_half_strict.json"), "fp16h"),
        ("\\quad before the fix", "cuda_fp16", os.path.join(R, "v3", "mps_prefix", "cuda_fp16__mps_fp16_half_strict.json"), "fp16h"),
        ("MLX fp32 + FastVAR", "cuda_fp32_fastvar", os.path.join(R, "parity_cuda_fp32_fastvar_mlx_float32_fastvar_strict.json"), "fv32"),
        ("MPS fp32 + FastVAR", "cuda_fp32_fastvar", os.path.join(cc, "cuda_fp32_fastvar__mps_fp32_macfastvar_strict.json"), "fv32"),
        ("MLX fp16 + FastVAR", "cuda_fp16_fastvar", os.path.join(R, "parity_cuda_fp16_fastvar_mlx_float16_fastvar_strict.json"), "fv16"),
        ("\\quad fp32 residual, pruned scales$^*$", "cuda_fp16_fastvar",
         os.path.join(R, "v3", "parity_cuda_fp16_fastvar_mlx_float16_fastvar_fp32res_strict.json"), "fv16"),
        ("MPS fp16 + FastVAR", "cuda_fp16_fastvar", os.path.join(cc, "cuda_fp16_fastvar__mps_fp16_macfastvar_strict.json"), "fv16"),
        ("\\quad before the fix", "cuda_fp16_fastvar", os.path.join(R, "v3", "mps_prefix", "cuda_fp16_fastvar__mps_fp16_macfastvar_strict.json"), "fv16"),
    ]
    L = [r"""\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{3pt}
\caption{Strict teacher-forced validation of the Apple-GPU implementations against the official CUDA reference
tensors (\code{results/dumps/cuda_*}; FV = FastVAR; 4 prompts, worst case over prompts; logit error is relative $L_2$, split into sampling calls before
FastVAR's pruned scales (0--11) and the two pruned scales (12--13)). Grey rows: the NVIDIA-side budget, i.e.\ the
same metric between two correct runs of the official code. $^*$Diagnostic option, off by default
(Section~\ref{sec:xplat-validation}).}\label{tab:xplat-validation}
\begin{tabular}{@{}llcccccc@{}}\toprule
Implementation & Ref. & Logit err.\ 0--11 & 12--13 & KL max & Top-1 min & PSNR min/med.\ (dB)\\\midrule"""]
    used = set()
    for lab, ref, path, b in checks:
        x = parity_rows(path)
        if x is None:
            continue
        L.append(f"{lab} & {short[ref]} & {sci(x['rel_a'])} & {sci(x['rel_b'])} & {sci(x['kl'])} & "
                 f"{x['top1']:.3f} & {x['psnr']:.1f} / {x['psnr_med']:.1f} \\\\")
        nxt = checks[checks.index((lab, ref, path, b)) + 1] if checks.index((lab, ref, path, b)) + 1 < len(checks) else None
        if b not in used and B.get(b) and (nxt is None or nxt[3] != b):
            y = B[b]
            used.add(b)
            L.append(f"\\rowcolor{{black!6}}\\quad\\textit{{budget: {blab[b]}}} & & {sci(y['rel_a'])} & {sci(y['rel_b'])} & "
                     f"{sci(y['kl'])} & {y['top1']:.3f} & {y['psnr']:.1f} / {y['psnr_med']:.1f} \\\\")
    L.append(r"\bottomrule\end{tabular}\end{table}")
    return "\n".join(L), B


# ------------------------------------------------------------------------------------------------ quality
def quality_tables():
    q = j(os.path.join(R, "crossplatform_quality.json"))
    if not q:
        return "", "", {}
    S, P = q["sets"], q["pairs"]

    def ci(x, k, s=1.0, nd=2):
        a, b = x[k + "_ci"]
        excl = a > 0 or b < 0
        v = f"{s * x[k]:+.{nd}f} [{s * a:+.{nd}f}, {s * b:+.{nd}f}]"
        return r"\textbf{" + v + "}" if excl else v

    rows = [("CUDA", "cuda_fp16", "official HART fp16", None), ("CUDA", "cuda_fastvar", "+ FastVAR (official)", "cuda_fp16"),
            ("MPS", "mps_fp16", "fp16 autocast", None), ("MPS", "mps_half_fastvar", "fp16 weights + FastVAR", "mps_fp16"),
            ("MLX", "mlx_fp16", "fp16", None), ("MLX", "mlx_fp32", "fp32", "mlx_fp16"), ("MLX", "mlx_bf16", "bf16", "mlx_fp16"),
            ("MLX", "mlx_fastvar", "+ FastVAR", "mlx_fp16"),
            ("MLX", "mlx_fastvar_textw4", "+ FastVAR + W4 text", "mlx_fp16"),
            ("MLX", "mlx_fastvar_w4", "+ FastVAR + W4 transformer", "mlx_fp16"),
            ("MLX", "mlx_fastvar_bothw4", "+ FastVAR + both W4", "mlx_fp16"),
            ("MLX", "mlx_w8", "W8 transformer", "mlx_fp16"), ("MLX", "mlx_w4", "W4 transformer", "mlx_fp16"),
            ("MLX", "mlx_textw4", "W4 text encoder", "mlx_fp16"), ("MLX", "mlx_sparse", "stage-sparse attention", "mlx_fp16"),
            ("MLX", "mlx_seedoff", "fp16, other seeds", "mlx_fp16"),
            ("other", "sdxl_turbo", "SDXL-Turbo $512^2$, 1 step", None)]
    L = [r"""\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{3.5pt}
\caption{Image quality on one footing: the same 150 MJHQ-30K prompts and seeds on every platform, every set scored
by the same metric code and package versions on the Mac, KID against the same 2,000-image MJHQ reference subsample.
Paired differences ($\times10^3$ for KID) are against the platform's own fp16 baseline, with 95\% paired-bootstrap
intervals; bold = interval excludes 0. The rows for the 4-bit MLX configurations are the first 150 of their 500
prompts (Table~\ref{tab:quality500} has all 500).}\label{tab:xplat-quality}
\begin{tabular}{@{}llccccc@{}}\toprule
& Configuration & KID$\times10^3$ [95\% CI] & CLIP & $\Delta$KID$\times10^3$ vs.\ baseline & $\Delta$CLIP vs.\ baseline\\\midrule"""]
    cur = None
    for plat, k, lab, base in rows:
        if k not in S:
            continue
        if plat != cur:
            if cur is not None:
                L.append(r"\midrule")
            cur = plat
        s = S[k]
        kid = f"{1e3 * s['kid']:.2f} [{1e3 * s['kid_ci'][0]:.2f}, {1e3 * s['kid_ci'][1]:.2f}]"
        p = P.get(f"{k}__vs__{base}") if base else None
        d = (ci(p, "dkid", 1e3), ci(p, "dclip")) if p else ("--", "--")
        L.append(f"{plat if plat != 'other' else 'Mac'} & {lab} & {kid} & {s['clip']:.2f} & {d[0]} & {d[1]} \\\\")
    L.append(r"\bottomrule\end{tabular}\end{table}")
    T1 = "\n".join(L)
    xr = [("cuda_fp16", "mlx_fp16", "CUDA fp16 vs.\\ MLX fp16"), ("mps_fp16", "mlx_fp16", "MPS fp16 vs.\\ MLX fp16"),
          ("cuda_fp16", "mps_fp16", "CUDA fp16 vs.\\ MPS fp16"),
          ("cuda_fastvar", "mlx_fastvar", "CUDA FastVAR vs.\\ MLX FastVAR"),
          ("mps_half_fastvar", "mlx_fastvar", "MPS FastVAR vs.\\ MLX FastVAR"),
          ("cuda_fastvar", "mps_half_fastvar", "CUDA FastVAR vs.\\ MPS FastVAR")]
    L = [r"""\begin{table}[h]\centering\footnotesize
\caption{Platform against platform, same configuration (150 prompts, paired by prompt; the seeds' random streams
differ by device, so this is a distributional comparison). Bold = 95\% interval excludes 0.}\label{tab:xplat-pairs}
\begin{tabular}{@{}lcc@{}}\toprule
Pair & $\Delta$KID$\times10^3$ [95\% CI] & $\Delta$CLIP [95\% CI]\\\midrule"""]
    for a, b, lab in xr:
        p = P.get(f"{a}__vs__{b}")
        if p:
            L.append(f"{lab} & {ci(p, 'dkid', 1e3)} & {ci(p, 'dclip')} \\\\")
    L.append(r"\bottomrule\end{tabular}\end{table}")
    return T1, "\n".join(L), q


# ------------------------------------------------------------------------------------------------ FastVAR visual
def visual_table():
    v = j(os.path.join(R, "fastvar_visual_crossplatform.json"))
    if not v:
        return "", {}
    lab = {"cuda_official_fastvar": "CUDA, official FastVAR fork", "mps_fastvar": "MPS, fp16 weights + FastVAR",
           "mlx_fastvar": "MLX FastVAR"}
    L = [r"""\begin{table}[h]\centering\footnotesize
\caption{Visible FastVAR artifacts on the same 40 random prompts (of the 150) on each platform, each against its own
baseline at the same seed; one unblinded rater, one session, one criterion (\emph{clear}: blocky or streaky texture or
smeared features visible at 360\,px; \emph{mild}: only on close inspection). Wilson 95\% intervals. The MPS images
were regenerated after the autocast fix and rated in a second pass; the same rater gave the pre-fix MPS images 22
clear, a measure of the rating's own variability.}\label{tab:xplat-visual}
\begin{tabular}{@{}lcccc@{}}\toprule
Platform & Clear & Mild & None & Clear, 95\% CI\\\midrule"""]
    for k in ("cuda_official_fastvar", "mps_fastvar", "mlx_fastvar"):
        p = v["platforms"].get(k)
        if p:
            lo, hi = p["clear_wilson95"]
            L.append(f"{lab[k]} & {p['n_clear']}/40 & {p['n_mild']}/40 & {p['n_none']}/40 & {100 * lo:.0f}--{100 * hi:.0f}\\% \\\\")
    L.append(r"\bottomrule\end{tabular}\end{table}")
    return "\n".join(L), v


def visual_figure(plt, v):
    """Two prompts that are 'clear' on all three platforms: baseline vs FastVAR, full image + native-res crop."""
    from PIL import Image
    if not v:
        return False
    P = v["platforms"]
    both = [i for i in P["cuda_official_fastvar"]["clear"] if i in P["mlx_fastvar"]["clear"] and i in P["mps_fastvar"]["clear"]]
    pref = [9, 15]
    ids = [i for i in pref if i in both] or both[:2]
    sets = [("CUDA (official)", "cuda/images/cuda_fp16_half", "cuda/images/cuda_fp16_half_fastvar"),
            ("MPS", "images/torch_mps_fp16", "images/torch_mps_fp16_half_fastvar"),
            ("MLX", "images/mlx_fp16", "images/mlx_fp16_fastvar")]
    if not all(os.path.exists(os.path.join(R, src, v["ids"][i])) for i in ids for _, b, fv in sets for src in (b, fv)):
        print("visual figure: images missing (MPS regeneration not finished?)")
        return False
    fig, axs = plt.subplots(len(ids), 6, figsize=(6.8, 1.2 * len(ids) + 0.25), squeeze=False)
    for r, i in enumerate(ids):
        rel = v["ids"][i]
        for c, (name, b, fv) in enumerate(sets):
            for d, src in enumerate((b, fv)):
                ax = axs[r, 2 * c + d]
                ax.axis("off")
                ax.imshow(Image.open(os.path.join(R, src, rel)).convert("RGB").resize((384, 384), Image.LANCZOS))
                if r == 0:
                    ax.set_title(f"{name}\n{'baseline' if d == 0 else 'FastVAR'}", fontsize=6.5)
    plt.subplots_adjust(wspace=0.03, hspace=0.04, left=0.01, right=0.99, top=0.86, bottom=0.01)
    fig.savefig(os.path.join(F, "xplat_fastvar.pdf"), dpi=200)
    plt.close(fig)
    return True


# ------------------------------------------------------------------------------------------------ paper prompts
PAPER_COLS = [("paper_hart", "HART paper"), ("cuda_fp16_half_offload", "CUDA\nfp16"),
              ("cuda_fp16_half_fastvar_offload", "CUDA\nFastVAR"), ("torch_mps_fp16", "MPS\nfp16"),
              ("torch_mps_fp16_half_fastvar", "MPS\nFastVAR"), ("mlx_fp16_lowmem", "MLX fp16\nlow-mem."),
              ("mlx_fast_lowmem_textw4", "MLX FastVAR\n+W4 text"), ("mlx_best_textfp16", "MLX FastVAR\n+W4 transf."),
              ("mlx_best", "MLX FastVAR\n+both W4")]


def paper_runs():
    out = {}
    for d in sorted(glob.glob(os.path.join(PF, "*", "run.json"))):
        out[os.path.basename(os.path.dirname(d))] = json.load(open(d))
    return out


def paper_figures(plt, runs):
    from PIL import Image
    prompts = j(os.path.join(PF, "prompts.json"))["prompts"]
    cols = [(c, t) for c, t in PAPER_COLS if c == "paper_hart" or c in runs]
    made = []
    for fig_no in (11, 12):
        ps = [p for p in prompts if p["figure"] == fig_no]
        fig, axs = plt.subplots(len(ps), len(cols), figsize=(6.9, 6.9 * len(ps) / len(cols) + 0.45), squeeze=False)
        for r, p in enumerate(ps):
            for c, (col, title) in enumerate(cols):
                ax = axs[r, c]
                ax.set_xticks([])
                ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_visible(False)
                path = None
                for ext in ("png", "jpg"):
                    q = os.path.join(PF, col, f"{p['id']}.{ext}")
                    if os.path.exists(q):
                        path = q
                if path:
                    ax.imshow(Image.open(path).convert("RGB").resize((320, 320), Image.LANCZOS))
                if col in runs:
                    t = {x["id"]: x["latency_s"]["total"] - x["latency_s"].get("text_load", 0) for x in runs[col]["images"]}
                    if p["id"] in t:
                        ax.text(0.97, 0.03, f"{t[p['id']]:.1f}s", transform=ax.transAxes, fontsize=5, color="white",
                                ha="right", va="bottom", bbox=dict(facecolor="black", alpha=0.6, pad=0.8, lw=0))
                if r == 0:
                    ax.set_title(title, fontsize=6)
                if c == 0:
                    ax.set_ylabel(f"ex.\\ {p['example']}".replace("\\", ""), fontsize=6)
        plt.subplots_adjust(wspace=0.03, hspace=0.03, left=0.03, right=0.995, top=0.93, bottom=0.005)
        path = os.path.join(F, f"xplat_paper_fig{fig_no}.pdf")
        fig.savefig(path, dpi=220)
        plt.close(fig)
        made.append(path)
    return made


def faces_figure(plt):
    """Close-up crops (native resolution) of the three portrait prompts: FastVAR damages skin and faces everywhere."""
    from PIL import Image
    cols = [("cuda_fp16_half_offload", "CUDA\nfp16"), ("cuda_fp16_half_fastvar_offload", "CUDA\nFastVAR"),
            ("torch_mps_fp16", "MPS\nfp16"), ("torch_mps_fp16_half_fastvar", "MPS\nFastVAR"), ("mlx_fp16", "MLX\nfp16"),
            ("mlx_fp16_fastvar", "MLX\nFastVAR"), ("mlx_fast_lowmem_textw4", "MLX FastVAR\n+W4 text"),
            ("mlx_best_textfp16", "MLX FastVAR\n+W4 transf.")]
    rows = [("fig11-2", (262, 60, 762, 560)), ("fig12-3", (262, 200, 762, 700)), ("fig12-5", (262, 262, 762, 762))]
    if not all(os.path.exists(os.path.join(PF, c, f"{r}.png")) for c, _ in cols for r, _ in rows):
        return False
    fig, axs = plt.subplots(len(rows), len(cols), figsize=(6.9, 6.9 * len(rows) / len(cols) + 0.35), squeeze=False)
    for i, (pid, box) in enumerate(rows):
        for j, (c, t) in enumerate(cols):
            ax = axs[i, j]
            ax.axis("off")
            ax.imshow(Image.open(os.path.join(PF, c, f"{pid}.png")).convert("RGB").crop(box))
            if i == 0:
                ax.set_title(t, fontsize=6)
    plt.subplots_adjust(wspace=0.03, hspace=0.03, left=0.005, right=0.995, top=0.9, bottom=0.005)
    fig.savefig(os.path.join(F, "xplat_faces.pdf"), dpi=220)
    plt.close(fig)
    return True


def paper_latency_table(runs):
    L = [r"""\begin{table}[h]\centering\footnotesize
\caption{The ten HART Figure 11--12 prompts: median end-to-end latency over the ten prompts (s; per prompt the median
of 3 timed runs; CUDA without its per-prompt text-encoder weight copy), and whether all runs of every prompt were
bit-identical. Footprint: peak process footprint on the Mac (not comparable with CUDA's allocator peaks, see
Table~\ref{tab:xplat-latency}).}\label{tab:xplat-paper}
\begin{tabular}{@{}lcccc@{}}\toprule
Configuration & Latency (s) & Speed-up & Deterministic & Footprint (GB)\\\midrule"""]
    base = {"cuda": "cuda_fp16_half_offload", "torch": "torch_mps_fp16", "mlx": "mlx_fp16"}
    tot = {}
    for c, r in runs.items():
        s = r["summary_median_over_prompts_s"]
        tot[c] = s.get("total_excl_text_load", s["total"])
    for c, title in PAPER_COLS[1:] + [("mlx_fp16", "MLX\nfp16"), ("mlx_fp16_fastvar", "MLX\nFastVAR"),
                                       ("mlx_fast_lowmem", "MLX FastVAR\nlow-mem.")]:
        if c not in runs:
            continue
        b = tot.get(base[c.split("_")[0]])
        fp = max((x.get("peak_gb", {}).get("footprint_gb", 0) for x in runs[c]["images"]), default=0) or None
        L.append(f"{title.replace(chr(10), ' ')} & {tot[c]:.2f} & {b / tot[c] if b else float('nan'):.2f}$\\times$ & "
                 f"{'yes' if runs[c].get('all_bit_identical') else 'no'} & {f(fp, 1)} \\\\")
    L.append(r"\bottomrule\end{tabular}\end{table}")
    return "\n".join(L), tot


def identity_checks(runs):
    """Is a low-memory MLX configuration bit-identical to the one whose quality set we scored?"""
    out = {}
    for a, b in (("mlx_fp16", "mlx_fp16_lowmem"), ("mlx_fp16_fastvar", "mlx_fast_lowmem")):
        if a in runs and b in runs:
            ha = {x["id"]: x["pixels_sha256"] for x in runs[a]["images"]}
            hb = {x["id"]: x["pixels_sha256"] for x in runs[b]["images"]}
            out[f"{a}=={b}"] = sum(ha[i] == hb.get(i) for i in ha), len(ha)
    return out


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(G, exist_ok=True)
    rows, cu, mps, rep, abl = configs()
    M = {}
    out = [latency_table(rows)]
    stages_figure(plt, rows)
    vt, B = validation_table()
    out.append(vt)
    T1, T2, q = quality_tables()
    out += [T1, T2]
    VT, v = visual_table()
    out.append(VT)
    visual_figure(plt, v)
    runs = paper_runs()
    paper_figures(plt, runs)
    faces_figure(plt)
    PT, ptot = paper_latency_table(runs)
    out.append(PT)
    ids = identity_checks(runs)
    json.dump({"identity": ids, "paper_totals": ptot}, open(os.path.join(R, "v3", "xplat_summary.json"), "w"), indent=1)
    for name, body in zip(["latency", "validation", "quality", "pairs", "visual", "paper"], out):
        open(os.path.join(G, f"xplat_{name}.tex"), "w").write(body + "\n")
    # macros
    by = {r["key"]: r for r in rows}

    def mac(k, val):
        M[k] = val
    for k, key in [("CudaBase", "cuda_fp16_half_offload"), ("CudaFV", "cuda_fp16_half_fastvar_offload"),
                   ("MpsBase", "torch_mps_fp16"), ("MpsHalf", "torch_mps_fp16_half"), ("MpsFV", "torch_mps_fp16_half_fastvar"),
                   ("MlxBase", "mlx_fp16"), ("MlxFV", "mlx_fp16_fastvar"), ("MlxFastLow", "mlx_fast_lowmem"),
                   ("MlxTextWFour", "mlx_fast_lowmem_textw4"), ("MlxWFourT", "mlx_best_textfp16"), ("MlxBoth", "mlx_best")]:
        r = by.get(key)
        if r:
            mac(f"Xp{k}", f"{r['total']:.2f}")
            mac(f"Xp{k}Speed", f"{r['speedup']:.2f}")
            mac(f"Xp{k}Mem", f(r["mem"], 1))
    if by.get("cuda_fp16_half_offload"):
        mac("XpCudaBaseRaw", f"{by['cuda_fp16_half_offload']['total_raw']:.2f}")
        mac("XpCudaFVRaw", f"{by['cuda_fp16_half_fastvar_offload']['total_raw']:.2f}")
        for k in ("mlx_fp16", "torch_mps_fp16"):
            mac({"mlx_fp16": "XpCudaVsMlx", "torch_mps_fp16": "XpCudaVsMps"}[k],
                f"{by[k]['total'] / by['cuda_fp16_half_offload']['total']:.1f}" if by.get(k) else "--")
        fin = lambda r: (r["final"] or 0) / r["total"]
        mac("XpCudaFinalShare", f"{100 * fin(by['cuda_fp16_half_offload']):.0f}")
        mac("XpMlxFinalShare", f"{100 * fin(by['mlx_fp16']):.0f}")
    if v:
        for k, n in (("cuda_official_fastvar", "Cuda"), ("mps_fastvar", "Mps"), ("mlx_fastvar", "Mlx")):
            p = v["platforms"][k]
            mac(f"XpVis{n}", str(p["n_clear"]))
            mac(f"XpVis{n}Any", str(p["n_clear"] + p["n_mild"]))
        P = v["platforms"]
        mac("XpVisOverlap", str(len(set(P["mlx_fastvar"]["clear"]) & set(P["cuda_official_fastvar"]["clear"]))))
    for c, key in (("cuda_fp16_half_offload", "XpPaperCuda"), ("cuda_fp16_half_fastvar_offload", "XpPaperCudaFV"),
                   ("torch_mps_fp16", "XpPaperMps"), ("torch_mps_fp16_half_fastvar", "XpPaperMpsFV"),
                   ("mlx_fp16_lowmem", "XpPaperMlx"), ("mlx_fast_lowmem_textw4", "XpPaperMlxTextWFour"),
                   ("mlx_best_textfp16", "XpPaperMlxWFourT"), ("mlx_best", "XpPaperMlxBoth")):
        if c in ptot:
            mac(key, f"{ptot[c]:.2f}")
    with open(os.path.join(G, "xplat_macros.tex"), "w") as fh:
        for k, val in M.items():
            fh.write(f"\\providecommand{{\\{k}}}{{{val}}}\\renewcommand{{\\{k}}}{{{val}}}\n")
    print(json.dumps(M, indent=0))
    print("identity", ids)


if __name__ == "__main__":
    main()
