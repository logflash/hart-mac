"""Tabulate the Apple-GPU validation against the CUDA references (outputs of cuda/mac_validation.sh), next to the
error budgets measured on the NVIDIA side.

  python -m cuda.summarize_mac [--root PROJECT_ROOT]

Writes results/cuda/APPLE_VALIDATION.md and, if at least one result exists, report/cuda/generated/
apple_validation_table.tex (report/cuda/apple_gpu_validation.tex includes it when present). Logit error is split into
the unpruned scales (sampling calls 0-11) and the scales FastVAR prunes (calls 12-13), so that FastVAR's pivotal-token
selection flips at rounding-level score ties (see results/cuda/fastvar_diag) are not mistaken for an algorithmic
difference.
"""
import argparse
import json
import os

CHECKS = [  # (label, implementation, reference dump, result file relative to the project root, budget key)
    ("MLX fp32", "MLX (Metal)", "cuda_fp32", "results/parity_cuda_fp32_mlx_float32_strict.json", "fp32"),
    ("MLX fp16", "MLX (Metal)", "cuda_fp16", "results/parity_cuda_fp16_mlx_float16_strict.json", "fp16"),
    ("MLX fp32 + FastVAR", "MLX (Metal)", "cuda_fp32_fastvar",
     "results/parity_cuda_fp32_fastvar_mlx_float32_fastvar_strict.json", "fp32_fastvar"),
    ("MLX fp16 + FastVAR", "MLX (Metal)", "cuda_fp16_fastvar",
     "results/parity_cuda_fp16_fastvar_mlx_float16_fastvar_strict.json", "fp16_fastvar"),
    ("MPS fp32", "PyTorch MPS", "cuda_fp32", "results/cuda/crosscheck/cuda_fp32__mps_fp32_strict.json", "fp32"),
    ("MPS fp16", "PyTorch MPS", "cuda_fp16", "results/cuda/crosscheck/cuda_fp16__mps_fp16_strict.json", "fp16"),
    ("MPS fp32 + FastVAR", "PyTorch MPS", "cuda_fp32_fastvar",
     "results/cuda/crosscheck/cuda_fp32_fastvar__mps_fp32_macfastvar_strict.json", "fp32_fastvar"),
    ("MPS fp16 + FastVAR", "PyTorch MPS", "cuda_fp16_fastvar",
     "results/cuda/crosscheck/cuda_fp16_fastvar__mps_fp16_macfastvar_strict.json", "fp16_fastvar"),
]
# NVIDIA-side strict error budgets (what two correct implementations / precisions differ by)
BUDGETS = {
    "fp32": ("results/cuda/crosscheck/cpu_fp32__cuda_fp32_strict.json", "official CUDA vs. upstream on Mac CPU, fp32"),
    "fp16": ("results/cuda/crosscheck/cuda_fp32__cuda_fp16_strict.json", "official fp16 autocast vs. official fp32"),
    "fp32_fastvar": ("results/cuda/crosscheck/cuda_fp32_fastvar__cuda_fp32_macfastvar_strict.json",
                     "Mac FastVAR vs. official FastVAR, same GPU, fp32"),
    "fp16_fastvar": ("results/cuda/crosscheck/cuda_fp32_fastvar__cuda_fp16_fastvar_strict.json",
                     "official FastVAR fp16 vs. fp32"),
}


def agg(path):
    d = json.load(open(path))
    rows = d["rows"] if isinstance(d, dict) else d
    rel = lambda r, ks: max(r["logits"][k]["rel"] for k in ks)
    text = [r["text"] for r in rows if "text" in r]
    return {"n": len(rows),
            "text_cos": min((t.get("min_real_cos", t.get("min_pos_cos")) for t in text), default=None),
            "logit_rel_0_11": max(rel(r, range(12)) for r in rows),
            "logit_rel_12_13": max(rel(r, (12, 13)) for r in rows),
            "kl_max": max(max(l["kl"] for l in r["logits"]) for r in rows),
            "top1_min": min(min(l["top1"] for l in r["logits"]) for r in rows),
            "fhat_rel_max": max(max(r["fhat"]) for r in rows),
            "decoder_psnr_min": min(r["decoder_only_psnr"] for r in rows),
            "image_psnr_min": min(r["image_psnr"] for r in rows),
            "image_psnr_median": sorted(r["image_psnr"] for r in rows)[len(rows) // 2]}


def sci(x):
    if x is None:
        return "--"
    if x == 0:
        return "0"
    if abs(x) < 1e-2 or abs(x) >= 1e4:
        m, e = f"{x:.1e}".split("e")
        return f"{m}e{int(e)}"
    return f"{x:.3f}"


def tex_sci(x):
    s = sci(x)
    if "e" in s:
        m, e = s.split("e")
        return f"${m}{{\\times}}10^{{{e}}}$"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    a = ap.parse_args()
    R = lambda p: os.path.join(a.root, p)
    budgets = {k: agg(R(p)) for k, (p, _) in BUDGETS.items() if os.path.exists(R(p))}
    rows, present = [], 0
    for label, impl, ref, path, bkey in CHECKS:
        r = agg(R(path)) if os.path.exists(R(path)) else None
        present += r is not None
        rows.append((label, impl, ref, path, bkey, r))
    cols = ["n", "text_cos", "logit_rel_0_11", "logit_rel_12_13", "kl_max", "top1_min", "fhat_rel_max",
            "decoder_psnr_min", "image_psnr_min", "image_psnr_median"]
    md = ["# Apple-GPU validation against the official CUDA references (strict teacher forcing)\n",
          "Worst case over the 4 reference prompts unless noted. `logit rel 0–11` = sampling calls before FastVAR's "
          "pruned scales; `12–13` = the 48×48 and 64×64 scales. Budget rows = the NVIDIA-side strict difference "
          "between two correct runs (see results/cuda/SUMMARY.md).\n",
          "| check | reference | " + " | ".join(cols) + " |", "|---|---" + "|---" * len(cols) + "|"]
    for label, impl, ref, path, bkey, r in rows:
        if r is None:
            md.append(f"| {label} | {ref} | " + " | ".join(["pending"] + ["–"] * (len(cols) - 1)) + " |")
            continue
        md.append(f"| {label} | {ref} | " + " | ".join(sci(r[c]) if c != "n" else str(r[c]) for c in cols) + " |")
        b = budgets.get(bkey)
        if b:
            md.append(f"| ↳ budget: {BUDGETS[bkey][1]} | | " + " | ".join(sci(b[c]) if c != "n" else str(b[c])
                                                                          for c in cols) + " |")
    out_md = R("results/cuda/APPLE_VALIDATION.md")
    os.makedirs(os.path.dirname(out_md), exist_ok=True)
    open(out_md, "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))
    print("wrote", out_md)
    if not present:
        print("no Apple-GPU results yet: the LaTeX table is not written (the report shows the pending text)")
        return
    tex = ["% generated by cuda/summarize_mac.py -- do not edit",
           "\\begin{table}[h]\\centering\\small",
           "\\caption{Strict teacher-forced parity of the Mac implementations on the Apple GPU against the official CUDA "
           "references (worst case over 4 prompts). Logit relative error is split into the unpruned scales (sampling "
           "calls 0--11) and the two scales FastVAR prunes (12--13). Grey rows: NVIDIA-side budget, the strict difference "
           "between two correct runs.}\\label{tab:cuda-apple-validation}",
           "\\begin{tabular}{@{}llccccc@{}}\\toprule",
           "Check & Reference & Logit rel.\\ (0--11) & Logit rel.\\ (12--13) & KL max & Image PSNR min / med.\\ (dB) "
           "& Decoder PSNR (dB)\\\\\\midrule"]
    for label, impl, ref, path, bkey, r in rows:
        refc = "\\code{" + ref + "}"
        if r is None:
            tex.append(f"{label} & {refc} & \\multicolumn{{5}}{{c}}{{\\emph{{pending}}}}\\\\")
            continue
        tex.append(f"{label} & {refc} & {tex_sci(r['logit_rel_0_11'])} & {tex_sci(r['logit_rel_12_13'])} & "
                   f"{tex_sci(r['kl_max'])} & {r['image_psnr_min']:.1f} / {r['image_psnr_median']:.1f} & "
                   f"{r['decoder_psnr_min']:.1f}\\\\")
        b = budgets.get(bkey)
        if b:
            tex.append(f"\\quad\\textcolor{{gray}}{{budget}} & & \\textcolor{{gray}}{{{tex_sci(b['logit_rel_0_11'])}}} & "
                       f"\\textcolor{{gray}}{{{tex_sci(b['logit_rel_12_13'])}}} & \\textcolor{{gray}}{{{tex_sci(b['kl_max'])}}} & "
                       f"\\textcolor{{gray}}{{{b['image_psnr_min']:.1f} / {b['image_psnr_median']:.1f}}} & "
                       f"\\textcolor{{gray}}{{{b['decoder_psnr_min']:.1f}}}\\\\")
    tex += ["\\bottomrule\\end{tabular}\\end{table}"]
    out_tex = R("report/cuda/generated/apple_validation_table.tex")
    os.makedirs(os.path.dirname(out_tex), exist_ok=True)
    open(out_tex, "w").write("\n".join(tex) + "\n")
    print("wrote", out_tex)


if __name__ == "__main__":
    main()
