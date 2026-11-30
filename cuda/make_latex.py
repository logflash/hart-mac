"""Generate the data-driven parts of the CUDA report sections (report/cuda/*.tex) from the raw results.

  python -m cuda.make_latex        # any env with Pillow; reads results/, writes report/cuda/generated + figures

Writes report/cuda/generated/: cuda_macros.tex (\\providecommand values, prefix \\Cuda...), tab_cuda_env.tex,
tab_cuda_parity.tex, tab_cuda_latency.tex, tab_cuda_memory.tex, tab_cuda_quality.tex, tab_cuda_paired.tex,
tab_paper_prompts.tex, fig_paper_prompts.tex; and report/cuda/figures/paper_prompts/<column>/<id>.jpg (512 px).
Mac paper-prompt folders (results/paper_figs/torch_mps_*, mlx_*), when present, are added as extra figure columns.
The Apple-GPU validation table is written separately by cuda/summarize_mac.py.
"""
import glob
import json
import os
import statistics

from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
R = lambda *p: os.path.join(ROOT, "results", *p)
GEN = os.path.join(ROOT, "report", "cuda", "generated")
FIG = os.path.join(ROOT, "report", "cuda", "figures", "paper_prompts")


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def last_by(rows, key):
    return {r[key]: r for r in rows}


def tex_escape(s):
    rep = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{",
           "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(rep.get(c, c) for c in s)


def sci(x, d=1):
    if x == 0:
        return "0"
    m, e = f"{x:.{d}e}".split("e")
    return f"${m}{{\\times}}10^{{{int(e)}}}$"


def parity(path):
    d = json.load(open(path))
    rows = d["rows"] if isinstance(d, dict) else d
    return {"n": len(rows),
            "rel": max(max(l["rel"] for l in r["logits"]) for r in rows),
            "rel_0_11": max(max(r["logits"][k]["rel"] for k in range(12)) for r in rows),
            "rel_12_13": max(max(r["logits"][k]["rel"] for k in (12, 13)) for r in rows),
            "kl": max(max(l["kl"] for l in r["logits"]) for r in rows),
            "top1": min(min(l["top1"] for l in r["logits"]) for r in rows),
            "fhat": max(max(r["fhat"]) for r in rows),
            "psnr_min": min(r["image_psnr"] for r in rows), "psnr_max": max(r["image_psnr"] for r in rows),
            "psnr_med": statistics.median(r["image_psnr"] for r in rows),
            "dec_min": min(r["decoder_only_psnr"] for r in rows),
            "g0": max(r["logits"][0]["rel"] for r in rows), "g13": max(r["logits"][13]["rel"] for r in rows)}


def main():
    os.makedirs(GEN, exist_ok=True)
    M = {}  # macros
    # ------------------------------------------------------------------ hardware / software
    paper_run = json.load(open(R("paper_figs", "cuda_fp16_half_offload", "run.json")))
    m = paper_run["machine"]
    gpu = [s.strip() for s in m["gpu"].split(",")]
    pk = m["packages"]
    build = m["hart_backend_build"]
    M.update(CudaGPU="NVIDIA GeForce RTX 4070 Laptop GPU", CudaVRAM=f"{int(gpu[2].split()[0]) / 1024:.0f}\\,GB",
             CudaDriver=gpu[1], CudaDriverAPI=m["cuda_driver_api"], CudaTorch=pk["torch"], CudaRuntime=m["torch_cuda"],
             CudacuDNN=f"{m['cudnn'] // 1000}.{m['cudnn'] // 100 % 10}.{m['cudnn'] % 100}",
             CudaTransformers=pk["transformers"], CudaFlashAttn=pk["flash_attn"], CudaNvcc="12.1.105",
             CudaCPU=m["cpu"].replace("(R)", "").replace("(TM)", ""), CudaRAM=f"{round(m['ram_gb'] / 1.0737):.0f}\\,GiB",
             CudaOS=m["os"], CudaKernel=m["kernel"], CudaPython=m["python"],
             CudaUpstreamCommit=m["upstream"]["commit"][:7], CudaFastVARCommit=m["fastvar"]["commit"][:7],
             CudaComputeCap=gpu[3])
    env_rows = [
        ("GPU", f"{M['CudaGPU']}, {M['CudaVRAM']}, compute capability {gpu[3]}, max SM clock {gpu[4]}"),
        ("Driver", f"{gpu[1]} (CUDA driver API {m['cuda_driver_api']}); laptop on AC power"),
        ("CPU / RAM / OS", f"{M['CudaCPU']}, {M['CudaRAM']}, {m['os']}, Linux {m['kernel']}"),
        ("Runtime (upstream pins)", f"Python {m['python']}, PyTorch {pk['torch']} (CUDA {m['torch_cuda']}, cuDNN "
                                    f"{M['CudacuDNN']}), transformers {pk['transformers']}, NumPy {pk['numpy']}"),
        ("HART kernels", "\\code{hart_backend} built from upstream \\code{hart/kernels} with nvcc 12.1.105 and "
                         "GCC 12.4 for sm\\_89"),
        ("Attention", f"PyTorch SDPA (official HART); flash-attn {pk['flash_attn']} (official FastVAR, which requires it)"),
        ("Code", f"\\code{{mit-han-lab/hart}} @ \\code{{{M['CudaUpstreamCommit']}}}, FastVAR @ "
                 f"\\code{{{M['CudaFastVARCommit']}}} (both unmodified)"),
        ("Weights", "\\code{hart-0.7b-1024px} @ \\code{b1521ff} (EMA), \\code{Qwen2-VL-1.5B-Instruct} @ \\code{6e5b539}"),
        ("Metrics env", "PyTorch 2.15.0, clean-fid 0.1.35, open-clip-torch 4.2.2 (as the Mac's \\code{.venv-ref}); "
                        "SciPy pinned $<$1.16 for clean-fid"),
    ]
    tab = ["% generated by cuda/make_latex.py", "\\begin{table}[h]\\centering\\small",
           "\\caption{NVIDIA machine and software of the CUDA reference track.}\\label{tab:cuda-env}",
           "\\begin{tabular}{@{}lp{0.72\\linewidth}@{}}\\toprule"]
    tab += [f"{k} & {v}\\\\" for k, v in env_rows] + ["\\bottomrule\\end{tabular}\\end{table}"]
    open(os.path.join(GEN, "tab_cuda_env.tex"), "w").write("\n".join(tab) + "\n")

    # ------------------------------------------------------------------ validation
    X = lambda name: parity(R("cuda", "crosscheck", name + ".json"))
    cpu = X("cpu_fp32__cuda_fp32_strict")
    free = X("cpu_fp32__cuda_fp32")
    shim = X("cuda_fp32__cpu_fp32_strict")
    f16 = X("cuda_fp32__cuda_fp16_strict")
    f16h = X("cuda_fp32__cuda_fp16_half_strict")
    fv_cpu = X("cpu_fp32_fastvar__cuda_fp32_fastvar_strict")
    fv_gpu = X("cuda_fp32_fastvar__cuda_fp32_macfastvar_strict")
    fv16 = X("cuda_fp32_fastvar__cuda_fp16_fastvar_strict")
    det = X("cuda_fp32__cuda_fp32")
    mlx32 = parity(R("parity_cpu_fp32_mlx_float32_strict.json"))
    mlx16 = parity(R("parity_cpu_fp32_mlx_float16_strict.json"))
    mlxfv = parity(R("parity_cpu_fp32_fastvar_mlx_float32_fastvar_strict.json"))
    diag = json.load(open(glob.glob(R("cuda", "fastvar_diag", "compare_*.json"))[0]))
    fs = diag["first_swap"]
    M.update(CudaCPURel=sci(cpu["rel"]), CudaCPUKL=sci(cpu["kl"]), CudaCPUPSNR=f"{cpu['psnr_min']:.0f}",
             CudaShimRel=sci(shim["rel"]), CudaShimPSNR=f"{shim['psnr_min']:.0f}",
             CudaMLXRel=sci(mlx32["rel"]), CudaMLXPSNR=f"{mlx32['psnr_min']:.0f}",
             CudaFPSixteenRel=sci(f16["rel"]), CudaFPSixteenKL=sci(f16["kl"]),
             CudaFPSixteenPSNR=f"{f16['psnr_min']:.0f}--{f16['psnr_max']:.0f}",
             CudaMLXFPSixteenRel=sci(mlx16["rel"]), CudaMLXFPSixteenKL=sci(mlx16["kl"]),
             CudaMLXFPSixteenPSNR=f"{mlx16['psnr_min']:.0f}--{mlx16['psnr_max']:.0f}",
             CudaFreeFinalRel=f"{free['g13']:.2f}", CudaFreeGrowth=f"{(free['g13'] / free['g0']) ** (1 / 13):.1f}",
             CudaFVUnprunedRel=sci(fv_gpu["rel_0_11"]), CudaFVGpuPrunedRel=sci(fv_gpu["rel_12_13"]),
             CudaFVCpuPrunedRel=f"{fv_cpu['rel_12_13']:.3f}", CudaFVFlipGap=sci(fs["gap_a"][0] if fs["swapped_cond"] else fs["gap_a"][1]),
             CudaFVFlipScale=str(fs["scale"]), CudaFVFlipBlock=str(fs["block"]),
             CudaFVSwapCalls=f"{diag['calls_with_swaps']}", CudaFVCalls=f"{diag['calls']}",
             CudaFVCpuUnprunedRel=sci(fv_cpu["rel_0_11"]), CudaMLXFVUnprunedRel=sci(mlxfv["rel_0_11"]),
             CudaMLXFVPrunedRel=f"{mlxfv['rel_12_13']:.3f}",
             CudaFVSixteenUnprunedRel=sci(fv16["rel_0_11"]), CudaFVSixteenPrunedRel=f"{fv16['rel_12_13']:.2f}",
             CudaFPSixteenUnprunedRel=sci(f16["rel_0_11"]))
    prow = lambda lab, p: (f"{lab} & {sci(p['rel'])} & {sci(p['kl'])} & {p['top1']:.4f} & {sci(p['fhat'])} & "
                           f"{p['psnr_min']:.1f} / {p['psnr_med']:.1f}\\\\")
    tab = ["% generated by cuda/make_latex.py", "\\begin{table}[t]\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}",
           "\\caption{Strict teacher-forced agreement (worst case over the 4 reference prompts; every random draw "
           "injected, every scale restarted from the reference). The official CUDA run sets the scale of a correct "
           "port's error: the Mac's MLX numbers (from \\code{results/parity\\_cpu\\_fp32\\_*}) fall within it.}"
           "\\label{tab:cuda-parity}",
           "\\begin{tabular}{@{}lccccc@{}}\\toprule",
           "Run $\\leftarrow$ reference & Logit rel.\\ & KL & Top-1 & $\\hat f$ rel.\\ & Image PSNR min / med.\\ (dB)\\\\\\midrule",
           "\\multicolumn{6}{@{}l}{\\emph{fp32}}\\\\",
           prow("Official CUDA $\\leftarrow$ Mac CPU ref.", cpu),
           prow("Mac PyTorch path (CPU) $\\leftarrow$ CUDA", shim),
           prow("MLX (Mac) $\\leftarrow$ Mac CPU ref.", mlx32),
           f"Official CUDA $\\leftarrow$ itself & 0 & 0 & 1 & 0 & bit-identical\\\\",
           "\\multicolumn{6}{@{}l}{\\emph{fp16 vs.\\ fp32 (precision budget)}}\\\\",
           prow("Official fp16 autocast $\\leftarrow$ CUDA fp32", f16),
           prow("Official fp16 weights $\\leftarrow$ CUDA fp32", f16h),
           prow("MLX fp16 (Mac) $\\leftarrow$ Mac CPU ref.", mlx16),
           "\\multicolumn{6}{@{}l}{\\emph{FastVAR (fp32)}}\\\\",
           prow("Official FastVAR $\\leftarrow$ Mac FastVAR CPU ref.", fv_cpu),
           prow("Mac FastVAR on CUDA $\\leftarrow$ official FastVAR", fv_gpu),
           prow("MLX FastVAR (Mac) $\\leftarrow$ Mac FastVAR CPU ref.", mlxfv),
           prow("Official FastVAR fp16 $\\leftarrow$ fp32", fv16),
           "\\bottomrule\\end{tabular}\\end{table}"]
    open(os.path.join(GEN, "tab_cuda_parity.tex"), "w").write("\n".join(tab) + "\n")
    assert det["rel"] == 0

    # ------------------------------------------------------------------ performance
    bench = last_by(jl(R("cuda", "bench.jsonl")), "variant")
    V = {"cuda_fp16_half_offload": "HART (SDPA)", "cuda_fp16_half_flash_offload": "HART (flash-attn)",
         "cuda_fp16_half_fastvar_offload": "HART + FastVAR (official)",
         "cuda_fp16_half_macfastvar_offload": "HART + Mac FastVAR"}
    st = lambda v, k: bench[v]["stages"][k]["median"]
    hb, fb = "cuda_fp16_half_offload", "cuda_fp16_half_fastvar_offload"
    M.update(CudaHARTTotal=f"{st(hb, 'total'):.2f}", CudaFVTotal=f"{st(fb, 'total'):.2f}",
             CudaFVSpeedup=f"{st(hb, 'total') / st(fb, 'total'):.2f}",
             CudaFVFinalSpeedup=f"{st(hb, 'final_scale') / st(fb, 'final_scale'):.2f}",
             CudaHARTFinal=f"{st(hb, 'final_scale'):.2f}", CudaFVFinal=f"{st(fb, 'final_scale'):.2f}",
             CudaTextLoad=f"{st(hb, 'text_load'):.2f}",
             CudaHARTNoLoad=f"{st(hb, 'total') - st(hb, 'text_load'):.2f}",
             CudaFVNoLoad=f"{st(fb, 'total') - st(fb, 'text_load'):.2f}",
             CudaHARTCached=f"{bench[hb]['cached_prompt_total']['median']:.2f}",
             CudaFVCached=f"{bench[fb]['cached_prompt_total']['median']:.2f}",
             CudaFlashTotal=f"{st('cuda_fp16_half_flash_offload', 'total'):.2f}",
             CudaMacFVTotal=f"{st('cuda_fp16_half_macfastvar_offload', 'total'):.2f}",
             CudaHARTPeak=f"{bench[hb]['torch_peak_allocated_gb']:.2f}", CudaFVPeak=f"{bench[fb]['torch_peak_allocated_gb']:.2f}",
             CudaHARTFinalPeak=f"{bench[hb]['peak_alloc_by_stage_gb']['final_scale']:.2f}",
             CudaFVFinalPeak=f"{bench[fb]['peak_alloc_by_stage_gb']['final_scale']:.2f}",
             CudaHARTNVML=f"{bench[hb]['nvml_peak_gb']:.2f}", CudaFVNVML=f"{bench[fb]['nvml_peak_gb']:.2f}",
             CudaRuns=str(bench[hb]["stages"]["total"]["n"]))
    oom = [v for v, b in bench.items() if "error" in b]
    M["CudaOOMCount"] = str(len(oom))
    mac = last_by(jl(R("bench.jsonl")), "variant")  # the Mac's own benchmark records (Apple M4 Pro)
    mt = lambda v, k="total": mac[v]["stages"][k]["median"]
    M.update(CudaMacChip=" ".join(l.split(":")[1].strip() for l in mac["mlx_fp16"]["machine"]["hardware"].splitlines()
                                  if "Chip" in l),
             CudaMacMLXTotal=f"{mt('mlx_fp16'):.2f}", CudaMacMLXFVTotal=f"{mt('mlx_fp16_fastvar'):.2f}",
             CudaMacMPSTotal=f"{mt('torch_mps_fp16'):.2f}",
             CudaMacFVSpeedup=f"{mt('mlx_fp16') / mt('mlx_fp16_fastvar'):.2f}",
             CudaMacFinalShare=f"{100 * mt('mlx_fp16', 'final_scale') / mt('mlx_fp16'):.0f}",
             CudaHARTFinalShare=f"{100 * st(hb, 'final_scale') / (st(hb, 'total') - st(hb, 'text_load')):.0f}",
             CudaVsMLX=f"{mt('mlx_fp16') / (st(hb, 'total') - st(hb, 'text_load')):.1f}",
             CudaVsMPS=f"{mt('torch_mps_fp16') / (st(hb, 'total') - st(hb, 'text_load')):.1f}")
    keys = [("text_load", "Text-weight copy"), ("text", "Text encoder"), ("ar_loop", "AR loop (scales 1--48)"),
            ("final_scale", "Final scale ($64^2$)"), ("diffusion", "Residual diffusion"), ("decode", "VAE decode")]
    cols = list(V)
    tab = ["% generated by cuda/make_latex.py", "\\begin{table}[t]\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}",
           f"\\caption{{Latency on the {M['CudaGPU']} (s, median of {M['CudaRuns']} runs over the 10 validation prompts; "
           "batch 1, $1024^2$; fp16 weights + fp16 autocast; text-encoder weights copied host$\\to$GPU per prompt). "
           "p10--p90 of the total in brackets.}\\label{tab:cuda-latency}",
           "\\begin{tabular}{@{}l" + "c" * len(cols) + "@{}}\\toprule",
           "Stage & " + " & ".join(V[c] for c in cols) + "\\\\\\midrule"]
    for k, lab in keys:
        tab.append(lab + " & " + " & ".join(f"{st(c, k):.3f}" for c in cols) + "\\\\")
    tab.append("\\midrule\\textbf{Total} & " + " & ".join(
        f"\\textbf{{{st(c, 'total'):.2f}}} [{bench[c]['stages']['total']['p10']:.2f}--{bench[c]['stages']['total']['p90']:.2f}]"
        for c in cols) + "\\\\")
    tab.append("Total without text-weight copy & " + " & ".join(f"{st(c, 'total') - st(c, 'text_load'):.2f}" for c in cols) + "\\\\")
    tab.append("Cached prompt (HART only) & " + " & ".join(f"{bench[c]['cached_prompt_total']['median']:.2f}" for c in cols) + "\\\\")
    tab.append("Untimed total (no stage syncs) & " + " & ".join(f"{bench[c]['untimed_total']['median']:.2f}" for c in cols) + "\\\\")
    tab.append("Speed-up vs.\\ HART (SDPA) & " + " & ".join(f"{st(hb, 'total') / st(c, 'total'):.2f}$\\times$" for c in cols) + "\\\\")
    tab += ["\\bottomrule\\end{tabular}\\end{table}"]
    open(os.path.join(GEN, "tab_cuda_latency.tex"), "w").write("\n".join(tab) + "\n")

    mk = [("ar_loop", "AR loop"), ("final_scale", "Final scale"), ("diffusion", "Diffusion"), ("decode", "Decode")]
    tab = ["% generated by cuda/make_latex.py", "\\begin{table}[t]\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}",
           "\\caption{Peak GPU memory (GB, $10^9$ bytes; max over the measured runs). Per-stage values are PyTorch's "
           "peak allocated tensor memory since the previous stage boundary; the whole-run peak falls in the text phase, "
           "when the copied text-encoder weights sit next to HART. NVML = device memory of the process (CUDA "
           "context, cuBLAS/cuDNN workspaces and allocator cache included).}\\label{tab:cuda-memory}",
           "\\begin{tabular}{@{}l" + "c" * len(cols) + "@{}}\\toprule",
           "Peak & " + " & ".join(V[c] for c in cols) + "\\\\\\midrule"]
    for k, lab in mk:
        tab.append(lab + " (allocated) & " + " & ".join(f"{bench[c]['peak_alloc_by_stage_gb'][k]:.2f}" for c in cols) + "\\\\")
    tab.append("Whole run (allocated) & " + " & ".join(f"{bench[c]['torch_peak_allocated_gb']:.2f}" for c in cols) + "\\\\")
    tab.append("Whole run (reserved) & " + " & ".join(f"{bench[c]['torch_peak_reserved_gb']:.2f}" for c in cols) + "\\\\")
    tab.append("Whole run (NVML, device) & " + " & ".join(f"{bench[c]['nvml_peak_gb']:.2f}" for c in cols) + "\\\\")
    tab += ["\\bottomrule\\end{tabular}\\end{table}"]
    open(os.path.join(GEN, "tab_cuda_memory.tex"), "w").write("\n".join(tab) + "\n")

    # ------------------------------------------------------------------ quality
    cq = last_by(jl(R("cuda", "quality.jsonl")), "dir")
    cs = json.load(open(R("cuda", "quality_stats.json")))
    mq = {os.path.basename(r["dir"].rstrip("/")): r for r in jl(R("quality.jsonl"))}
    ms = json.load(open(R("quality_stats.json")))
    drift = json.load(open(R("cuda", "metric_drift.json")))
    Q = [("cuda_fp16_half", "CUDA", "HART (official, SDPA)", cq["results/cuda/images/cuda_fp16_half"], cs["cuda_fp16_half"]),
         ("cuda_fp16_half_flash", "CUDA", "HART (official, flash-attn)", cq["results/cuda/images/cuda_fp16_half_flash"],
          cs["cuda_fp16_half_flash"]),
         ("cuda_fp16_half_fastvar", "CUDA", "HART + FastVAR (official)", cq["results/cuda/images/cuda_fp16_half_fastvar"],
          cs["cuda_fp16_half_fastvar"]),
         ("torch_mps_fp16", "MPS", "upstream PyTorch (fp16 autocast)", mq["torch_mps_fp16"], ms["torch_mps_fp16"]),
         ("mlx_fp16", "MLX", "MLX port fp16", mq["mlx_fp16"], ms["mlx_fp16"]),
         ("mlx_fp32", "MLX", "MLX port fp32", mq["mlx_fp32"], ms["mlx_fp32"]),
         ("mlx_fp16_fastvar", "MLX", "MLX port fp16 + FastVAR", mq["mlx_fp16_fastvar"], ms["mlx_fp16_fastvar"])]
    tab = ["% generated by cuda/make_latex.py", "\\begin{table}[t]\\centering\\small",
           "\\caption{Image quality on the same 150 MJHQ-30K prompts and seeds (15 per category) with the same metrics: "
           "FID and KID against all 30{,}000 MJHQ-30K images (clean-fid, Inception-v3), KID with a 95\\% bootstrap CI "
           "(\\code{eval/stats.py}, fixed 2{,}000-image reference subset), CLIP score (ViT-L/14). Mac rows: the Mac's own "
           "scoring.}\\label{tab:cuda-quality}",
           "\\begin{tabular}{@{}llccc@{}}\\toprule",
           "Platform & Configuration & FID & KID$\\times10^3$ [95\\% CI] & CLIP\\\\\\midrule"]
    for _, plat, lab, q, s in Q:
        tab.append(f"{plat} & {lab} & {q['fid']:.1f} & {1e3 * s['kid']:.2f} [{1e3 * s['kid_ci'][0]:.2f}, "
                   f"{1e3 * s['kid_ci'][1]:.2f}] & {s.get('clip', q['clip']):.2f}\\\\")
    tab += ["\\bottomrule\\end{tabular}\\end{table}"]
    open(os.path.join(GEN, "tab_cuda_quality.tex"), "w").write("\n".join(tab) + "\n")
    BL = {"mlx_fp16": "MLX fp16", "torch_mps_fp16": "MPS fp16", "mlx_fp32": "MLX fp32",
          "mlx_fp16_fastvar": "MLX fp16 + FastVAR", "cuda_fp16_half": "CUDA HART"}
    pairs = [("cuda_fp16_half", "CUDA HART", ["torch_mps_fp16", "mlx_fp16", "mlx_fp32"]),
             ("cuda_fp16_half_fastvar", "CUDA HART + FastVAR", ["mlx_fp16_fastvar", "cuda_fp16_half", "mlx_fp16"]),
             ("cuda_fp16_half_flash", "CUDA HART (flash-attn)", ["cuda_fp16_half"])]
    tab = ["% generated by cuda/make_latex.py", "\\begin{table}[t]\\centering\\small",
           "\\caption{Paired differences on the same prompts (variant $-$ baseline) with 95\\% paired-bootstrap CIs "
           "(1{,}000 resamples). All features and CLIP scores computed on the same device (Mac sets re-featurized on "
           "CUDA). Every interval contains zero.}\\label{tab:cuda-paired}",
           "\\begin{tabular}{@{}llcc@{}}\\toprule",
           "Variant & Baseline & $\\Delta$KID$\\times10^3$ [95\\% CI] & $\\Delta$CLIP [95\\% CI]\\\\\\midrule"]
    allzero = True
    for v, lab, bases in pairs:
        for b in bases:
            x = cs[v][f"vs_{b}"]
            allzero &= x["dkid_ci"][0] <= 0 <= x["dkid_ci"][1] and x["dclip_ci"][0] <= 0 <= x["dclip_ci"][1]
            tab.append(f"{lab} & {BL[b]} & {1e3 * x['dkid']:+.2f} [{1e3 * x['dkid_ci'][0]:+.2f}, {1e3 * x['dkid_ci'][1]:+.2f}]"
                       f" & {x['dclip']:+.2f} [{x['dclip_ci'][0]:+.2f}, {x['dclip_ci'][1]:+.2f}]\\\\")
    tab += ["\\bottomrule\\end{tabular}\\end{table}"]
    assert allzero, "a paired CI excludes zero: revise the section text"
    open(os.path.join(GEN, "tab_cuda_paired.tex"), "w").write("\n".join(tab) + "\n")
    dv = [x for k, x in drift.items() if k != "scored_with"]
    M.update(CudaQFIDHART=f"{Q[0][3]['fid']:.1f}", CudaQFIDFV=f"{Q[2][3]['fid']:.1f}",
             CudaQKIDHART=f"{1e3 * Q[0][4]['kid']:.2f}", CudaQKIDFV=f"{1e3 * Q[2][4]['kid']:.2f}",
             CudaQCLIPHART=f"{Q[0][4]['clip']:.2f}", CudaQCLIPFV=f"{Q[2][4]['clip']:.2f}",
             CudaDriftFID=f"{max(abs(x['fid_cuda'] - x['fid_mac_features']) for x in dv):.3f}",
             CudaDriftCLIP=sci(max(x["clip_abs_diff_max"] for x in dv)),
             CudaDriftFeat=sci(max(x["feat_rel"] for x in dv)),
             CudaFIDSeedNoise=f"{abs(mq['mlx_fp16_seedoff1000']['fid'] - mq['mlx_fp16']['fid']):.1f}",
             CudaFIDSpread=f"{max(x[3]['fid'] for x in Q) - min(x[3]['fid'] for x in Q):.1f}")

    # ------------------------------------------------------------------ paper prompts
    prompts = json.load(open(R("paper_figs", "prompts.json"), encoding="utf-8"))["prompts"]
    cols = [("paper_hart", "HART paper (authors' image)")]
    names = {"cuda_fp16_half_offload": "CUDA HART", "cuda_fp16_half_fastvar_offload": "CUDA HART + FastVAR",
             "torch_mps_fp16": "MPS HART", "torch_mps_fp16_fastvar": "MPS HART + FastVAR",
             "mlx_fp16": "MLX HART", "mlx_fp16_fastvar": "MLX HART + FastVAR"}
    runs = {}
    for n in names:
        p = R("paper_figs", n, "run.json")
        if os.path.exists(p):
            runs[n] = json.load(open(p, encoding="utf-8"))
            cols.append((n, names[n]))
    for c, _ in cols:
        os.makedirs(os.path.join(FIG, c), exist_ok=True)
        for p in prompts:
            src = next(f for f in (R("paper_figs", c, p["id"] + e) for e in (".png", ".jpg")) if os.path.exists(f))
            Image.open(src).convert("RGB").resize((512, 512), Image.LANCZOS).save(
                os.path.join(FIG, c, p["id"] + ".jpg"), quality=90)
    lat = {n: {im["id"]: im["latency_s"]["total"] for im in r["images"]} for n, r in runs.items()}
    tab = ["% generated by cuda/make_latex.py", "\\begin{table}[t]\\centering\\footnotesize",
           "\\caption{The ten prompts of HART Figures 11--12, verbatim (caption-expanded where the figure shortens them), "
           "with their fixed seeds and the end-to-end latency (s, median of 3 runs) of each configuration.}"
           "\\label{tab:cuda-paper-prompts}",
           "\\begin{tabular}{@{}lcp{0.56\\linewidth}" + "c" * len(runs) + "@{}}\\toprule",
           "ID & Seed & Prompt & " + " & ".join(names[n].replace("HART + ", "+ ") for n in runs) + "\\\\\\midrule"]
    for p in prompts:
        tab.append(f"{p['id']} & {p['seed']} & {tex_escape(p['prompt'])} & " +
                   " & ".join(f"{lat[n][p['id']]:.2f}" for n in runs) + "\\\\")
    tab += ["\\bottomrule\\end{tabular}\\end{table}"]
    open(os.path.join(GEN, "tab_paper_prompts.tex"), "w", encoding="utf-8").write("\n".join(tab) + "\n")
    w = f"{min(0.78 / len(cols), 0.235):.3f}\\textwidth"  # 5 rows must fit in the text height
    fig = ["% generated by cuda/make_latex.py"]
    for f in (11, 12):
        fig += ["\\begin{figure}[p]\\centering\\footnotesize\\setlength{\\tabcolsep}{1.5pt}",
                "\\begin{tabular}{@{}l" + "c" * len(cols) + "@{}}",
                " & " + " & ".join(f"\\parbox{{{w}}}{{\\centering {lab}}}" for _, lab in cols) + "\\\\"]
        for p in [q for q in prompts if q["figure"] == f]:
            label = tex_escape(p["label"])
            # \textwidth, not \linewidth: inside a table cell \linewidth may be the cell's own width
            fig.append(f"\\parbox[c]{{0.19\\textwidth}}{{\\scriptsize\\raggedright\\textbf{{{p['id']}}} "
                       f"(seed {p['seed']})\\\\ {label}}} & " +
                       " & ".join(f"\\raisebox{{-0.5\\height}}{{\\includegraphics[width={w}]"
                                  f"{{cuda/figures/paper_prompts/{c}/{p['id']}.jpg}}}}" for c, _ in cols) + "\\\\[1pt]")
        fig += ["\\end{tabular}",
                f"\\caption{{Prompts of HART Figure~{f}, regenerated at $1024^2$ (shown at reduced size; full prompts in "
                "Table~\\ref{tab:cuda-paper-prompts}). First column: the paper's own HART image (seed and hardware not "
                "stated). Same seed on the same GPU gives the same composition with and without FastVAR; the same seed "
                f"on different devices does not.}}\\label{{fig:cuda-paper-fig{f}}}", "\\end{figure}"]
    open(os.path.join(GEN, "fig_paper_prompts.tex"), "w", encoding="utf-8").write("\n".join(fig) + "\n")
    pr = {n: r["summary_median_over_prompts_s"]["total"] for n, r in runs.items()}
    M.update(CudaPaperHART=f"{pr['cuda_fp16_half_offload']:.2f}", CudaPaperFV=f"{pr['cuda_fp16_half_fastvar_offload']:.2f}",
             CudaPaperIdentical="all" if all(r["all_bit_identical"] for r in runs.values()) else "not all")

    with open(os.path.join(GEN, "cuda_macros.tex"), "w") as f:
        f.write("% generated by cuda/make_latex.py -- values from results/cuda, results/paper_figs, results/*.json\n")
        for k in sorted(M):
            f.write(f"\\providecommand{{\\{k}}}{{{M[k]}}}\n")
    print("wrote", len(M), "macros and", len(os.listdir(GEN)), "generated files to", GEN)


if __name__ == "__main__":
    main()
