"""Round-2 report section: data -> report/generated/round2.tex + figures. Called from make_report_assets.py.

Template placeholders <<KEY>> are filled from results/v2/*.json[l] and the quality statistics; a missing value
renders as '--' so a partial run still compiles.
"""
import glob
import json
import os

import numpy as np

R, V2 = "results", os.path.join("results", "v2")
G, F = os.path.join("report", "generated"), os.path.join("report", "figures")


def jl(p):
    out = {}
    if os.path.exists(p):
        for line in open(p):
            if line.strip():
                r = json.loads(line)
                out[r["variant"]] = r  # last record per variant wins
    return out


def j(p, d=None):
    try:
        return json.load(open(p))
    except Exception:
        return d


def tot(r):
    return r["stages"]["total"]["median"] if r else None


def f2(x, nd=2):
    return "--" if x is None else f"{x:.{nd}f}"


def ci(st, k, scale=1.0, nd=2):
    if not st or f"{k}_ci" not in st:
        return "--"
    lo, hi = st[f"{k}_ci"]
    sig = "$^*$" if (lo > 0 or hi < 0) else ""
    return f"{scale * st[k]:+.{nd}f} [{scale * lo:+.{nd}f}, {scale * hi:+.{nd}f}]{sig}"


def figures(plt):
    am = j(os.path.join(V2, "attn_mass_s13.json"))
    if am:
        fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.2))
        lab = ["txt"] + [str(p) for p in (2, 3, 4, 5, 7, 9, 12, 16, 21, 27, 36, 48, 64)]
        per = np.array(list(am["per_layer"].values()))
        m = np.array(am["mean_mass"])
        ax[0].bar(range(len(m)), m, color="#66c2a5")
        ax[0].errorbar(range(len(m)), m, yerr=[m - per.min(0), per.max(0) - m], fmt="none", ecolor="gray", lw=0.6)
        ax[0].set_yscale("log")
        ax[0].set_ylabel("attention mass")
        tok = np.array(am["stage_tokens"])
        ax[1].bar(range(len(m)), m / tok, color="#fc8d62")
        ax[1].set_yscale("log")
        ax[1].set_ylabel("mass per token")
        for a in ax:
            a.set_xticks(range(len(m)))
            a.set_xticklabels(lab, fontsize=6)
            a.set_xlabel("key stage (tokens per side)")
        fig.subplots_adjust(wspace=0.38)
        fig.savefig(os.path.join(F, "attn_mass.pdf"))
        plt.close(fig)
    qm = j(os.path.join(V2, "quant_microbench.json"))
    if qm:
        fig, ax = plt.subplots(figsize=(4.6, 2.2))
        for layer, c in [("qkv", "#66c2a5"), ("gate/up", "#fc8d62"), ("down", "#8da0cb")]:
            rows = [r for r in qm if r["layer"] == layer]
            rows.sort(key=lambda r: r["rows"])
            ax.semilogx([r["rows"] for r in rows], [r["w4_ms"] / r["fp16_ms"] for r in rows], "-o", ms=2.5, lw=1,
                        color=c, label=f"W4 {layer}")
            ax.semilogx([r["rows"] for r in rows], [r["w8_ms"] / r["fp16_ms"] for r in rows], "--", lw=0.7, color=c)
        ax.axhline(1, color="gray", lw=0.6)
        ax.axvline(512, color="gray", lw=0.6, ls=":")
        ax.set_xlabel("matmul rows (2 CFG sequences x tokens of a scale)")
        ax.set_ylabel("quantized / fp16 time")
        ax.legend(fontsize=6, frameon=False)
        fig.savefig(os.path.join(F, "quant_micro.pdf"))
        plt.close(fig)


def grid(plt, cols, rows, path, size=1.25, titles=None):
    from PIL import Image
    fig, axs = plt.subplots(len(rows), len(cols), figsize=(size * len(cols), size * len(rows)), squeeze=False)
    for i, r in enumerate(rows):
        for jx, (name, pattern) in enumerate(cols):
            ax = axs[i, jx]
            ax.axis("off")
            p = pattern.format(**r)
            if os.path.exists(p) and os.path.getsize(p) > 0:
                ax.imshow(Image.open(p).convert("RGB").resize((256, 256)))
            if i == 0:
                ax.set_title(titles[jx] if titles else name, fontsize=5.5)
    plt.subplots_adjust(wspace=0.03, hspace=0.03)
    fig.savefig(path)
    plt.close(fig)


def showcase(plt, lat):
    cols = [("HART fp16", "results/v2/showcase/hart_fp16/{seed:03d}.png"),
            ("HART best", "results/v2/showcase/hart_best/{seed:03d}.png"),
            ("SDXL-Turbo", "results/v2/showcase/sdxl_turbo/{seed:03d}.png"),
            ("Core ML SDXL", "results/v2/showcase/coreml_sdxl/{seed:03d}.png"),
            ("FLUX.1-schnell", "results/v2/showcase/flux/{seed:03d}.png")]
    titles = [f"HART fp16\n1024$^2$, {f2(lat.get('hart_fp16'), 1)} s", f"HART FastVAR+W4\n1024$^2$, {f2(lat.get('hart_best'), 1)} s",
              f"SDXL-Turbo\n512$^2$, 1 step, {f2(lat.get('sdxl'), 2)} s",
              f"Core ML SDXL\n1024$^2$, 20 steps, {f2(lat.get('coreml'), 0)} s",
              f"FLUX.1-schnell\n1024$^2$, 4 steps, {f2(lat.get('flux'), 0)} s"]
    rows = [{"seed": s} for s in range(4)]
    if all(os.path.isdir(os.path.dirname(c[1])) for c in cols[:2]):
        grid(plt, cols, rows, os.path.join(F, "showcase.pdf"), size=1.35, titles=titles)
        return True
    return False


def failures(plt):
    """Largest paired CLIP drops of HART best vs fp16 (N = all common prompts): the cases to look at."""
    a = j(os.path.join(R, "clip_scores", "images__mlx_best.json"))
    b = j(os.path.join(R, "clip_scores", "images__mlx_fp16.json"))
    if not a or not b:
        return None
    from eval.prompts import quality_set
    items = {p["id"]: p for p in quality_set(50)}
    d = sorted(((a[k] - b[k], k) for k in a if k in b and k in items), key=lambda t: t[0])
    worst = d[:4]
    rows = [{"cat": items[k]["category"], "id": k} for _, k in worst]
    cols = [("fp16", "results/images/mlx_fp16/{cat}/{id}.png"), ("best", "results/images/mlx_best/{cat}/{id}.png"),
            ("FastVAR", "results/images/mlx_fp16_fastvar/{cat}/{id}.png")]
    grid(plt, cols, rows, os.path.join(F, "failures.pdf"), size=1.6,
         titles=["HART fp16", "FastVAR + both W4", "FastVAR"])
    import numpy as np
    dd = np.array([t[0] for t in d])
    cal = {"best_sd": float(dd.std()), "best_frac5": float((dd < -5).mean())}
    c = j(os.path.join(R, "clip_scores", "images__mlx_fp16_seedoff1000.json"))
    if c:
        ds = np.array([c[k] - b[k] for k in c if k in b])
        cal.update({"seed_sd": float(ds.std()), "seed_min": float(ds.min()), "seed_n": len(ds),
                    "seed_frac5": float((ds < -5).mean())})
    return [(dv, items[k]["category"], items[k]["prompt"][:70]) for dv, k in worst], len(d), cal


def fastvar_fig(plt):
    """Random prompts (seed 1, one per listed category) with visible FastVAR artifacts, plus a textured control."""
    import random
    from PIL import Image
    from eval.prompts import quality_set
    items = quality_set(50)
    random.seed(1)
    cats = sorted(set(p["category"] for p in items))
    pick = {c: random.choice([p for p in items if p["category"] == c]) for c in cats}
    rows = [pick[c] for c in ("art", "fashion", "logo", "indoor") if c in pick]
    paths = [(f"results/images/mlx_fp16/{p['category']}/{p['id']}.png",
              f"results/images/mlx_fp16_fastvar/{p['category']}/{p['id']}.png") for p in rows]
    if not all(os.path.exists(a) and os.path.exists(b) for a, b in paths):
        return False
    box = {"art": (20, 420, 276, 676), "fashion": (384, 128, 640, 384), "logo": (40, 600, 296, 856),
           "indoor": (384, 128, 640, 384)}
    fig, axs = plt.subplots(len(rows), 4, figsize=(6.4, 1.6 * len(rows)), squeeze=False)
    for r, (p, (a, b)) in enumerate(zip(rows, paths)):
        ia, ib = Image.open(a).convert("RGB"), Image.open(b).convert("RGB")
        bx = box[p["category"]]
        for c, im in enumerate([ia, ib, ia.crop(bx), ib.crop(bx)]):
            axs[r][c].imshow(im)
            axs[r][c].set_xticks([]), axs[r][c].set_yticks([])
            if r == 0:
                axs[r][c].set_title(["fp16", "FastVAR", "fp16 (crop)", "FastVAR (crop)"][c], fontsize=7)
        axs[r][0].set_ylabel(p["category"], fontsize=7)
    plt.subplots_adjust(wspace=0.03, hspace=0.03)
    fig.savefig(os.path.join(F, "fastvar_artifacts.pdf"))
    plt.close(fig)
    return True


def build(plt):
    os.makedirs(G, exist_ok=True)
    figures(plt)
    rep = jl(os.path.join(V2, "bench_repro.jsonl"))
    # MPS: re-measured after the MPS autocast fix (reference/upstream_shim.py patch (d)); pre-fix: v2/bench_mps.jsonl
    fixed = os.path.join(R, "v3", "bench_mps_fixed.jsonl")
    mps = jl(fixed) if os.path.exists(fixed) else jl(os.path.join(V2, "bench_mps.jsonl"))
    base = jl(os.path.join(V2, "bench_baselines.jsonl"))
    orig = jl(os.path.join(R, "bench.jsonl"))
    st = j(os.path.join(R, "quality_stats.json"), {})
    stm = j(os.path.join(R, "quality_stats_mps.json"), {})
    trim = (j(os.path.join(V2, "diag_trim.json"), {}) or {}).get("variants", {})
    drop1 = (j(os.path.join(V2, "diag_sparse_drop1.json"), {}) or {}).get("variants", {})
    sp = (j(os.path.join(V2, "diag_sparse.json"), {}) or {}).get("variants", {})
    awq = j(os.path.join(V2, "awq_text.json"), {})
    abl = jl(os.path.join(V2, "bench_ablation.jsonl"))
    vc = j(os.path.join(V2, "fastvar_visual_count.json"), {})
    K = {}

    # reproduction table
    rr = []
    f16o, f16n = tot(orig.get("mlx_fp16")), tot(rep.get("mlx_fp16"))
    for v, lab in [("mlx_fp16", "fp16"), ("mlx_fp16_fastvar", "FastVAR"), ("mlx_fp16_trim", "naive padding trim"),
                   ("mlx_fp16_sparse", "stage-sparse F3L2"), ("mlx_fp16_w8", "W8"), ("mlx_fp16_w4", "W4")]:
        o, n = tot(orig.get(v)), tot(rep.get(v))
        if o and n:
            rr.append(f"{lab} & {o:.2f} & {n:.2f} & {o / f16o:.3f} & {n / f16n:.3f} \\\\")
    K["REPRO_ROWS"] = "\n".join(rr)

    # trim table
    tr = []
    for k, lab in [("base", "upstream (all 300 tokens)"), ("sanity_keep_all_bias_head", "keep all + bias + full head (sanity)"),
                   ("naive_drop_all", "drop all pads (naive trim)"), ("drop_all+head", "drop all + full-300 head max"),
                   ("last_pad+head", "keep last pad (sampling position) + head"),
                   ("last_pad+head+bias", "keep last pad + head + log-multiplicity bias"),
                   ("k8+head+bias", "keep 8 pads + head + bias"), ("k32+head+bias", "keep 32 pads + head + bias"),
                   ("k64+head+bias", "keep 64 pads + head + bias")]:
        x = trim.get(k)
        if x:
            tr.append(f"{lab} & {x['kl_max']:.1e} & {x['kl_final']:.1e} & {100 * x['top1_min']:.1f} & {x['psnr_mean']:.1f} \\\\")
    K["TRIM_ROWS"] = "\n".join(tr).replace("e-0", "e-").replace("e+0", "e")
    K["T64"], K["T128"] = f2(tot(rep.get("mlx_fp16_trimk64"))), f2(tot(rep.get("mlx_fp16_trimk128")))
    K["F16NEW"] = f2(f16n)

    # sparse: single-stage drops + pattern summary
    dr = []
    for k, x in drop1.items():
        pn = k.split("_pn")[1].split("_")[0]
        dr.append(f"{pn}$\\times${pn} & {int(pn) ** 2} & {x['kl_final']:.3f} & {100 * x['top1_final']:.1f} \\\\")
    K["DROP_ROWS"] = "\n".join(dr)
    pats = []
    for k, x in sp.items():
        if k == "base":
            continue
        pats.append(f"{k.replace('_', ' ').replace(' (reported)', ' (reported)')} & {x['kl_final']:.2f} & {100 * x['top1_final']:.1f} \\\\")
    K["PAT_ROWS"] = "\n".join(pats)
    am = j(os.path.join(V2, "attn_mass_s13.json"), {})
    if am:
        mm = am["mean_mass"]
        K["AM_TXT"], K["AM_CUR"], K["AM_PREV"] = f"{100 * mm[0]:.0f}", f"{100 * mm[-1]:.0f}", f"{100 * mm[-2]:.0f}"
        K["AM_MID"] = f"{100 * sum(mm[3:-2]):.0f}"

    # quantization
    K["W4"], K["W4JIT"] = f2(tot(rep.get("mlx_fp16_w4"))), f2(tot(rep.get("mlx_fp16_w4jit")))
    K["W4JITPEAK"] = f2((rep.get("mlx_fp16_w4jit") or {}).get("mlx_peak_gb"), 2)
    K["F16PEAK"] = f2((rep.get("mlx_fp16") or {}).get("mlx_peak_gb"), 2)

    # frameworks table
    def fr(lab, r, s_=None, s_lab=""):
        if not r:
            return ""
        q = "--" if not s_ else f"{ci(s_, 'dkid', 1000)} & {ci(s_, 'dclip')}"
        if q == "--":
            q = "-- & --"
        return f"{lab} & {tot(r):.2f} & {r.get('footprint_peak_gb', float('nan')):.1f} & {q} \\\\"
    ml = [fr("MLX fp16 (baseline)", rep.get("mlx_fp16")),
          fr("MLX FastVAR", rep.get("mlx_fp16_fastvar"), st.get("mlx_fp16_fastvar")),
          fr("MLX FastVAR + low-memory (fastest)", rep.get("mlx_fast_lowmem"), st.get("mlx_fp16_fastvar")),
          fr("\\quad + W4-JIT transformer$^\\ddagger$", abl.get("mlx_best_textfp16"), st.get("mlx_best_textfp16")),
          fr("\\quad + W4 text encoder$^\\ddagger$ (16\\,GB pick)", abl.get("mlx_fast_lowmem_textw4"),
             st.get("mlx_fast_lowmem_textw4")),
          fr("\\quad + both (smallest)", rep.get("mlx_best"), st.get("mlx_best"))]
    mp = [fr("MPS fp16 autocast (baseline)", mps.get("torch_mps_fp16")),
          fr("MPS fp16 weights", mps.get("torch_mps_fp16_half")),
          fr("MPS fp16 weights + FastVAR (best)", mps.get("torch_mps_fp16_half_fastvar"),
             stm.get("torch_mps_fp16_half_fastvar")),
          fr("MPS fp16 weights + W8", mps.get("torch_mps_fp16_half_w8")),
          fr("MPS fp16 weights + FastVAR + W8", mps.get("torch_mps_fp16_half_fastvar_w8"))]
    K["FW_MLX"] = "\n".join(x for x in ml if x)
    K["FW_MPS"] = "\n".join(x for x in mp if x)
    b16, bb = tot(rep.get("mlx_fp16")), tot(rep.get("mlx_best"))
    m16, mb = tot(mps.get("torch_mps_fp16")), tot(mps.get("torch_mps_fp16_half_fastvar"))
    K["MLXSPEED"] = f2(b16 / bb if b16 and bb else None)
    K["MPSSPEED"] = f2(m16 / mb if m16 and mb else None)
    K["BESTVSBEST"] = f2(mb / tot(rep.get("mlx_fast_lowmem")) if mb and rep.get("mlx_fast_lowmem") else None)
    K["MLXBEST"], K["MPSBEST"] = f2(bb), f2(mb)
    K["MLXBESTFP"] = f2((rep.get("mlx_best") or {}).get("footprint_peak_gb"), 1)
    K["N_BEST"] = str(st.get("mlx_best", {}).get("n", "--"))
    K["MLXBEST2"] = f2(tot(abl.get("mlx_best")))
    for v, key in [("mlx_best_textfp16", "ABL_W4T"), ("mlx_fast_lowmem_textw4", "ABL_TXT")]:
        r = abl.get(v)
        K[key + "_LAT"] = f2(tot(r))
        K[key + "_FP"] = f2((r or {}).get("footprint_peak_gb"), 1)
    if vc:
        K["VC_N"], K["VC_CLEAR"], K["VC_MILD"] = str(vc["n"]), str(vc["n_clear"]), str(vc["n_mild"])
        K["VC_PCT"] = f"{100 * vc['n_clear'] / vc['n']:.0f}"
        K["VC_LO"], K["VC_HI"] = f"{100 * vc['clear_wilson95'][0]:.0f}", f"{100 * vc['clear_wilson95'][1]:.0f}"
    K["FVFIG"] = r"""\begin{figure}[t]\centering\includegraphics[width=0.85\linewidth]{figures/fastvar_artifacts.pdf}
\caption{FastVAR artifacts on smooth regions (random prompts, not selected by any metric). Left pair: full image, fp16
vs.\ FastVAR; right pair: a $256^2$ crop at native resolution. Textured scenes (bottom row) are unaffected.}
\label{fig:fvart}\end{figure}""" if fastvar_fig(plt) else ""
    K["N_MPS"] = str(stm.get("torch_mps_fp16_half_fastvar", {}).get("n", "--"))
    K["N_FV"] = str(st.get("mlx_fp16_fastvar", {}).get("n", "--"))

    # baselines table
    sd = orig.get("sdxl_turbo_1024_4step"), orig.get("sdxl_turbo_512_1step")
    cm, cma = base.get("coreml_sdxl_base_1024_20step_cpuAndGPU"), base.get("coreml_sdxl_base_1024_20step_all")
    fx, fx5 = base.get("flux_schnell_1024_4step"), base.get("flux_schnell_512_4step")
    bl = []
    for lab, r, note in [("HART FastVAR + low-mem.\\ (MLX)", rep.get("mlx_fast_lowmem"), "1024$^2$"),
                         ("HART FastVAR + both W4 (MLX)", rep.get("mlx_best"), "1024$^2$"),
                         ("HART fp16 (MLX)", rep.get("mlx_fp16"), "1024$^2$"),
                         ("Core ML SDXL base, GPU", cm, "1024$^2$, 20 steps"),
                         ("Core ML SDXL base, all units", cma, "1024$^2$, 20 steps"),
                         ("FLUX.1-schnell (DiffusionKit, bf16)", fx, "1024$^2$, 4 steps"),
                         ("FLUX.1-schnell (DiffusionKit, bf16)", fx5, "512$^2$, 4 steps"),
                         ("SDXL-Turbo (mlx-examples)$^\\dagger$", sd[0], "1024$^2$, 4 steps"),
                         ("SDXL-Turbo (mlx-examples)$^\\dagger$", sd[1], "512$^2$, 1 step")]:
        if r:
            fp = r.get("footprint_peak_gb")
            bl.append(f"{lab} & {note} & {tot(r):.2f} & {'--' if fp is None else f'{fp:.1f}'} \\\\")
    K["BASE_ROWS"] = "\n".join(bl)
    K["COREMLLAT"], K["FLUXLAT"], K["FLUXFIVE"] = f2(tot(cm), 1), f2(tot(fx), 1), f2(tot(fx5), 1)
    K["FLUXFP"] = f2((fx or {}).get("footprint_peak_gb"), 0)
    K["MPSBASE"], K["MLXFASTLOW"] = f2(m16), f2(tot(rep.get("mlx_fast_lowmem")))
    K["VS_COREML"] = f2(tot(cm) / bb if cm and bb else None, 1)
    K["VS_FLUX"] = f2(tot(fx) / bb if fx and bb else None, 1)

    # AWQ
    ar = []
    for k, lab in [("fp16", "fp16"), ("rtn_w4", "RTN W4 (group 64)"), ("awq_w4", "AWQ W4 (group 64)")]:
        x = awq.get(k)
        if x:
            ar.append(f"{lab} & {x['cos_real_min']:.3f} & {x['cos_pad_mean']:.3f} & {x['kl_mean_per_scale'][0]:.2e} & "
                      f"{x['kl_max']:.2e} \\\\")
    K["AWQ_ROWS"] = "\n".join(ar).replace("e-0", "e-").replace("e+0", "e")

    # quality at larger N
    qrows = []
    for v, lab in [("mlx_fp16_fastvar", "MLX FastVAR"), ("mlx_best_textfp16", "MLX FastVAR + W4-JIT transformer"),
                   ("mlx_fast_lowmem_textw4", "MLX FastVAR + W4 text encoder"),
                   ("mlx_best", "MLX FastVAR + both W4 (smallest)")]:
        x = st.get(v)
        if x:
            qrows.append(f"{lab} & {x['n']} & {ci(x, 'dkid', 1000)} & {ci(x, 'dclip')} \\\\")
    x = stm.get("torch_mps_fp16_half_fastvar")
    if x:
        qrows.append(f"MPS best (vs.\\ MPS fp16) & {x['n']} & {ci(x, 'dkid', 1000)} & {ci(x, 'dclip')} \\\\")
    K["Q_ROWS"] = "\n".join(qrows)
    # compact verdict from the intervals
    rowsv = [("mlx_fp16_fastvar", "MLX FastVAR", st), ("mlx_best_textfp16", "FastVAR + W4-JIT transformer", st),
             ("mlx_fast_lowmem_textw4", "FastVAR + W4 text encoder", st), ("mlx_best", "FastVAR + both W4", st),
             ("torch_mps_fp16_half_fastvar", "MPS FastVAR", stm)]
    xs = [(lab, src[v]) for v, lab, src in rowsv if v in src and "dclip_ci" in src[v]]
    excl = lambda c: c[0] > 0 or c[1] < 0
    clip_bad = [(l, x) for l, x in xs if excl(x["dclip_ci"]) and x["dclip"] < 0]
    clip_ok = [l for l, x in xs if not excl(x["dclip_ci"])]
    kid_low = [l for l, x in xs if excl(x["dkid_ci"]) and x["dkid"] < 0]
    kid_high = [l for l, x in xs if excl(x["dkid_ci"]) and x["dkid"] > 0]
    parts = []
    if clip_bad:
        parts.append("CLIP is measurably lower only for " + "; ".join(
            f"{l} ($\\Delta$CLIP {x['dclip']:+.2f} $[{x['dclip_ci'][0]:+.2f}, {x['dclip_ci'][1]:+.2f}]$)" for l, x in clip_bad))
    if clip_ok:
        parts.append("for " + ", ".join(clip_ok) + " the CLIP interval includes zero")
    kid_low_ns = [l for l, x in xs if not excl(x["dkid_ci"]) and x["dkid"] < 0]
    if kid_low:
        every = "every FastVAR configuration" if not kid_low_ns else ", ".join(kid_low)
        parts.append("KID is lower than fp16's, with intervals excluding zero, for " + every +
                     (f" (also lower, but with the interval including zero at its smaller $N$, for {', '.join(kid_low_ns)})"
                      if kid_low_ns else "") +
                     "; this consistent shift coincides with visible artifacts (below) and is not evidence of better images")
    if kid_high:
        parts.append("KID is higher for " + ", ".join(kid_high))
    K["QUALITY_VERDICT"] = ("Reading the intervals: " + "; ".join(parts) + ". The intervals bound any effect (e.g.\\ "
                            "FastVAR's $\\Delta$CLIP lies in "
                            f"$[{st['mlx_fp16_fastvar']['dclip_ci'][0]:+.2f}, {st['mlx_fp16_fastvar']['dclip_ci'][1]:+.2f}]$); "
                            "differences smaller than their widths remain undetermined.") if xs else ""

    lat = {"hart_fp16": b16, "hart_best": bb, "sdxl": tot(sd[1]), "coreml": tot(cm), "flux": tot(fx)}
    K["SHOWCASE"] = r"""\begin{figure}[t]\centering\includegraphics[width=\linewidth]{figures/showcase.pdf}
\caption{Identical prompts and seeds (validation prompts 0--3) across models, with median latency on the M4 Pro.
HART images are 1024$^2$; SDXL-Turbo is shown at its native 512$^2$.}\label{fig:showcase}\end{figure}""" if showcase(plt, lat) else ""
    fl = failures(plt)
    if fl:
        worst, n, cal = fl
        K["CAL_BEST_SD"] = f"{cal['best_sd']:.1f}"
        K["CAL_BEST_FRAC"] = f"{100 * cal['best_frac5']:.1f}"
        if "seed_sd" in cal:
            K["CAL_SEED_SD"] = f"{cal['seed_sd']:.1f}"
            K["CAL_SEED_MIN"] = f"{cal['seed_min']:+.1f}"
            K["CAL_SEED_N"] = str(cal["seed_n"])
            K["CAL_SEED_FRAC"] = f"{100 * cal['seed_frac5']:.1f}"
        K["FAIL_LIST"] = "; ".join(f"{c} ($\\Delta$CLIP {dv:+.1f})" for dv, c, _ in worst)
        K["FAIL_N"] = str(n)
        K["FAILFIG"] = r"""\begin{figure}[t]\centering\includegraphics[width=0.6\linewidth]{figures/failures.pdf}
\caption{The four prompts (of <<FAIL_N>>) with the largest paired CLIP drop of FastVAR + both W4 components vs.\ fp16,
with the FastVAR-only image for reference. Same prompt and seed per row.}\label{fig:failures}\end{figure}"""
    else:
        K["FAILFIG"], K["FAIL_LIST"], K["FAIL_N"] = "", "--", "--"

    tpl = open(os.path.join("report", "round2_template.tex")).read()
    for _ in range(2):
        for k, v in K.items():
            tpl = tpl.replace(f"<<{k}>>", v if v else "--")
    import re
    tpl = re.sub(r"<<[A-Z0-9_]+>>", "--", tpl)
    open(os.path.join(G, "round2.tex"), "w").write(tpl)
    return K
