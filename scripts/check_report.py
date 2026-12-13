"""Recompute the numbers of the report from the committed results. Needs only Python: no GPU, models or CUDA traces.

    python scripts/check_report.py
"""
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from bench.macs import summary  # noqa: E402

R = ROOT / "results"
M4 = R / "m4pro"


def load(path):
    return json.loads(path.read_text())


def replay(reference, mode):
    """Runs of eval.teacher_forcing: one JSON per prompt."""
    runs = [load(M4 / "teacher_forcing" / reference / f"{p:03d}_{mode}.json") for p in range(4)]
    stages = [s for r in runs for s in r["stages"]]
    return (max(s["kl"] for s in stages), max(s["relative_l2"] for s in stages),
            100 * sum(s["agreements"] for s in stages) / sum(s["tokens"] for s in stages),
            statistics.mean(r["image_psnr_db"] for r in runs))


def crosscheck(name):
    """Runs of cuda.crosscheck: one JSON per configuration. Top-1 is weighted by the tokens of each scale."""
    rows = load(R / "cuda/crosscheck" / f"{name}.json")["rows"]
    tokens = [s * s for s in (1, 2, 3, 4, 5, 7, 9, 12, 16, 21, 27, 36, 48, 64)]
    logits = [x for r in rows for x in r["logits"]]
    top1 = sum(x["top1"] * n for r in rows for x, n in zip(r["logits"], tokens)) / (len(rows) * sum(tokens))
    return (max(x["kl"] for x in logits), max(x["rel"] for x in logits), 100 * top1,
            statistics.mean(r["image_psnr"] for r in rows))


def show(label, values):
    print(f"  {label:34s} KL {values[0]:8.1e}  rel. error {values[1]:8.1e}  top-1 {values[2]:6.2f}%  "
          f"PSNR {values[3]:5.1f} dB")


def main():
    print("Profile per stage, MLX on the M4 Pro")
    p = load(M4 / "profile/fp16_stages.json")
    s = {x[0]: x for x in p["stages"]}
    early = [x for x in p["stages"] if x[0].startswith("scale") and int(x[0][5:]) <= 36]
    groups = [("Text encoding", [s["text"]]), ("Scales 1x1 to 36x36", early), ("Scale 48x48", [s["scale48"]]),
              ("Scale 64x64", [s["scale64"]]), ("Residual diffusion", [s["diffusion"]]), ("Image decoding", [s["decode"]])]
    for label, xs in groups:
        t = sum(x[1] for x in xs)
        print(f"  {label:22s} {t:5.2f} s  {100 * t / p['total']:3.0f}%  {max(x[2] for x in xs):5.2f} GB")
    print(f"  {'Whole image':22s} {p['total']:5.2f} s")

    print("\nStrict teacher forcing on the M4 Pro")
    show("fp32 MPS", crosscheck("cuda_fp32__mps_fp32_strict"))
    show("  budget: CPU vs. NVIDIA", crosscheck("cpu_fp32__cuda_fp32_strict"))
    show("fp16 MPS", replay("cuda_fp16", "mps_strict"))
    show("fp16 MLX", replay("cuda_fp16", "mlx_strict"))
    show("  budget: fp16 vs. fp32", crosscheck("cuda_fp32__cuda_fp16_strict"))
    show("fp16 + FastVAR MPS", replay("cuda_fp16_fastvar", "mps_strict_fastvar"))
    show("fp16 + FastVAR MLX", replay("cuda_fp16_fastvar", "mlx_strict_fastvar"))
    show("  budget: fp16 vs. fp32", crosscheck("cuda_fp32_fastvar__cuda_fp16_fastvar_strict"))
    show("MLX W8", replay("cuda_fp16", "mlx_strict_w8"))
    show("MLX W4", replay("cuda_fp16", "mlx_strict_w4"))

    print("\nAccumulated teacher forcing (mean PSNR)")
    for label, v in (("MPS", replay("cuda_fp16", "mps_accumulated")), ("MLX", replay("cuda_fp16", "mlx_accumulated")),
                     ("NVIDIA fp16 vs. fp32", crosscheck("cuda_fp32__cuda_fp16"))):
        print(f"  {label:34s} {v[3]:5.1f} dB")

    before = load(R / "v3/mps_prefix/cuda_fp16__mps_fp16_strict.json")["rows"]
    kl = max(x["kl"] for r in before for x in r["logits"])
    budget = crosscheck("cuda_fp32__cuda_fp16_strict")[0]
    print(f"\nMPS fp16 without the RoPE correction: KL {kl:.3f}, {kl / budget:.1f} times the budget")

    peak = load(R / "matmul_peak.json")
    full, pruned = summary(), summary(fastvar={48: .5, 64: .75})
    total = [sum(v for k, v in x.items() if k != "scales") / 1e12 for x in (full, pruned)]
    bench = next(r for r in map(json.loads, (R / "v2/bench_repro.jsonl").open()) if r["variant"] == "mlx_fp16")
    tflops = 2 * full["final_scale"] / bench["stages"]["final_scale"]["median"] / 1e12
    print(f"64x64 scale: {tflops:.2f} of {peak['fp16_tflops']:.2f} TFLOPS ({100 * tflops / peak['fp16_tflops']:.0f}%), "
          f"measured bandwidth {peak['bandwidth_gbs']:.0f} GB/s")
    print(f"MACs per image: {total[0]:.1f} T, with FastVAR {total[1]:.1f} T ({total[0] / total[1]:.2f}x fewer)")

    v = load(M4 / "latency/mlx_fp16_fastvar_w8.json")["variants"]
    a, b = (v[k]["summary"]["latency_median_s"] for k in ("fp16", "fastvar"))
    print(f"FastVAR, MLX on the M4 Pro: {a:.2f} s to {b:.2f} s ({a / b:.2f}x)")

    hart = load(M4 / "latency/mlx_16_prompts.json")
    print(f"HART, MLX on the M4 Pro, 16 prompts: {hart['median_warm_latency_s']:.2f} s, "
          f"{hart['peak_memory_gb']:.1f} GB (whole process, 2 GB buffer cache)")

    print("\nHART and diffusion models on the M4 Pro (memory: peak of MLX's live buffers)")
    rows = [(name, v[k]["summary"]["latency_median_s"], v[k]["summary"]["mlx_peak_gb"])
            for k, name in (("fp16", "hart_1024"), ("fastvar", "hart_1024_fastvar"))]
    rows += [(r["variant"], r["stages"]["total"]["median"], r.get("mlx_peak_gb"))
             for r in map(json.loads, (M4 / "latency/diffusion_baselines.jsonl").open())]
    for name, seconds, live in rows:
        print(f"  {name:40s} {seconds:6.2f} s, " + (f"{live:4.1f} GB" if live else "not recorded"))
    print()

    q = load(M4 / "quality/st_mps_fp16.json")["mps_fastvar"]
    print(f"FastVAR, MPS, CLIP change over {q['n']} prompts: {q['dclip']:+.2f} "
          f"[{q['dclip_ci'][0]:+.2f}, {q['dclip_ci'][1]:+.2f}]")

    small = {r["variant"]: r["stages"]["total"]["median"]
             for r in map(json.loads, (M4 / "ablations/mlx_small_changes.jsonl").open())}
    print("Earlier MLX code, change in latency:", ", ".join(
        f"{label} {100 * (small[k] / small['mlx_fp16'] - 1):+.1f}%" for k, label in (
            ("mlx_fp16_nosync", "no sync per scale"), ("mlx_fp16_prealloc", "reused cache buffer"),
            ("mlx_fp16_compile", "mx.compile"), ("mlx_fp16_trim", "no prompt padding"))))
    trim = load(R / "quality_stats.json")["mlx_fp16_trim"]
    print(f"No prompt padding, CLIP change over {trim['n']} prompts: {trim['dclip']:+.2f}")
    awq = load(M4 / "ablations/awq_text_encoder.json")
    print("4-bit text encoder, lowest cosine similarity to fp32: "
          f"AWQ {awq['awq_w4']['cos_real_min']:.3f}, plain rounding {awq['rtn_w4']['cos_real_min']:.3f}")


if __name__ == "__main__":
    main()
