"""Latency tables for the HART paper Figures 11-12 prompts, from every results/paper_figs/<variant>/run.json present
(CUDA and, once copied in, Mac): results/paper_figs/latency.md and latency.csv.

  python -m paper_figs.summarize
"""
import csv
import json
import os

from paper_figs.prompts import OUT, PROMPTS, order_key

STAGES = ["text_load", "text", "ar_loop", "final_scale", "diffusion", "decode", "total"]


def runs():
    out = {}
    for n in sorted(os.listdir(OUT), key=order_key):
        p = os.path.join(OUT, n, "run.json")
        if os.path.exists(p):
            out[n] = json.load(open(p, encoding="utf-8"))
    return out


def main():
    R = runs()
    md = ["# HART paper Figures 11-12 prompts: latency\n",
          "Seconds, median of the timed repeats per image (stage syncs on); `total` is end to end including the text "
          "encoder. CUDA rows: text-encoder weights are copied host→GPU per prompt (`text_load`, 8 GB GPU); Mac rows "
          "keep the text encoder resident, so compare `total − text_load` across devices.\n",
          "## Per configuration (median over the ten prompts)\n",
          "| configuration | " + " | ".join(STAGES) + " | total − text_load | untimed total | images bit-identical across runs |",
          "|---" * (len(STAGES) + 4) + "|"]
    for n, r in R.items():
        s = r["summary_median_over_prompts_s"]
        tl = s.get("text_load", 0.0)
        md.append(f"| {n} | " + " | ".join(f"{s[k]:.3f}" if k in s else "–" for k in STAGES)
                  + f" | {s['total'] - tl:.3f} | {s.get('untimed_total', float('nan')):.3f} | {r.get('all_bit_identical')} |")
    md += ["\n## Per image: end-to-end total (s)\n",
           "| id | seed | " + " | ".join(R) + " |", "|---|---" + "|---" * len(R) + "|"]
    rows = []
    for p in PROMPTS:
        vals = []
        for n, r in R.items():
            im = {x["id"]: x for x in r["images"]}.get(p["id"])
            vals.append(im["latency_s"]["total"] if im else None)
            if im:
                rows.append({"configuration": n, "id": p["id"], "seed": p["seed"],
                             **{k: im["latency_s"].get(k) for k in STAGES}, "untimed_total": im["untimed_total_s"],
                             "bit_identical_across_runs": im["bit_identical_across_runs"], "png_sha256": im["png_sha256"]})
        md.append(f"| {p['id']} | {p['seed']} | " + " | ".join("–" if v is None else f"{v:.3f}" for v in vals) + " |")
    if "cuda_fp16_half_offload" in R and "cuda_fp16_half_fastvar_offload" in R:
        a = R["cuda_fp16_half_offload"]["summary_median_over_prompts_s"]
        b = R["cuda_fp16_half_fastvar_offload"]["summary_median_over_prompts_s"]
        md.append(f"\nCUDA FastVAR speedup (median over prompts): total {a['total'] / b['total']:.2f}x, "
                  f"final scale {a['final_scale'] / b['final_scale']:.2f}x.")
    open(os.path.join(OUT, "latency.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    with open(os.path.join(OUT, "latency.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\n".join(md))


if __name__ == "__main__":
    main()
