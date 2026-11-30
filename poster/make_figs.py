"""Poster-only figure: three HART Fig. 12 prompts across all configurations (same tiles and labels as the report's
Figure 18, scripts/report_crossplatform.py). Run: .venv/bin/python poster/make_figs.py -> poster/fig_paper3.pdf"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import report_crossplatform as X  # noqa: E402


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    runs = X.paper_runs()
    prompts = {p["id"]: p for p in X.j(os.path.join(X.PF, "prompts.json"))["prompts"]}
    rows = ["fig12-1", "fig12-4", "fig12-5"]
    cols = [(c, t) for c, t in X.PAPER_COLS if c == "paper_hart" or c in runs]
    fig, axs = plt.subplots(len(rows), len(cols), figsize=(6.9, 6.9 * len(rows) / len(cols) + 0.42), squeeze=False)
    for r, pid in enumerate(rows):
        for c, (col, title) in enumerate(cols):
            ax = axs[r, c]
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            for ext in ("png", "jpg"):
                q = os.path.join(X.PF, col, f"{pid}.{ext}")
                if os.path.exists(q):
                    ax.imshow(Image.open(q).convert("RGB").resize((360, 360), Image.LANCZOS))
            if col in runs:
                t = {x["id"]: x["latency_s"]["total"] - x["latency_s"].get("text_load", 0) for x in runs[col]["images"]}
                ax.text(0.97, 0.03, f"{t[pid]:.1f}s", transform=ax.transAxes, fontsize=5.5, color="white", ha="right",
                        va="bottom", bbox=dict(facecolor="black", alpha=0.6, pad=0.8, lw=0))
            if r == 0:
                ax.set_title(title, fontsize=6)
            if c == 0:
                ax.set_ylabel(f"Fig. 12 ex. {prompts[pid]['example']}", fontsize=5.5)
    plt.subplots_adjust(wspace=0.03, hspace=0.03, left=0.03, right=0.995, top=0.9, bottom=0.005)
    fig.savefig(os.path.join(ROOT, "poster", "fig_paper3.pdf"), dpi=300)


if __name__ == "__main__":
    main()
