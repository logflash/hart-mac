"""The ten text-to-image prompts of HART paper Figures 11 and 12 (arXiv:2410.10812v1, pp. 17-18), verbatim.

Where a figure row shows a shortened prompt, the full prompt is the one given in the figure caption ("Full prompt for
example N: ..."), copied character for character (including the typographic apostrophe in "Big Sur’s", U+2019, and
the final period the caption prints). Seeds are fixed: seed = index in this list (figure order), the same
"seed = index in the set" convention as eval/prompts.py.

  python -m paper_figs.prompts        # print the list / write results/paper_figs/prompts.json
"""
import json
import os

PAPER = "Tang et al., HART: Efficient Visual Generation with Hybrid Autoregressive Transformer, arXiv:2410.10812v1"

PROMPTS = [
    # ---- Figure 11 (p. 17)
    dict(id="fig11-1", figure=11, example=1, source="figure label",
         label="A boy and a girl fall in love.",
         prompt="A boy and a girl fall in love."),
    dict(id="fig11-2", figure=11, example=2, source="caption (full prompt for example 2)",
         label="Full body shot, a French woman, Photography, French streets…",
         prompt="Full body shot, a French woman, Photography, French Streets background, backlighting, rim light, "
                "Fujifilm.",
         note="identical to the string in upstream app.py"),
    dict(id="fig11-3", figure=11, example=3, source="caption (full prompt for example 3)",
         label="Drone view of waves crashing against the rugged cliffs in Big Sur ..",
         prompt="Drone view of waves crashing against the rugged cliffs along Big Sur’s Garay Point beach. The "
                "crashing blue waters create white-tipped waves, while the golden light of the setting sun "
                "illuminates the rocky shore.",
         note="apostrophe is U+2019 as printed in the caption"),
    dict(id="fig11-4", figure=11, example=4, source="figure label",
         label="A dog that has been meditating all the time",
         prompt="A dog that has been meditating all the time",
         note="identical to the string in upstream app.py"),
    dict(id="fig11-5", figure=11, example=5, source="figure label",
         label="Editorial photoshoot of a old woman, high fashion 2000s fashion",
         prompt="Editorial photoshoot of a old woman, high fashion 2000s fashion"),
    # ---- Figure 12 (p. 18)
    dict(id="fig12-1", figure=12, example=1, source="figure label",
         label="A alpaca made of colorful building blocks, cyberpunk.",
         prompt="A alpaca made of colorful building blocks, cyberpunk."),
    dict(id="fig12-2", figure=12, example=2, source="caption (full prompt for example 2)",
         label="A man looks up at the starry sky, lonely and ethereal, Minimalism..",
         prompt="8k uhd A man looks up at the starry sky, lonely and ethereal, Minimalism, Chaotic composition Op Art.",
         note="upstream app.py has the same text without the final period"),
    dict(id="fig12-3", figure=12, example=3, source="caption (full prompt for example 3)",
         label="The subject is a woman. She wore a blue coat with a gray dress …",
         prompt="A close-up photo of a person. The subject is a woman. She wore a blue coat with a gray dress "
                "underneath. She has blue eyes and blond hair, and wears a pair of earrings. Behind are blurred city "
                "buildings and streets.",
         note="the FastVAR repo's evaluation default has a variant with the typo 'blur red'"),
    dict(id="fig12-4", figure=12, example=4, source="figure label",
         label="A melting apple",
         prompt="A melting apple",
         note="upstream app.py has 'melting apple'"),
    dict(id="fig12-5", figure=12, example=5, source="caption (full prompt for example 5)",
         label="beautiful lady, freckles, big smile, blue eyes, short ginger hair …",
         prompt="beautiful lady, freckles, big smile, blue eyes, short ginger hair, dark makeup, wearing a floral blue "
                "vest top, soft light, dark grey background.",
         note="upstream hart/utils/constants.py has the same text without the final period"),
]
for i, p in enumerate(PROMPTS):
    p["seed"] = i  # fixed: index in figure order

# The paper's own HART panel of each row, as embedded in the PDF (pdfimages -p -j numbering: img-<page>-<num>.jpg).
# Identified by matching each "HART"-labelled panel of the rendered page against all 40 embedded images.
PAPER_HART_IMAGES = {"fig11-1": "img-017-019", "fig11-2": "img-017-015", "fig11-3": "img-017-011",
                     "fig11-4": "img-017-007", "fig11-5": "img-017-004", "fig12-1": "img-018-039",
                     "fig12-2": "img-018-036", "fig12-3": "img-018-033", "fig12-4": "img-018-030",
                     "fig12-5": "img-018-027"}

# Column / row order for figures and tables: paper, CUDA, then the Mac configurations (unknown names last, sorted).
ORDER = ["paper_hart", "cuda_fp16_half_offload", "cuda_fp16_half_fastvar_offload", "torch_mps_fp16",
         "torch_mps_fp16_fastvar", "mlx_fp16", "mlx_fp16_fastvar"]


def order_key(name):
    return (ORDER.index(name), "") if name in ORDER else (len(ORDER), name)


OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results", "paper_figs"))


def write_json(path=None):
    path = path or os.path.join(OUT, "prompts.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"source": PAPER, "seed_rule": "seed = index in this list (figure order); applied as "
                   "torch.manual_seed(seed), np.random.seed(seed) and the model's g_seed (CUDA / MPS) or "
                   "mx.random.key(seed) (MLX)", "prompts": PROMPTS}, f, indent=1, ensure_ascii=False)
    return path


if __name__ == "__main__":
    for p in PROMPTS:
        print(p["id"], p["seed"], p["prompt"])
    print("wrote", write_json())
