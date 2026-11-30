"""Deterministic prompt sets drawn from MJHQ-30K (pinned revision 15b0a65)."""
import json
import os
import random

META = os.path.join(os.path.dirname(__file__), "..", "checkpoints", "MJHQ-30K", "meta_data.json")
CATEGORIES = ["animals", "art", "fashion", "food", "indoor",
              "landscape", "logo", "people", "plants", "vehicles"]


def _meta():
    with open(META) as f:
        return json.load(f)


def subset(per_category: int, seed: int = 0, offset: int = 0):
    """`per_category` prompts per category, stratified, fixed by `seed`.

    Returns a list of dicts {id, category, prompt, seed} in a stable order.
    `offset` skips the first prompts of each category's shuffled order, so that
    disjoint sets (validation vs. quality eval) can be drawn from the same shuffle.
    """
    meta = _meta()
    by_cat = {c: sorted(k for k, v in meta.items() if v["category"] == c) for c in CATEGORIES}
    rng = random.Random(seed)
    out = []
    for c in CATEGORIES:
        ids = by_cat[c][:]
        rng.shuffle(ids)
        for k in ids[offset: offset + per_category]:
            out.append({"id": k, "category": c, "prompt": meta[k]["prompt"].strip()})
    for i, p in enumerate(out):
        p["seed"] = i  # per-prompt seed = index in the set, identical across variants
    return out


def validation_set():
    """10 prompts (one per category) used for parity checks and latency runs."""
    return subset(1, seed=0, offset=0)


def quality_set(per_category: int):
    """Disjoint from the validation set."""
    return subset(per_category, seed=0, offset=1)


if __name__ == "__main__":
    for p in validation_set():
        print(p["seed"], p["category"], p["id"], p["prompt"][:90])
