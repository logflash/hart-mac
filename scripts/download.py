"""Download pinned checkpoints into models/ (revisions fixed for reproducibility).

  python scripts/download.py                 # HART 0.7B 1024px (EMA) + Qwen2 text encoder  (~6 GB)
                                             # (enough for MLX and reference/; the MPS commands also need
                                             # pytorch_model.bin, see "Setup" in README.md)
  python scripts/download.py mjhq            # also MJHQ-30K (prompts + 30k reference images, ~7 GB unzipped; evaluation only)
"""
import os
import sys
import zipfile

from huggingface_hub import snapshot_download

ROOT = os.path.join(os.path.dirname(__file__), "..", "models")

PINS = {
    "hart-0.7b-1024px": dict(
        repo_id="mit-han-lab/hart-0.7b-1024px",
        revision="b1521ff1449d6817c685b08614c554e7a5b5b8eb",
        # upstream sample.py uses the EMA weights; skip the non-EMA copy (3.3 GB)
        allow_patterns=["llm/config.json", "llm/ema_model.bin", "tokenizer/*"],
    ),
    "Qwen2-VL-1.5B-Instruct": dict(
        repo_id="mit-han-lab/Qwen2-VL-1.5B-Instruct",
        revision="6e5b5399a390528a3b2c9f5109fb795553d3db71",
    ),
}
EVAL = {
    "MJHQ-30K": dict(
        repo_id="playgroundai/MJHQ-30K", repo_type="dataset",
        revision="15b0a659e066e763d0e9a6cd8f00e25f8af5e084",
        allow_patterns=["meta_data.json", "mjhq30k_imgs.zip"],
    ),
}

if __name__ == "__main__":
    args = sys.argv[1:]
    which = dict(PINS)
    if "mjhq" in args:
        which.update(EVAL)
    for name, p in which.items():
        path = snapshot_download(local_dir=os.path.join(ROOT, name), **p)
        print("done", name, path, flush=True)
    z = os.path.join(ROOT, "MJHQ-30K", "mjhq30k_imgs.zip")
    if "mjhq" in args and not os.path.isdir(os.path.join(ROOT, "MJHQ-30K", "mjhq30k_imgs")):
        with zipfile.ZipFile(z) as f:
            f.extractall(os.path.join(ROOT, "MJHQ-30K", "mjhq30k_imgs"))  # zip holds <category>/<id>.jpg
        print("unzipped MJHQ-30K images", flush=True)
