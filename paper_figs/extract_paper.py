"""Extract the paper's own HART panels of Figures 11-12 (reference column of the comparison figure).

  python -m paper_figs.extract_paper [--pdf path/to/2410.10812v1.pdf]

The panels are 1024x1024 JPEGs embedded in the arXiv PDF; poppler's `pdfimages -j` copies the JPEG streams
byte-for-byte (no re-encoding). Their seeds and hardware are not stated in the paper, so they are a visual reference
only. Output: results/paper_figs/paper_hart/<id>.jpg + source.json.
"""
import argparse
import glob
import hashlib
import json
import os
import shutil
import subprocess
import tempfile

from paper_figs.prompts import OUT, PAPER, PAPER_HART_IMAGES

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def default_pdf():
    for c in (os.path.join(ROOT, "..", "2410.10812v1.pdf"), os.path.join(ROOT, "..", "tinyhart_nvidia", "2410.10812v1.pdf")):
        if os.path.exists(c):
            return os.path.abspath(c)
    raise FileNotFoundError("2410.10812v1.pdf not found; pass --pdf")


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", default=None)
    a = ap.parse_args()
    pdf = a.pdf or default_pdf()
    out = os.path.join(OUT, "paper_hart")
    os.makedirs(out, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["pdfimages", "-j", "-p", "-f", "17", "-l", "18", pdf, os.path.join(tmp, "img")], check=True)
        assert len(glob.glob(os.path.join(tmp, "img-*.jpg"))) == 40, "unexpected PDF content"
        files = {}
        for pid, name in PAPER_HART_IMAGES.items():
            dst = os.path.join(out, f"{pid}.jpg")
            shutil.copyfile(os.path.join(tmp, name + ".jpg"), dst)
            files[pid] = {"pdf_image": name, "file": f"{pid}.jpg", "sha256": sha(dst)}
    json.dump({"source": PAPER, "pdf": os.path.basename(pdf), "pdf_sha256": sha(pdf),
               "method": "pdfimages -j -p -f 17 -l 18 (JPEG streams copied verbatim); HART panel of each row "
                         "identified by matching the HART-labelled panel of the rendered page",
               "note": "seeds / hardware not stated in the paper: visual reference only",
               "images": files}, open(os.path.join(out, "source.json"), "w"), indent=1)
    print("wrote", len(files), "paper panels to", out)


if __name__ == "__main__":
    main()
