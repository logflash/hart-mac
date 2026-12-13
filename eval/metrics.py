"""FID / KID (clean-fid, Inception-v3, mode='clean') and CLIP score (OpenAI ViT-L/14).

Run in the PyTorch env:
  .venv-ref/bin/python -m eval.metrics ref                       # cache MJHQ-30K reference features
  .venv-ref/bin/python -m eval.metrics score results/images/mlx_fp16 [more dirs...]

Features are cached as .npy next to each folder so variants are only featurized once.
CLIP score = 100 * max(cos(image, prompt), 0), prompt truncated to 77 tokens (as FastVAR/HART).
"""
import glob
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(__file__), "..")
MJHQ = os.path.join(ROOT, "models", "MJHQ-30K", "mjhq30k_imgs")
CACHE = os.path.join(ROOT, "results", "features")
DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def files_in(d):
    return sorted(f for ext in ("png", "jpg", "jpeg") for f in glob.glob(os.path.join(d, f"**/*.{ext}"), recursive=True))


def inception_features(files, batch_size=64):
    from cleanfid.fid import build_feature_extractor, get_files_features
    model = build_feature_extractor("clean", DEV)
    return get_files_features(files, model, num_workers=0, batch_size=batch_size, device=DEV,
                              mode="clean", description="inception ")


def cached_features(name, files):
    os.makedirs(CACHE, exist_ok=True)
    p = os.path.join(CACHE, f"{name}.npz")
    mtimes = np.array([os.path.getmtime(f) for f in files])
    if os.path.exists(p):
        z = np.load(p, allow_pickle=True)
        # the cache must be invalidated when an image is regenerated under the same name (not only on a new file list)
        if list(z["files"]) == [os.path.relpath(f, ROOT) for f in files] and "mtimes" in z \
                and np.array_equal(z["mtimes"], mtimes):
            return z["feats"]
    feats = inception_features(files)
    np.savez(p, feats=feats, files=np.array([os.path.relpath(f, ROOT) for f in files]), mtimes=mtimes)
    return feats


def frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    """clean-fid 0.1.35's frechet_distance, unchanged except that it also runs on SciPy >= 1.16 (where
    linalg.sqrtm no longer takes `disp`), so FID works in the team environment (SciPy 1.18)."""
    from scipy import linalg
    mu1, mu2 = np.atleast_1d(mu1), np.atleast_1d(mu2)
    sigma1, sigma2 = np.atleast_2d(sigma1), np.atleast_2d(sigma2)
    diff = mu1 - mu2
    covmean = linalg.sqrtm(sigma1.dot(sigma2))
    covmean = covmean[0] if isinstance(covmean, tuple) else covmean
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
        covmean = covmean[0] if isinstance(covmean, tuple) else covmean
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            raise ValueError("Imaginary component {}".format(np.max(np.abs(covmean.imag))))
        covmean = covmean.real
    return diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean)


def fid_kid(gen_feats, ref_feats):
    from cleanfid.fid import kernel_distance
    mu1, s1 = gen_feats.mean(0), np.cov(gen_feats, rowvar=False)
    mu2, s2 = ref_feats.mean(0), np.cov(ref_feats, rowvar=False)
    return float(frechet_distance(mu1, s1, mu2, s2)), float(kernel_distance(gen_feats, ref_feats))


_clip = None


def clip_scores(files, prompts):
    global _clip
    import open_clip
    from PIL import Image
    if _clip is None:
        model, _, pre = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai", device=DEV)
        _clip = (model.eval(), pre, open_clip.get_tokenizer("ViT-L-14"))
    model, pre, tok = _clip
    out = []
    with torch.no_grad():
        for i in range(0, len(files), 16):
            ims = torch.stack([pre(Image.open(f).convert("RGB")) for f in files[i:i + 16]]).to(DEV)
            txt = tok(prompts[i:i + 16]).to(DEV)  # truncates to 77 tokens
            a = model.encode_image(ims).float()
            b = model.encode_text(txt).float()
            a = a / a.norm(dim=-1, keepdim=True)
            b = b / b.norm(dim=-1, keepdim=True)
            out += (100 * (a * b).sum(-1).clamp(min=0)).cpu().tolist()
    return out


def ref_features():
    return cached_features("mjhq30k_all", files_in(MJHQ))


def score(d):
    meta = json.load(open(os.path.join(ROOT, "models", "MJHQ-30K", "meta_data.json")))
    files = files_in(d)
    ids = [os.path.splitext(os.path.basename(f))[0] for f in files]
    prompts = [meta[i]["prompt"].strip() for i in ids]
    name = os.path.relpath(d, os.path.join(ROOT, "results")).replace("/", "__")
    gen = cached_features(name, files)
    ref = ref_features()
    fid, kid = fid_kid(gen, ref)
    # category-matched reference (same categories, all 3,000 images each)
    cats = sorted({os.path.basename(os.path.dirname(f)) for f in files})
    ref_files_all = files_in(MJHQ)
    mask = np.array([os.path.basename(os.path.dirname(f)) in cats for f in ref_files_all])
    clip = clip_scores(files, prompts)
    os.makedirs(os.path.join(ROOT, "results", "clip_scores"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "clip_scores", f"{name}.json"), "w") as f:
        json.dump(dict(zip(ids, clip)), f)
    res = {"dir": d, "n": len(files), "fid": fid, "kid": kid, "clip": float(np.mean(clip)),
           "clip_std": float(np.std(clip)), "categories": cats, "ref_n": int(mask.sum())}
    with open(os.path.join(ROOT, "results", "quality.jsonl"), "a") as f:
        f.write(json.dumps(res) + "\n")
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items() if k != "categories"}), flush=True)
    return res


if __name__ == "__main__":
    if sys.argv[1] == "ref":
        f = ref_features()
        print("reference features", f.shape)
    else:
        for d in sys.argv[2:]:
            score(d)
