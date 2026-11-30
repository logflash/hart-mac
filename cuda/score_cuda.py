"""FID / KID / CLIP for the CUDA image sets with the Mac metric code itself (eval/metrics.py: clean-fid Inception-v3
in 'clean' mode; OpenAI CLIP ViT-L/14 with prompts truncated to 77 tokens, 100 * max(cos, 0)) against the same
MJHQ-30K reference features (results/features/mjhq30k_all.npz, 30,000 images), and eval/stats.py's KID
(2,000-image reference subset, rng seed 0) with paired-bootstrap dKID / dCLIP 95% CIs.

  .venv-cuda-eval/bin/python -m cuda.score_cuda drift     # Mac image sets re-featurized on CUDA: metric device drift
  .venv-cuda-eval/bin/python -m cuda.score_cuda score results/cuda/images/cuda_fp16_half [more dirs]
  .venv-cuda-eval/bin/python -m cuda.score_cuda stats     # -> results/cuda/quality_stats.json

Only the device differs from the Mac scoring (eval.metrics.DEV -> cuda); every output goes to results/cuda/.
Paired statistics compare features/CLIP computed on the same device (the Mac baselines are re-featurized on CUDA by
`drift`), so device drift of the metric cannot masquerade as a quality difference.
"""
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
import eval.metrics as M  # noqa: E402
from eval.stats import KID  # noqa: E402

M.DEV = torch.device("cuda")
OUT = os.path.join(ROOT, "results", "cuda")
MAC_BASES = ["mlx_fp16", "torch_mps_fp16", "mlx_fp16_fastvar", "mlx_fp32"]


def versions():
    import cleanfid
    import open_clip
    return {"device": torch.cuda.get_device_name(0), "torch": torch.__version__,
            "clean_fid": getattr(cleanfid, "__version__", "0.1.35"), "open_clip": open_clip.__version__}


def featurize(name, files):
    p = os.path.join(OUT, "features", f"{name}.npz")
    rel = [os.path.relpath(f, ROOT) for f in files]
    if os.path.exists(p):
        z = np.load(p, allow_pickle=True)
        if list(z["files"]) == rel:
            return z["feats"]
    os.makedirs(os.path.dirname(p), exist_ok=True)
    feats = M.inception_features(files)
    np.savez(p, feats=feats, files=np.array(rel))
    return feats


def clip_for(name, files):
    p = os.path.join(OUT, "clip_scores", f"{name}.json")
    if os.path.exists(p):
        return json.load(open(p))
    meta = json.load(open(os.path.join(ROOT, "checkpoints", "MJHQ-30K", "meta_data.json")))
    ids = [os.path.splitext(os.path.basename(f))[0] for f in files]
    c = dict(zip(ids, M.clip_scores(files, [meta[i]["prompt"].strip() for i in ids])))
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(c, open(p, "w"))
    return c


def ref_feats():
    return np.load(os.path.join(ROOT, "results", "features", "mjhq30k_all.npz"), allow_pickle=True)["feats"]


def score(d):
    d = os.path.abspath(d)
    files = M.files_in(d)
    name = os.path.relpath(d, os.path.join(ROOT, "results")).replace("/", "__")
    feats = featurize(name, files)
    fid, kid = M.fid_kid(feats, ref_feats())
    clip = list(clip_for(name, files).values())
    res = {"dir": os.path.relpath(d, ROOT), "n": len(files), "fid": fid, "kid": kid, "clip": float(np.mean(clip)),
           "clip_std": float(np.std(clip)), "scored_with": versions()}
    with open(os.path.join(OUT, "quality.jsonl"), "a") as f:
        f.write(json.dumps(res) + "\n")
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items() if k != "scored_with"}),
          flush=True)


def drift():
    """Re-featurize Mac image sets on CUDA and compare with the Mac (MPS) features / CLIP scores / FID / KID."""
    ref = ref_feats()
    mac_q = {}
    for line in open(os.path.join(ROOT, "results", "quality.jsonl")):
        r = json.loads(line)
        mac_q[os.path.basename(r["dir"].rstrip("/"))] = r
    out = {"scored_with": versions()}
    for v in MAC_BASES:
        files = M.files_in(os.path.join(ROOT, "results", "images", v))
        fc = featurize(f"mac__{v}", files)
        z = np.load(os.path.join(ROOT, "results", "features", f"images__{v}.npz"), allow_pickle=True)
        assert list(z["files"]) == [os.path.relpath(f, ROOT) for f in files]
        fm = z["feats"]
        cc = clip_for(f"mac__{v}", files)
        cm = json.load(open(os.path.join(ROOT, "results", "clip_scores", f"images__{v}.json")))
        dc = np.array([cc[i] - cm[i] for i in cc])
        fid_c, kid_c = M.fid_kid(fc, ref)
        fid_m, kid_m = M.fid_kid(fm, ref)
        out[v] = {"n": len(files), "feat_max_abs": float(np.abs(fc - fm).max()),
                  "feat_rel": float(np.linalg.norm(fc - fm) / np.linalg.norm(fm)),
                  "fid_cuda": fid_c, "fid_mac_features": fid_m, "fid_mac_reported": mac_q.get(v, {}).get("fid"),
                  "kid_cuda": kid_c, "kid_mac_features": kid_m,
                  "clip_cuda": float(np.mean(list(cc.values()))), "clip_mac": float(np.mean(list(cm.values()))),
                  "clip_abs_diff_max": float(np.abs(dc).max()), "clip_abs_diff_mean": float(np.abs(dc).mean())}
        print(v, json.dumps({k: (round(x, 6) if isinstance(x, float) else x) for k, x in out[v].items()}), flush=True)
    json.dump(out, open(os.path.join(OUT, "metric_drift.json"), "w"), indent=1)


def load(name):
    z = np.load(os.path.join(OUT, "features", f"{name}.npz"), allow_pickle=True)
    ids = [os.path.splitext(os.path.basename(f))[0] for f in z["files"]]
    return dict(zip(ids, z["feats"])), json.load(open(os.path.join(OUT, "clip_scores", f"{name}.json")))


def stats(B=1000, seed=0):
    """eval/stats.py's estimators: KID vs. the same 2,000-image MJHQ subset (first draw of default_rng(0)), 95%
    bootstrap CI; paired-bootstrap CIs of dKID and dCLIP against each baseline over the shared prompts."""
    rng = np.random.default_rng(seed)
    ref = ref_feats()
    kid = KID(ref[rng.choice(len(ref), 2000, replace=False)])
    names = sorted(os.path.splitext(f)[0] for f in os.listdir(os.path.join(OUT, "features")))
    cuda_sets = [n for n in names if n.startswith("cuda__images__")]
    out = {"scored_with": versions(), "B": B}
    for name in cuda_sets:
        v = name.replace("cuda__images__", "")
        f, c = load(name)
        bases = [f"mac__{b}" for b in MAC_BASES] + [f"cuda__images__{x}" for x in ("cuda_fp16_half",) if v != x]
        r = {}
        for bname in bases:
            if not os.path.exists(os.path.join(OUT, "features", f"{bname}.npz")):
                continue
            fb, cb = load(bname)
            ids = sorted(set(f) & set(fb))
            P, Pb = kid.prep(np.stack([f[i] for i in ids])), kid.prep(np.stack([fb[i] for i in ids]))
            full = np.arange(len(ids))
            draws = [rng.integers(0, len(ids), len(ids)) for _ in range(B)]
            ks = np.array([kid.value(P, d) for d in draws])
            dks = ks - np.array([kid.value(Pb, d) for d in draws])
            dcl = np.array([c[i] - cb[i] for i in ids])
            bs = [dcl[rng.integers(0, len(dcl), len(dcl))].mean() for _ in range(B)]
            r.setdefault("n", len(ids))
            r.setdefault("kid", float(kid.value(P, full)))
            r.setdefault("kid_ci", [float(np.percentile(ks, 2.5)), float(np.percentile(ks, 97.5))])
            r.setdefault("clip", float(np.mean([c[i] for i in ids])))
            r[f"vs_{bname.split('__')[-1]}"] = {
                "dkid": float(kid.value(P, full) - kid.value(Pb, full)),
                "dkid_ci": [float(np.percentile(dks, 2.5)), float(np.percentile(dks, 97.5))],
                "dclip": float(dcl.mean()), "dclip_ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
        out[v] = r
        print(v, json.dumps(r)[:600], flush=True)
    json.dump(out, open(os.path.join(OUT, "quality_stats.json"), "w"), indent=1)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "drift":
        drift()
    elif cmd == "score":
        for d in sys.argv[2:]:
            score(d)
    elif cmd == "stats":
        stats()
