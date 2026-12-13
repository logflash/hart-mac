"""Uncertainty for the quality comparisons (run in the PyTorch env after scoring).

  .venv-ref/bin/python -m eval.stats

* KID (unbiased MMD^2 with the polynomial kernel k(a,b) = (a.b/d + 1)^3, as clean-fid) against a fixed random
  subset of 2,000 MJHQ-30K reference features; 95% bootstrap CI over generated images, and the paired-bootstrap
  CI of the difference to the fp16 baseline (same resampled prompt indices). Kernel matrices are precomputed,
  so each bootstrap draw is only an index operation.
* CLIP: paired per-prompt difference to the baseline, 95% bootstrap CI.
"""
import glob
import json
import os

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
R = os.path.join(ROOT, "results")
BASE = "images__mlx_fp16"


def kern(a, b):
    return (a.astype(np.float64) @ b.astype(np.float64).T / a.shape[1] + 1) ** 3


def load_feats(name):
    z = np.load(os.path.join(R, "features", f"{name}.npz"), allow_pickle=True)
    ids = [os.path.splitext(os.path.basename(f))[0] for f in z["files"]]
    return dict(zip(ids, z["feats"]))


class KID:
    def __init__(self, ref):
        self.ref = ref
        Kxx = kern(ref, ref)
        m = len(ref)
        self.xx = (Kxx.sum() - np.trace(Kxx)) / (m * (m - 1))

    def prep(self, Y):
        return kern(Y, Y), kern(self.ref, Y).mean(0)  # Kyy, mean_x k(x, y_j)

    def value(self, prep, idx):
        Kyy, kxy = prep
        S = Kyy[np.ix_(idx, idx)]
        # U-statistic over pairs of DISTINCT underlying samples: with resampling, duplicated draws would
        # otherwise contribute self-similarity k(y, y) and bias KID upward
        keep = idx[:, None] != idx[None, :]
        return self.xx + (S * keep).sum() / keep.sum() - 2 * kxy[idx].mean()


def main(B=1000, seed=0, base="mlx_fp16", out_name="quality_stats.json", only=None):
    rng = np.random.default_rng(seed)
    ref = np.load(os.path.join(R, "features", "mjhq30k_all.npz"), allow_pickle=True)["feats"]
    kid = KID(ref[rng.choice(len(ref), 2000, replace=False)])
    names = sorted(os.path.splitext(os.path.basename(p))[0]
                   for p in glob.glob(os.path.join(R, "features", "*.npz")) if "mjhq30k_all" not in p)
    BASE_ = "images__" + base
    base_f = load_feats(BASE_)
    base_c = json.load(open(os.path.join(R, "clip_scores", f"{BASE_}.json")))
    if only:
        names = [n for n in names if n.replace("images__", "") in only or n == BASE_]
    out = {}
    for name in names:
        f = load_feats(name)
        ids = sorted(set(f) & set(base_f))
        P = kid.prep(np.stack([f[i] for i in ids]))
        Pb = kid.prep(np.stack([base_f[i] for i in ids]))
        full = np.arange(len(ids))
        draws = [rng.integers(0, len(ids), len(ids)) for _ in range(B)]
        ks = np.array([kid.value(P, d) for d in draws])
        dks = ks - np.array([kid.value(Pb, d) for d in draws])
        r = {"n": len(ids), "kid": float(kid.value(P, full)),
             "kid_ci": [float(np.percentile(ks, 2.5)), float(np.percentile(ks, 97.5))],
             "dkid": float(kid.value(P, full) - kid.value(Pb, full)),
             "dkid_ci": [float(np.percentile(dks, 2.5)), float(np.percentile(dks, 97.5))]}
        cp = os.path.join(R, "clip_scores", f"{name}.json")
        if os.path.exists(cp):
            c = json.load(open(cp))
            d = np.array([c[i] - base_c[i] for i in ids if i in c and i in base_c])
            if len(d):
                bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)]
                r.update({"clip": float(np.mean([c[i] for i in ids if i in c])), "dclip": float(d.mean()),
                          "dclip_ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]})
        out[name.replace("images__", "")] = r
        print(name, json.dumps({k: (np.round(v, 5).tolist() if isinstance(v, (list, float)) else v) for k, v in r.items()}),
              flush=True)
    json.dump(out, open(os.path.join(R, out_name), "w"), indent=1)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="mlx_fp16")
    ap.add_argument("--out", default="quality_stats.json")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    main(base=a.base, out_name=a.out, only=a.only)
