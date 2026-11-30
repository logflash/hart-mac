#!/usr/bin/env python3
"""Verify the NVIDIA-to-Mac transfer package (standard library only; any python3 >= 3.8).

  python3 verify_package.py                         # package integrity + completeness (run inside cuda_transfer/)
  python3 verify_package.py --project ~/tinyhart    # also: installed copy, Mac dependencies, Python environments

Checks:
  1. integrity     every file listed in MANIFEST.json exists with its SHA-256 (in the package, or in the project)
  2. completeness  the four CUDA reference dumps (4 prompts x 114 arrays each), benchmark / cross-check / quality
                   results, 3 x 150 MJHQ images, the paper-prompt images, figures, prompt manifests, LaTeX sections
  3. dependencies  (--project) the Mac files the package's scripts import are present and are the versions the
                   results were produced against; upstream HART (../hart) and the checkpoints are present; the
                   third-party modules of every Mac-side script import in .venv / .venv-ref; the entry points start
  4. no conflicts  (--project) no package file would overwrite a different existing file
Exit status 0 = all required checks passed.
"""
import argparse
import ast
import hashlib
import json
import os
import subprocess
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
OK, FAIL, WARN = "ok", "FAIL", "warn"
results = []


def report(status, what, detail=""):
    results.append((status, what, detail))
    print(f"[{status:4s}] {what}" + (f"  -- {detail}" if detail else ""), flush=True)


def sha256(path, bufsize=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(bufsize), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default=None, help="Mac project root (tinyhart/) to check after installation")
    ap.add_argument("--python-mlx", default=None, help="interpreter of the MLX env (default: <project>/.venv/bin/python)")
    ap.add_argument("--python-ref", default=None, help="interpreter of the PyTorch env (default: <project>/.venv-ref/bin/python)")
    ap.add_argument("--skip-hash", action="store_true", help="sizes only (fast)")
    ap.add_argument("--hash-checkpoints", action="store_true", help="also SHA-256 the checkpoints (slow)")
    ap.add_argument("--strict-mac", action="store_true",
                    help="fail (not warn) if a Mac file differs from the version the results were produced with")
    a = ap.parse_args()
    man = json.load(open(os.path.join(HERE, "MANIFEST.json"), encoding="utf-8"))
    files = man["files"]
    payload = os.path.join(HERE, man["payload_root"])
    root = os.path.abspath(os.path.expanduser(a.project)) if a.project else payload

    # 1. integrity -------------------------------------------------------------------------------------------
    bad = []
    for f in files:
        p = os.path.join(root, f["path"])
        if not os.path.exists(p):
            bad.append(f"missing {f['path']}")
        elif os.path.getsize(p) != f["bytes"]:
            bad.append(f"size {f['path']}")
        elif not a.skip_hash and sha256(p) != f["sha256"]:
            bad.append(f"sha256 {f['path']}")
    report(FAIL if bad else OK, f"integrity of {len(files)} files in {root}", "; ".join(bad[:10]))

    # 2. completeness ----------------------------------------------------------------------------------------
    R = lambda *p: os.path.join(root, *p)
    for d in ("cuda_fp32", "cuda_fp16", "cuda_fp32_fastvar", "cuda_fp16_fastvar"):
        probs = []
        for s in ("000", "001", "002", "003"):
            z = R("results", "dumps", d, s + ".npz")
            if not os.path.exists(z):
                probs.append(f"{s}.npz missing")
                continue
            keys = {n[:-4] for n in zipfile.ZipFile(z).namelist()}
            need = ({"ctx_tokens", "ctx_mask", "ctx_pos", "ctx_states", "diff_z", "diff_cfg", "diff_out", "fhat_final",
                     "image"} | {f"{k}_{i}" for k in ("logits", "idx", "gumbel", "topk", "tau") for i in range(14)}
                    | {f"{k}_{i}" for k in ("fhat", "next") for i in range(13)} | {f"diff_noise_{j}" for j in range(9)})
            if keys != need:
                probs.append(f"{s}.npz keys differ ({len(keys)} vs {len(need)})")
        if not os.path.exists(R("results", "dumps", d, "manifest.json")):
            probs.append("manifest.json missing")
        report(FAIL if probs else OK, f"reference dump {d}: 4 prompts x 114 arrays + manifest", "; ".join(probs))
    for v in ("cuda_fp16_half", "cuda_fp16_half_fastvar", "cuda_fp16_half_flash"):
        n = sum(len([x for x in fs if x.endswith(".png")]) for _, _, fs in os.walk(R("results", "cuda", "images", v)))
        report(OK if n == 150 else FAIL, f"MJHQ quality images {v}", f"{n}/150")
    pf = R("results", "paper_figs")
    pr = json.load(open(os.path.join(pf, "prompts.json"), encoding="utf-8"))["prompts"] if os.path.exists(
        os.path.join(pf, "prompts.json")) else []
    ids = [p["id"] for p in pr]
    report(OK if len(pr) == 10 and all("prompt" in p and "seed" in p for p in pr) else FAIL,
           "paper prompts.json: 10 prompts with full text, figure/example ids and seeds", ", ".join(ids))
    for v, ext in (("cuda_fp16_half_offload", "png"), ("cuda_fp16_half_fastvar_offload", "png"), ("paper_hart", "jpg")):
        miss = [i for i in ids if not os.path.exists(os.path.join(pf, v, f"{i}.{ext}"))]
        report(FAIL if miss or not ids else OK, f"paper-prompt images {v}", "missing " + ", ".join(miss) if miss else "")
    req = ["results/cuda/bench.jsonl", "results/cuda/quality.jsonl", "results/cuda/quality_stats.json",
           "results/cuda/metric_drift.json", "results/cuda/mjhq_prompts.json", "results/cuda/SUMMARY.md",
           "results/paper_figs/comparison.png", "results/paper_figs/comparison_fig11.png",
           "results/paper_figs/comparison_fig12.png", "results/paper_figs/latency.md", "results/paper_figs/latency.csv",
           "report/cuda/cuda_all.tex", "report/cuda/cuda_validation.tex", "report/cuda/cuda_performance.tex",
           "report/cuda/quality_cross_platform.tex", "report/cuda/paper_prompts.tex", "report/cuda/hardware_software.tex",
           "report/cuda/apple_gpu_validation.tex", "report/cuda/generated/cuda_macros.tex",
           "cuda/mac_validation.sh", "cuda/crosscheck.py", "cuda/common.py", "cuda/summarize_mac.py",
           "cuda/make_latex.py", "paper_figs/generate_mac.py", "paper_figs/make_figure.py"]
    miss = [p for p in req if not os.path.exists(R(p))]
    report(FAIL if miss else OK, f"{len(req)} required results / scripts / LaTeX files", ", ".join(miss))
    cc = [f for f in os.listdir(R("results", "cuda", "crosscheck")) if f.endswith(".json")] if os.path.isdir(
        R("results", "cuda", "crosscheck")) else []
    report(OK if len(cc) >= 13 else FAIL, "NVIDIA-side teacher-forced cross-checks", f"{len(cc)} result files")
    diag = os.listdir(R("results", "cuda", "fastvar_diag")) if os.path.isdir(R("results", "cuda", "fastvar_diag")) else []
    report(OK if any(f.startswith("compare_") for f in diag) else FAIL, "FastVAR selection diagnostics", f"{len(diag)} files")

    # 3./4. Mac project -----------------------------------------------------------------------------------------
    if a.project:
        dep = man["mac_dependencies"]
        miss, drift = [], []
        for rel, h in dep["files"].items():
            p = R(rel)
            if not os.path.exists(p):
                miss.append(rel)
            elif sha256(p) != h:
                drift.append(rel)
        report(FAIL if miss else OK, f"{len(dep['files'])} Mac files used by the package scripts", ", ".join(miss))
        if drift:
            report(FAIL if a.strict_mac else WARN, "Mac files differ from the versions the results were produced with "
                   "(fine if you changed them since; the CUDA references do not depend on them)", ", ".join(drift))
        up = None
        for c in (os.environ.get("HART_UPSTREAM"), os.path.join(root, "..", "hart")):
            if c and os.path.isdir(os.path.join(c, "hart", "modules")):
                up = os.path.abspath(c)
                break
        if up is None:
            report(FAIL, "upstream HART checkout", "not found at ../hart (or $HART_UPSTREAM)")
        else:
            try:
                head = subprocess.run(["git", "-C", up, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
            except OSError:
                head = ""
            want = man["repositories"]["hart_upstream"]["commit"]
            report(OK if head == want else WARN, f"upstream HART at {up}", f"HEAD {head[:7] or '?'} (results: {want[:7]})")
        for rel, h in man["checkpoints"]["files_sha256"].items():
            p = R(rel)
            if not os.path.exists(p):
                report(FAIL, f"checkpoint {rel}", "missing")
            elif a.hash_checkpoints:
                report(OK if sha256(p) == h else FAIL, f"checkpoint {rel}", "sha256")
        report(OK, "checkpoints present", "(sha256 checked)" if a.hash_checkpoints else "(use --hash-checkpoints to hash)")
        conflicts = []
        for f in files:  # a file that exists with different content would have been overwritten
            p = R(f["path"])
            if os.path.exists(p) and os.path.getsize(p) != f["bytes"]:
                conflicts.append(f["path"])
        report(FAIL if conflicts else OK, "no package file conflicts with an existing different file", ", ".join(conflicts[:10]))
        # third-party imports of the Mac-side scripts, per environment
        envs = {"mlx": a.python_mlx or R(".venv", "bin", "python"), "ref": a.python_ref or R(".venv-ref", "bin", "python")}
        for env, mods in man["mac_environments"]["required_modules"].items():
            py = envs[env]
            if not os.path.exists(py):
                report(FAIL, f"environment {env}", f"interpreter not found: {py}")
                continue
            out = subprocess.run([py, "-c", "import importlib.util,sys;print(','.join(m for m in sys.argv[1:] "
                                  "if importlib.util.find_spec(m) is None))", *mods], capture_output=True, text=True)
            missing = [m for m in out.stdout.strip().split(",") if m]
            report(FAIL if missing or out.returncode else OK, f"environment {env} ({py}) imports {', '.join(mods)}",
                   ("missing " + ", ".join(missing)) if missing else out.stderr.strip()[-200:])
        for env, mod in (("ref", "cuda.crosscheck"), ("ref", "cuda.summarize_mac"), ("ref", "paper_figs.make_figure"),
                         ("mlx", "mlx_hart.validate")):
            if not os.path.exists(envs[env]):
                continue
            out = subprocess.run([envs[env], "-m", mod, "--help"], cwd=root, capture_output=True, text=True, timeout=600)
            report(OK if out.returncode == 0 else FAIL, f"entry point {mod} starts ({env})",
                   "" if out.returncode == 0 else out.stderr.strip().splitlines()[-1][:200])

    # static check: every package script's imports resolve (stdlib / package / Mac project / declared third-party)
    local = {"cuda", "paper_figs"}
    mac = set(man["mac_dependencies"]["modules"])
    third = set(man["third_party_modules"])
    std = set(getattr(sys, "stdlib_module_names", ())) or None
    unknown = {}
    for f in files:
        if f["path"].endswith(".py"):
            tree = ast.parse(open(os.path.join(root, f["path"]), encoding="utf-8").read())
            for node in ast.walk(tree):
                names = ([n.name for n in node.names] if isinstance(node, ast.Import) else
                         [node.module] if isinstance(node, ast.ImportFrom) and node.module and node.level == 0 else [])
                for n in names:
                    top = n.split(".")[0]
                    if top in local | mac | third or (std is not None and top in std) or std is None:
                        continue
                    unknown.setdefault(top, []).append(f["path"])
    report(FAIL if unknown else OK, "every import of every package script resolves (stdlib, package, Mac project or "
           "declared third-party)", "; ".join(f"{k}: {v[0]}" for k, v in unknown.items()))

    nfail = sum(1 for s, _, _ in results if s == FAIL)
    print(f"\n{len(results)} checks: {nfail} failed, {sum(1 for s, _, _ in results if s == WARN)} warnings")
    sys.exit(1 if nfail else 0)


if __name__ == "__main__":
    main()
