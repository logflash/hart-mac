"""Build the NVIDIA-to-Mac transfer package: <project>/../cuda_transfer/ and cuda_transfer.tar.gz.

  .venv-cuda/bin/python -m cuda.build_transfer [--out DIR] [--no-archive]

cuda_transfer/
  README_INTEGRATION.md, install.sh, verify_package.py    (from cuda/transfer/)
  MANIFEST.json      file list (size, SHA-256), repository commits, checkpoint revisions + hashes, environments,
                     experiment configurations, Mac dependencies of the package scripts
  SHA256SUMS         `shasum -a 256 -c SHA256SUMS` compatible, every file of the package
  env/               lock files of the Linux environments, kernel build record, Mac environment requirements
  tinyhart/          the payload, at the same relative paths as in the Mac project (only files the CUDA track created)

Excluded: checkpoints, datasets, virtual environments, compiled binaries (cuda/build/, *.whl, *.so, __pycache__) and
every pre-existing Mac file. Large result files are hard-linked into the package (same filesystem), small ones copied.
"""
import argparse
import ast
import datetime
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PAYLOAD_DIRS = ["cuda", "paper_figs", "report/cuda", "results/cuda", "results/paper_figs",
                "results/dumps/cuda_fp32", "results/dumps/cuda_fp16", "results/dumps/cuda_fp32_fastvar",
                "results/dumps/cuda_fp16_fastvar"]
EXCLUDE_DIRS = {"__pycache__", "build"}
EXCLUDE_EXT = {".pyc", ".so", ".whl", ".o"}
MAC_DEP_FILES = ["reference/dump_reference.py", "reference/upstream_shim.py", "reference/mps_opts.py",
                 "eval/prompts.py", "eval/metrics.py", "eval/stats.py", "mlx_hart/validate.py", "mlx_hart/pipeline.py",
                 "mlx_hart/model.py", "bench/bench.py", "bench/bench_torch.py", "bench/common.py", "scripts/download.py",
                 "results/parity_cpu_fp32_mlx_float32_strict.json", "results/parity_cpu_fp32_mlx_float16_strict.json",
                 "results/parity_cpu_fp32_fastvar_mlx_float32_fastvar_strict.json", "results/bench.jsonl",
                 "results/quality.jsonl", "results/quality_stats.json", "results/features/mjhq30k_all.npz",
                 "results/dumps/cpu_fp32/manifest.json", "results/dumps/cpu_fp32_fastvar/manifest.json"]
MAC_MODULES = ["reference", "eval", "mlx_hart", "bench", "scripts", "hart", "hart_backend"]
MAC_ENVS = {"ref": ["torch", "numpy", "transformers", "PIL"],               # cuda.crosscheck / summarize / paper_figs
            "mlx": ["mlx", "mlx_lm", "numpy", "PIL", "transformers", "torch"]}  # mlx_hart.validate / generate_mac


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def sh(*cmd, cwd=None):
    return subprocess.run(cmd, capture_output=True, text=True, cwd=cwd).stdout.strip()


def git(path):
    return {"url": sh("git", "-C", path, "remote", "get-url", "origin"), "commit": sh("git", "-C", path, "rev-parse", "HEAD"),
            "content_modified": bool(sh("git", "-C", path, "-c", "core.fileMode=false", "status", "--porcelain",
                                        "--untracked-files=no"))}


def payload_files():
    out = []
    for d in PAYLOAD_DIRS:
        for dp, dns, fns in os.walk(os.path.join(ROOT, d)):
            dns[:] = sorted(x for x in dns if x not in EXCLUDE_DIRS)
            for fn in sorted(fns):
                if os.path.splitext(fn)[1] not in EXCLUDE_EXT:
                    out.append(os.path.relpath(os.path.join(dp, fn), ROOT))
    return out


def third_party(files):
    std, local = set(sys.stdlib_module_names), {"cuda", "paper_figs"}
    mods = set()
    for f in files:
        if f.endswith(".py"):
            for node in ast.walk(ast.parse(open(os.path.join(ROOT, f), encoding="utf-8").read())):
                names = ([n.name for n in node.names] if isinstance(node, ast.Import) else
                         [node.module] if isinstance(node, ast.ImportFrom) and node.module and node.level == 0 else [])
                mods |= {n.split(".")[0] for n in names}
    return sorted(mods - std - local - set(MAC_MODULES))


def experiments():
    R = lambda *p: os.path.join(ROOT, "results", *p)
    E = {"reference_dumps": {}, "crosschecks": {}, "benchmarks": [], "quality_sets": {}, "paper_figs": {}}
    for p in sorted(glob.glob(R("dumps", "cuda_*", "manifest.json"))):
        m = json.load(open(p))
        E["reference_dumps"][os.path.basename(os.path.dirname(p))] = {
            k: v for k, v in m.items() if k not in ("machine", "runs")} | {
            "prompts": [{"id": r["id"], "seed": r["seed"], "category": r["category"]} for r in m["runs"]]}
    for p in sorted(glob.glob(R("cuda", "crosscheck", "*.json"))):
        m = json.load(open(p))
        E["crosschecks"][os.path.basename(p)] = {k: m.get(k) for k in (
            "ref", "device", "impl", "precision", "attention", "strict", "patches", "torch")}
    for l in open(R("cuda", "bench.jsonl")):
        b = json.loads(l)
        E["benchmarks"].append({k: b.get(k) for k in (
            "variant", "impl", "precision", "weights", "autocast_fp16", "attention", "patches", "text_offload", "cfg",
            "more_smooth", "diffusion_steps", "resolution", "batch", "time", "error", "error_phase")}
            | {"runs": b.get("stages", {}).get("total", {}).get("n")})
    for p in sorted(glob.glob(R("cuda", "images", "*.json"))):
        E["quality_sets"][os.path.basename(p)[:-5]] = json.load(open(p))
    E["quality_scoring"] = [json.loads(l).get("scored_with") for l in open(R("cuda", "quality.jsonl"))][-1]
    for p in sorted(glob.glob(R("paper_figs", "*", "run.json"))):
        m = json.load(open(p, encoding="utf-8"))
        E["paper_figs"][os.path.basename(os.path.dirname(p))] = {k: v for k, v in m.items()
                                                                 if k not in ("images", "machine")}
    return E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(ROOT), "cuda_transfer"))
    ap.add_argument("--no-archive", action="store_true")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    if os.path.exists(out):
        shutil.rmtree(out)
    pay = os.path.join(out, "tinyhart")
    files = payload_files()
    # never package a pre-existing Mac file: every payload path must lie in a directory the CUDA track created
    assert all(any(f == d or f.startswith(d + "/") for d in PAYLOAD_DIRS) for f in files)
    entries = []
    for f in files:
        src, dst = os.path.join(ROOT, f), os.path.join(pay, f)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.getsize(src) > (1 << 20):
            os.link(src, dst)
        else:
            shutil.copy2(src, dst)
        entries.append({"path": f, "bytes": os.path.getsize(dst), "sha256": sha256(dst)})
    for f in ("README_INTEGRATION.md", "install.sh", "verify_package.py"):
        shutil.copy2(os.path.join(ROOT, "cuda", "transfer", f), os.path.join(out, f))
    os.chmod(os.path.join(out, "install.sh"), 0o755)
    os.chmod(os.path.join(out, "verify_package.py"), 0o755)

    env = os.path.join(out, "env")
    os.makedirs(env)
    for name in (".venv-cuda", ".venv-cuda-eval"):
        frz = sh("uv", "pip", "freeze", "--python", os.path.join(ROOT, name, "bin", "python"))
        open(os.path.join(env, f"requirements{name[5:]}.txt"), "w").write(
            f"# uv pip freeze of {name} (Linux, NVIDIA side); recreate with cuda/setup_env.sh\n{frz}\n")
    shutil.copy2(os.path.join(ROOT, ".venv-cuda", "wheels", "BUILD_INFO.json"), os.path.join(env, "hart_backend_BUILD_INFO.json"))
    open(os.path.join(env, "mac_environments.md"), "w").write(
        "# Mac environments used by the package scripts (already part of the Mac project)\n\n"
        "* `.venv` (MLX): mlx 0.32.5, mlx-lm 0.32.2, transformers 5.24.1, torch 2.15.0, Pillow, NumPy -- runs "
        "`mlx_hart.validate` and `paper_figs.generate_mac --variant mlx_*`.\n"
        "* `.venv-ref` (PyTorch reference): torch 2.15.0, transformers 4.42.2, Pillow, NumPy -- runs "
        "`cuda.crosscheck --device mps`, `paper_figs.generate_mac --variant torch_mps_*`, `paper_figs.make_figure`, "
        "`paper_figs.summarize`, `cuda.summarize_mac`, `cuda.make_latex`.\n"
        "* No new packages are needed. `verify_package.py --project` checks both environments.\n"
        "* The NVIDIA-only scripts (`cuda/dump_cuda.py`, `bench_cuda.py`, `generate_cuda.py`, `score_cuda.py`, "
        "`paper_figs/generate_cuda.py`) need the Linux environments in this folder's requirements files and an NVIDIA "
        "GPU; they are included for reproducibility, not for use on the Mac.\n")

    sys.path.insert(0, ROOT)
    from scripts.download import PINS  # noqa: E402  (the Mac's pinned checkpoint revisions)
    ck = json.load(open(os.path.join(ROOT, "results", "cuda", "checksums.json")))
    mlx_man = json.load(open(os.path.join(ROOT, "checkpoints", "mlx", "manifest.json")))
    meta = os.path.join(ROOT, "checkpoints", "MJHQ-30K", "meta_data.json")
    third = third_party(files)
    manifest = {
        "package": "cuda_transfer", "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "purpose": "NVIDIA CUDA reference track of tinyHART: reference dumps, validation tooling, NVIDIA results, "
                   "paper-prompt reproductions, LaTeX sections -- for the Mac project",
        "payload_root": "tinyhart",
        "install": "./install.sh /path/to/tinyhart   (never overwrites; then verify_package.py --project)",
        "repositories": {"hart_upstream": git(os.path.join(os.path.dirname(ROOT), "tinyhart_nvidia", "hart")
                                              if not os.path.isdir(os.path.join(os.path.dirname(ROOT), "hart"))
                                              else os.path.join(os.path.dirname(ROOT), "hart")),
                         "fastvar": git(os.path.join(ROOT, "baselines", "FastVAR")),
                         "tinyhart": {"commit": sh("git", "-C", ROOT, "rev-parse", "HEAD") or None,
                                      "note": "no commits in the repository; the payload lists every file it adds"}},
        "checkpoints": {"revisions": {k: {"repo_id": v["repo_id"], "revision": v["revision"]} for k, v in PINS.items()}
                        | {"MJHQ-30K": {"repo_id": "playgroundai/MJHQ-30K", "revision": "15b0a65 (meta_data.json)",
                                        "meta_data_sha256": sha256(meta)}},
                        "files_sha256": {k: v["sha256"] for k, v in ck.items()}
                        | {f"checkpoints/mlx/{k}": v["sha256"] for k, v in mlx_man["files"].items()},
                        "note": "not included in the package; must already exist in the Mac project"},
        "environments": {"linux_cuda": "env/requirements-cuda.txt", "linux_metrics": "env/requirements-cuda-eval.txt",
                         "hart_backend_build": json.load(open(os.path.join(env, "hart_backend_BUILD_INFO.json"))),
                         "cuda_toolkit_archives_sha256": {
                             "cuda_nvcc-linux-x86_64-12.1.105": "0b85f7eee17788abbd170b0b493c74ce2e9fd5a9604461b99c2c378165e1083b",
                             "cuda_cudart-linux-x86_64-12.1.105": "6096ec878c8c443258d39c6e9cf2decef127f8aa8da594fdc5a336d047ab6bd9",
                             "cuda_cccl-linux-x86_64-12.1.109": "b84ef3ec3dc1b4891267be25846f0c3ed7f9fa84154d59eba805402b86991baa"},
                         "machine": json.load(open(os.path.join(ROOT, "results", "paper_figs", "cuda_fp16_half_offload",
                                                                "run.json"), encoding="utf-8"))["machine"]},
        "mac_environments": {"required_modules": MAC_ENVS, "notes": "env/mac_environments.md"},
        "mac_dependencies": {"files": {f: sha256(os.path.join(ROOT, f)) for f in MAC_DEP_FILES},
                             "modules": MAC_MODULES,
                             "upstream": "../hart (mit-han-lab/hart @ e28a41f) next to the project, or $HART_UPSTREAM"},
        "third_party_modules": third,
        "experiments": experiments(),
        "files": entries,
    }
    json.dump(manifest, open(os.path.join(out, "MANIFEST.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    sums = []
    for dp, _, fns in os.walk(out):
        for fn in sorted(fns):
            p = os.path.join(dp, fn)
            if fn != "SHA256SUMS":
                sums.append(f"{sha256(p)}  {os.path.relpath(p, out)}")
    open(os.path.join(out, "SHA256SUMS"), "w").write("\n".join(sorted(sums, key=lambda s: s[66:])) + "\n")
    total = sum(e["bytes"] for e in entries)
    print(f"package: {out}  payload files {len(entries)} ({total / 1e9:.2f} GB); third-party modules: {', '.join(third)}")
    if not a.no_archive:
        arc = out + ".tar.gz"
        subprocess.run(f"tar -C '{os.path.dirname(out)}' -cf - '{os.path.basename(out)}' | pigz -6 > '{arc}'",
                       shell=True, check=True)
        h = sha256(arc)
        open(arc + ".sha256", "w").write(f"{h}  {os.path.basename(arc)}\n")
        print(f"archive: {arc} ({os.path.getsize(arc) / 1e9:.2f} GB) sha256 {h}")


if __name__ == "__main__":
    main()
