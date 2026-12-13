"""Run the Mac experiments of the report with one command. Run it from any folder, in the environment of the README.

    python scripts/run_all.py --quick                # a few images per step, to check that everything works
    python scripts/run_all.py                        # all steps
    python scripts/run_all.py profile benchmark      # only these steps
    python scripts/run_all.py --dry-run              # print the commands without running them

Steps (README section):
    check      recompute the report's numbers from the committed results, without a GPU
    profile    time and memory per stage, MAC count, compute and bandwidth limits (2)
    benchmark  latency, memory, CLIP and LPIPS of every configuration on the 16 HART prompts (3, 5, 6)
    stages     time per stage with FastVAR and the guidance cutoff (6)
    swap       time, memory and swap per stage (5)
    replay     teacher forcing; needs the CUDA traces (1)
    clip150    CLIP score of FastVAR over 150 prompts; needs MJHQ-30K (4)

Every command runs in its own process and writes to results/run_all/<quick or full>/. A command that already finished is
skipped, so an interrupted run continues where it stopped; delete its output to run it again. The diffusion models (7)
and the smaller experiments (8) need other environments and are not part of this script.
"""
import argparse
import importlib.util
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STEPS = ("check", "profile", "benchmark", "stages", "swap", "replay", "clip150")
PROMPTS = "eval/hart_paper_prompts_16.json"
HART = "models/hart-0.7b-1024px/llm"
QWEN = "models/Qwen2-VL-1.5B-Instruct"

CONFIGS = {
    "mps": ["--backend", "mps"],
    "mps_fastvar": ["--backend", "mps", "--fastvar"],
    "mps_trim": ["--backend", "mps", "--mps-trim-memory"],
    "mps_trim_fp16text": ["--backend", "mps", "--mps-trim-memory", "--mps-fp16-text"],
    "mlx": ["--backend", "mlx"],
    "mlx_fastvar": ["--backend", "mlx", "--fastvar"],
    "mlx_w8": ["--backend", "mlx", "--quant-bits", "8"],
    "mlx_w4": ["--backend", "mlx", "--quant-bits", "4"],
    "mlx_fastvar_w8": ["--backend", "mlx", "--fastvar", "--quant-bits", "8"],
    "mlx_fastvar_w4": ["--backend", "mlx", "--fastvar", "--quant-bits", "4"],
    "mlx_cutoff36": ["--backend", "mlx", "--cfg-cutoff", "36"],
    "mlx_fastvar_cutoff64": ["--backend", "mlx", "--fastvar", "--cfg-cutoff", "64"],
    "mlx_fastvar_cutoff48": ["--backend", "mlx", "--fastvar", "--cfg-cutoff", "48"],
    "mlx_fastvar_cutoff36": ["--backend", "mlx", "--fastvar", "--cfg-cutoff", "36"],
}
QUICK_CONFIGS = ("mps_trim_fp16text", "mlx", "mlx_fastvar_cutoff64")
STAGES = {
    "mlx": [],
    "mlx_fastvar": ["--fastvar"],
    "mlx_cutoff64": ["--cfg-cutoff", "64"],
    "mlx_fastvar_cutoff64": ["--fastvar", "--cfg-cutoff", "64"],
}
SWAP = ("mps", "mps_trim", "mps_trim_fp16text", "mlx")


class Runner:
    def __init__(self, out, dry_run):
        self.out = out
        self.dry_run = dry_run
        self.failed = []
        self.skipped = []

    def run(self, name, command, done=None, cwd=ROOT, env=None):
        """Run one command, show its output and save it in logs/. `done` is the file that a finished run leaves."""
        command = [sys.executable, *map(str, command)]
        if done and done.exists():
            print(f"\n== {name}: already done ({done.relative_to(ROOT)})", flush=True)
            return True
        print(f"\n== {name}\n{shlex.join(['python', *command[1:]]).replace(f'{ROOT}/', '')}", flush=True)
        if self.dry_run:
            return True
        cwd.mkdir(parents=True, exist_ok=True)
        log = self.out / "logs" / f"{name.replace('/', '_')}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        python_path = os.pathsep.join(filter(None, (str(ROOT), os.environ.get("PYTHONPATH"))))
        environment = {**os.environ, "PYTHONPATH": python_path, "PYTHONUNBUFFERED": "1", **(env or {})}
        with log.open("w") as file:
            process = subprocess.Popen(command, cwd=cwd, env=environment, text=True, errors="replace",
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            try:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    file.write(line)
                code = process.wait()
            except KeyboardInterrupt:
                process.wait()
                if done:
                    done.unlink(missing_ok=True)
                sys.exit(f"\nInterrupted during {name}. Run the same command again to continue.")
        if code:
            if done:  # some tools write their summary even when they fail
                done.unlink(missing_ok=True)
            print(f"== {name} FAILED, see {log.relative_to(ROOT)}", flush=True)
            self.failed.append(name)
            return False
        return True

    def skip(self, name, reason):
        print(f"\n== {name}: skipped, {reason}", flush=True)
        self.skipped.append(f"{name} ({reason})")


def installed(module):
    return importlib.util.find_spec(module) is not None


def profile(r, quick):
    out = r.out / "profile"
    for variant in ("fp16",) if quick else ("fp16", "fastvar", "w8", "w4"):
        done = out / f"{variant}.json"
        r.run(f"profile/{variant}", ["-m", "bench.profile_mlx", "--variant", variant, "--out", done], done)
    r.run("profile/macs", ["-m", "bench.macs"])
    # matmul_peak writes results/matmul_peak.json in its current folder; another folder keeps the committed M4 Pro file
    if not r.dry_run:
        (out / "results").mkdir(parents=True, exist_ok=True)
    r.run("profile/limits", ["-m", "bench.matmul_peak"], out / "results/matmul_peak.json", cwd=out)


def benchmark(r, quick):
    out = r.out / "benchmark"
    images = ["--n", "2", "--warmup", "1"] if quick else ["--n", "16"]
    for name in QUICK_CONFIGS if quick else CONFIGS:
        r.run(f"benchmark/{name}",
              ["-m", "eval.quality_benchmark", *CONFIGS[name], "--mode", "generate", *images, "--prompts", PROMPTS,
               "--output-dir", out / name],
              out / name / "summary.json", env={"PYTORCH_ENABLE_MPS_FALLBACK": "0"})
    if not (installed("lpips") and installed("open_clip")):
        r.skip("benchmark/quality", "CLIP and LPIPS need pip install -e '.[evaluation]'")
        return
    for backend, reference in (("mps", "mps_trim_fp16text" if quick else "mps"), ("mlx", "mlx")):
        # the random numbers of MPS and MLX differ, so LPIPS only makes sense within one backend
        runs = [out / name for name in CONFIGS
                if name.startswith(backend) and (r.dry_run or (out / name / "summary.json").exists())]
        if r.dry_run or (out / reference / "summary.json").exists():
            r.run(f"benchmark/quality_{backend}",
                  ["-m", "eval.compare_runs", *runs, "--reference", out / reference,
                   "--out", out / f"quality_{backend}.json"])


def stages(r, quick):
    for name in ("mlx_fastvar_cutoff64",) if quick else STAGES:
        done = r.out / "stages" / f"{name}.json"
        r.run(f"stages/{name}", ["-m", "eval.profile_mlx_stages", *STAGES[name], "--images", 1 if quick else 3,
                                 "--out", done], done)


def swap(r, quick):
    for name in ("mps_trim_fp16text",) if quick else SWAP:
        out = r.out / "swap" / name
        if r.run(f"swap/{name}", ["-m", "eval.swap_trace", *CONFIGS[name], *(["--n", "1"] if quick else []),
                                  "--out", out], out / "trace_summary.json"):
            r.run(f"swap/{name}_report", ["-m", "eval.swap_trace_report", out])


def replay(r, quick, traces):
    runs = [("cuda_fp16", "mlx", ["--strict"])]
    if not quick:
        runs = [("cuda_fp16", backend, mode) for backend in ("mps", "mlx") for mode in (["--strict"], [])]
        runs += [("cuda_fp16", "mlx", ["--quant_bits", bits, *mode]) for bits in "84" for mode in (["--strict"], [])]
        runs += [("cuda_fp16_fastvar", backend, ["--fastvar", *mode])
                 for backend in ("mps", "mlx") for mode in (["--strict"], [])]
    lpips = [] if installed("lpips") else ["--no-lpips"]
    for trace in ("cuda_fp16", "cuda_fp16_fastvar"):
        selected = [run for run in runs if run[0] == trace]
        if selected and not list((traces / trace).glob("*.npz")):
            r.skip(f"replay/{trace}", f"no CUDA traces in {traces / trace}")
            continue
        for _, backend, options in selected:
            mode = "strict" if "--strict" in options else "accumulated"
            mode += "_fastvar" if "--fastvar" in options else ""
            mode += f"_w{options[1]}" if "--quant_bits" in options else ""
            seeds = [run["seed"] for run in json.loads((traces / trace / "manifest.json").read_text())["runs"]]
            out = r.out / "replay" / trace
            r.run(f"replay/{trace}_{backend}_{mode}",
                  ["-m", "eval.teacher_forcing", "--backend", backend, "--ref", traces / trace, "--model_path", HART,
                   "--text_model_path", QWEN, "--out", out, *options, *lpips],
                  out / f"{seeds[-1]:03}_{backend}_{mode}.json")
    if not quick:
        if list((traces / "cuda_fp32").glob("*.npz")):
            done = r.out / "replay/cuda_fp32_mps_strict.json"
            if not r.dry_run:
                done.parent.mkdir(parents=True, exist_ok=True)
            r.run("replay/cuda_fp32_mps_strict",
                  ["-m", "cuda.crosscheck", "--device", "mps", "--ref", traces / "cuda_fp32", "--impl", "upstream",
                   "--precision", "fp32", "--strict", "--out", done], done)
        else:
            r.skip("replay/cuda_fp32", f"no CUDA traces in {traces / 'cuda_fp32'}")


def clip150(r, quick):
    if quick:
        r.skip("clip150", "not part of --quick")
        return
    if not (ROOT / "models/MJHQ-30K/mjhq30k_imgs").exists():
        r.skip("clip150", "needs python scripts/download.py mjhq")
        return
    if not (installed("open_clip") and installed("cleanfid")):
        r.skip("clip150", "needs pip install -e '.[evaluation]'")
        return
    images = ("results/images/torch_mps_fp16", "results/images/torch_mps_fp16_half_fastvar")
    for name, command in (
        ("baseline", ["-m", "eval.generate_torch", "--per_category", "15"]),
        ("fastvar", ["-m", "eval.generate_torch", "--per_category", "15", "--half", "--fastvar"]),
        ("reference", ["-m", "eval.metrics", "ref"]),
        ("score", ["-m", "eval.metrics", "score", *images]),
        ("statistics", ["-m", "eval.stats", "--base", "torch_mps_fp16", "--only", "torch_mps_fp16_half_fastvar",
                        "--out", "quality_stats_fastvar.json"]),
    ):
        if not r.run(f"clip150/{name}", command):
            return


def summarize(out):
    """Print one table with every benchmark run and save it as summary.md."""
    quality = {}
    for path in out.glob("benchmark/quality_*.json"):
        quality.update({Path(run).name: row for run, row in json.loads(path.read_text()).items()})
    lines = ["| Configuration | Latency (s) | Memory (GB) | CLIP | LPIPS vs. the same backend |",
             "|---|---|---|---|---|"]
    for name in CONFIGS:
        path = out / "benchmark" / name / "summary.json"
        if path.exists():
            run, scores = json.loads(path.read_text()), quality.get(name, {})
            lines.append(f"| {name} | {run['mean_warm_latency_s']:.2f} | {run['peak_memory_gb']:.1f} "
                         f"| {scores.get('clip', '–')} | {scores.get('lpips', '–')} |")
    if len(lines) > 2:
        (out / "summary.md").write_text("\n".join(lines) + "\n")
        print("\n" + "\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("steps", nargs="*", metavar="step", help=f"default: all of {', '.join(STEPS)}")
    parser.add_argument("--quick", action="store_true", help="few images and configurations per step")
    parser.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    parser.add_argument("--traces", type=Path, default=ROOT / "results/dumps", help="folder with the CUDA traces")
    args = parser.parse_args()
    unknown = set(args.steps) - set(STEPS)
    if unknown:
        parser.error(f"unknown step {', '.join(sorted(unknown))}; choose from {', '.join(STEPS)}")
    selected = [step for step in STEPS if step in args.steps or not args.steps]
    missing = [path for path in (HART, QWEN) if not (ROOT / path).exists()]
    if missing and selected != ["check"] and not args.dry_run:
        parser.error(f"{' and '.join(missing)} not found; download the models first (see Setup in the README)")

    r = Runner(ROOT / "results/run_all" / ("quick" if args.quick else "full"), args.dry_run)
    for step in selected:
        if step == "check":
            r.run("check", ["scripts/check_report.py"])
        elif step == "replay":
            replay(r, args.quick, args.traces.resolve())
        else:
            {"profile": profile, "benchmark": benchmark, "stages": stages, "swap": swap, "clip150": clip150}[step](
                r, args.quick)
    if args.dry_run:
        return
    summarize(r.out)
    if r.skipped:
        print("\nSkipped: " + "; ".join(r.skipped))
    if r.failed:
        sys.exit("\nFailed: " + ", ".join(r.failed))
    print(f"\nDone. Results: {r.out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
