"""Shared helpers for the CUDA (NVIDIA) reference track.

Implementations (`impl`), all loading the same pinned checkpoint (EMA weights) as the Mac track:
  upstream    mit-han-lab/hart @ e28a41f, unmodified, with its compiled CUDA kernels (hart_backend)
  fastvar     the official FastVAR HART fork (csguoh/FastVAR @ de2b489, baselines/FastVAR/HART), same kernels
  macfastvar  upstream + reference/mps_opts FastVAR patch (the Mac re-implementation) -- cross-checks only

Precisions (`precision`):
  fp32        fp32 weights, no autocast, TF32 disabled (strict IEEE fp32 reference)
  fp16        fp32 weights + torch.autocast("cuda", float16)        == upstream sample.py
  fp16_half   fp16 weights + torch.autocast("cuda", float16)        == Mac bench_torch.py --half (fits in 8 GB)

Sampling settings are fixed to upstream sample.py / the Mac track: cfg 4.5, more_smooth, top-k 600/300 (upstream
internal), top-p 0, 8 diffusion steps (checkpoint config), 300-token context with the LLM system prompt, seed =
prompt index (torch + numpy global RNGs and the model's sampling generator).
"""
import contextlib
import hashlib
import json
import os
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
CKPT = ROOT / "models"
RESULTS = ROOT / "results" / "cuda"
FASTVAR_DIR = ROOT / "baselines" / "FastVAR" / "HART"
PINS = {"upstream": "e28a41f", "fastvar": "de2b489"}
CFG, MORE_SMOOTH, CTX_LEN = 4.5, True, 300
IMPLS = ("upstream", "fastvar", "macfastvar")
PRECISIONS = ("fp32", "fp16", "fp16_half")

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def upstream_dir() -> Path:
    """Upstream HART: $HART_UPSTREAM, else this repository (hart-mac: upstream at the repo root), else ../hart."""
    for c in (os.environ.get("HART_UPSTREAM"), ROOT, ROOT.parent / "hart", ROOT.parent / "tinyhart_nvidia" / "hart"):
        if c and (Path(c) / "hart" / "modules").is_dir():
            return Path(c).resolve()
    raise FileNotFoundError("upstream HART checkout not found; set HART_UPSTREAM")


def impl_dir(impl: str) -> Path:
    return FASTVAR_DIR.resolve() if impl == "fastvar" else upstream_dir()


# ----------------------------------------------------------------------------- environment
def use_managed_memory():
    """Route every CUDA allocation through cudaMallocManaged (see managed_alloc.cpp). Must run before CUDA is used."""
    import nvidia.cuda_runtime
    libdir = Path(nvidia.cuda_runtime.__path__[0]) / "lib"
    src = Path(__file__).with_name("managed_alloc.cpp")
    so = ROOT / "cuda" / "build" / "managed_alloc.so"
    if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
        so.parent.mkdir(exist_ok=True)
        subprocess.run(["g++", "-O2", "-shared", "-fPIC", str(src), "-o", str(so), f"-L{libdir}",
                        "-l:libcudart.so.12", f"-Wl,-rpath,{libdir}"], check=True)
    alloc = torch.cuda.memory.CUDAPluggableAllocator(str(so), "managed_malloc", "managed_free")
    torch.cuda.memory.change_current_allocator(alloc)


# Attention backend. Official HART's install (README: `pip install -e .` + kernels) has no flash-attn, so its
# LlamaAttention runs PyTorch SDPA. The official FastVAR fork only runs with flash-attn (fp16/bf16): its SDPA branch
# has a reshape bug (see fix_fastvar_sdpa_reshape), so flash-attn is its default. "sdpa" blocks the flash_attn import
# (the only thing HART takes from flash-attn is flash_attn_func; LlamaMLP never uses the fused MLP).
DEFAULT_ATTN = {"upstream": "sdpa", "macfastvar": "sdpa", "fastvar": "flash"}
PATCHES = []  # in-memory patches applied to official code in this process (recorded in every manifest)


def fix_fastvar_sdpa_reshape():
    """Official FastVAR fork bug: in FastVARLlamaAttention.forward's non-flash branch, q is (B, H, L, D) but the
    output is reshaped with q.shape[1] (= H) instead of the token count -> RuntimeError on every call that flash-attn
    does not handle (all fp32 calls; everything if flash-attn is absent). One-token fix (q.shape[1] -> q.shape[2]),
    applied in memory only (no file is edited), and only in runs that take that branch."""
    import inspect
    import re
    import textwrap
    import hart.modules.networks.fastvar_basic as fb
    cls = fb.FastVARLlamaAttention
    src = textwrap.dedent(inspect.getsource(cls.forward))
    new, n = re.subn(r"\.transpose\(1, 2\)(\s*)\.reshape\(B, q\.shape\[1\], C\)", r".transpose(1, 2)\1.reshape(B, q.shape[2], C)", src)
    assert n == 1, "unexpected FastVAR source"
    ns = {}
    exec(compile(new, inspect.getsourcefile(cls), "exec"), fb.__dict__, ns)
    cls.forward = ns["forward"]
    PATCHES.append("fastvar_basic.FastVARLlamaAttention.forward: SDPA-branch output reshape q.shape[1] -> q.shape[2]")


def setup(impl="upstream", device="cuda", attn=None, precision=None):
    """Put the chosen HART implementation on sys.path. On CUDA the real compiled kernels are required; on cpu/mps
    the Mac runtime shim (reference/upstream_shim.py) is installed instead (upstream / macfastvar only)."""
    assert impl in IMPLS, impl
    attn = attn or DEFAULT_ATTN[impl]
    if attn == "sdpa":
        sys.modules["flash_attn"] = None  # import flash_attn -> ImportError -> upstream falls back to SDPA
    else:
        import flash_attn  # noqa: F401  (must be importable)
    path = impl_dir(impl)
    sys.path.insert(0, str(path))
    if device == "cuda":
        import hart_backend.fused_kernels as fk
        assert str(getattr(fk, "__file__", "")).endswith(".so"), "hart_backend is not the compiled CUDA extension"
    else:
        assert impl != "fastvar", "the official FastVAR fork is CUDA-only here"
        from reference import upstream_shim
        upstream_shim.install(device)
        sys.path.insert(0, str(path))
    import hart  # a namespace package: every portion must come from the chosen implementation
    portions = [Path(p).resolve() for p in hart.__path__]
    assert portions and all(p.is_relative_to(path) for p in portions), (portions, path)
    if impl == "fastvar" and (precision == "fp32" or attn == "sdpa"):
        fix_fastvar_sdpa_reshape()
    torch.set_grad_enabled(False)
    return torch.device(device)


def run_config(impl, precision, attn=None):
    """What exactly ran (stored with every dump / benchmark / cross-check record)."""
    return {"impl": impl, "impl_dir": str(impl_dir(impl)), "precision": precision,
            "weights": str(weight_dtype(precision)), "autocast_fp16": precision != "fp32",
            "attention": attn or DEFAULT_ATTN[impl], "patches": list(PATCHES), "cfg": CFG, "more_smooth": MORE_SMOOTH,
            "top_k": "600 (si < 7) / 300 (upstream internal)", "top_p": 0.0, "diffusion_steps": 8,
            "context_tokens": CTX_LEN, "system_prompt": True, "resolution": 1024, "batch": 1}


def set_math_flags(precision):
    """fp32: strict IEEE fp32 (torch's default would run cuDNN convolutions -- the VAE decoder -- in TF32)."""
    strict = precision == "fp32"
    torch.backends.cuda.matmul.allow_tf32 = not strict and torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = not strict
    return math_flags()


def math_flags():
    return {"matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "sdpa_flash": torch.backends.cuda.flash_sdp_enabled(),
            "sdpa_mem_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
            "sdpa_math": torch.backends.cuda.math_sdp_enabled()}


def weight_dtype(precision):
    return torch.float16 if precision == "fp16_half" else torch.float32


def autocast(precision, device="cuda"):
    if precision == "fp32":
        return contextlib.nullcontext()
    return torch.autocast(torch.device(device).type, dtype=torch.float16, enabled=True, cache_enabled=True)


# ----------------------------------------------------------------------------- models (as reference/dump_reference.py)
def load_text(precision, device="cuda"):
    from transformers import AutoModel, AutoTokenizer
    path = CKPT / "Qwen2-VL-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(str(path))
    text = AutoModel.from_pretrained(str(path)).eval()  # fp32, as upstream sample.py
    if weight_dtype(precision) == torch.float16:
        text.half()
    return tok, text.to(device)


def load_hart(precision, device="cuda", impl="upstream"):
    """HARTForT2I from the pinned config + EMA weights (strict), exactly as the Mac reference loader."""
    from transformers import AutoConfig
    import hart.modules.models.transformer  # noqa: F401  (registers the AutoConfig)
    from hart.modules.models.transformer.hart_transformer_t2i import HARTForT2I

    llm = CKPT / "hart-0.7b-1024px" / "llm"
    cfg = AutoConfig.from_pretrained(str(llm))
    cfg._name_or_path = str(llm)  # vae_path is derived from this
    model = HARTForT2I(cfg)
    sd = torch.load(llm / "ema_model.bin", map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=True)
    del sd
    model.eval()
    if weight_dtype(precision) == torch.float16:
        model.half()
    model = model.to(device)
    if impl == "macfastvar":
        from reference import mps_opts
        mps_opts.install(model, fastvar=True)
    return model


class OffloadedModule:
    """Text-encoder offload for an 8 GB GPU: the weights live in pinned host memory and are copied to the GPU only
    inside `with offloaded as m:` (one prompt encoding); on exit the GPU copies are dropped (pointer swap back to the
    host master, no device-to-host copy), so HART's KV cache can use that memory. Numerics are unchanged."""

    def __init__(self, module, device="cuda"):
        self.module, self.device = module.to("cpu"), device
        self.items = [t for _, t in module.named_parameters()] + [t for _, t in module.named_buffers()]
        self.host = [t.data.pin_memory() for t in self.items]
        for t, h in zip(self.items, self.host):
            t.data = h

    def __enter__(self):
        for t, h in zip(self.items, self.host):
            t.data = h.to(self.device, non_blocking=True)
        return self.module

    def __exit__(self, *a):
        for t, h in zip(self.items, self.host):
            t.data = h


def generate(model, ctx, seed, precision, device="cuda"):
    """One upstream generation from encoded prompt tensors (tokens, mask, pos, states)."""
    _, mask, pos, states = ctx
    with torch.inference_mode(), autocast(precision, device):
        return model.autoregressive_infer_cfg(B=1, label_B=states, cfg=CFG, g_seed=seed, more_smooth=MORE_SMOOTH,
                                              context_position_ids=pos, context_mask=mask)


def encode(text, tok, prompt, precision, device="cuda"):
    from hart.utils import encode_prompts, llm_system_prompt
    with torch.inference_mode(), autocast(precision, device):
        return encode_prompts([prompt], text, tok, CTX_LEN, llm_system_prompt, True)


# ----------------------------------------------------------------------------- machine / software capture
def _sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:  # noqa
        return f"ERR {e}"


def _git(path):
    path = Path(path)
    head = _sh(f"git -C '{path}' rev-parse HEAD")
    # core.fileMode=false: the checkouts were copied from a Mac with every file marked executable; only content counts
    dirty = _sh(f"git -C '{path}' -c core.fileMode=false status --porcelain --untracked-files=no")
    return {"path": str(path), "commit": head, "modified": bool(dirty)}


def gpu_state():
    q = _sh("nvidia-smi --query-gpu=pstate,temperature.gpu,clocks.sm,clocks.mem,power.draw,"
            "clocks_throttle_reasons.active --format=csv,noheader")
    return q


def machine():
    smi = _sh("nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap,clocks.max.sm,clocks.max.mem,"
              "power.limit,pcie.link.gen.max,pcie.link.width.max,vbios_version --format=csv,noheader")
    head = _sh("nvidia-smi | head -4")
    cuda_driver = head.split("CUDA Version:")[-1].split("|")[0].strip() if "CUDA Version" in head else None
    ac = _sh("cat /sys/class/power_supply/AC*/online /sys/class/power_supply/ACAD/online 2>/dev/null | head -1")
    from importlib import metadata  # installed versions (flash_attn may be import-blocked on purpose, see setup())
    pkgs = {}
    for m in ("torch", "torchvision", "transformers", "tokenizers", "numpy", "safetensors", "xformers", "flash_attn",
              "hart_backend", "nvidia-ml-py"):
        try:
            pkgs[m] = metadata.version(m)
        except metadata.PackageNotFoundError:
            pkgs[m] = None
    build = ROOT / ".venv-cuda" / "wheels" / "BUILD_INFO.json"
    info = {
        "gpu": smi, "gpu_state": gpu_state(), "cuda_driver_api": cuda_driver,
        "torch_cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "device_capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
        "device_total_gb": torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else None,
        "cpu": _sh("lscpu | grep 'Model name' | cut -d: -f2").strip(),
        "ram_gb": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1),
        "os": _sh(". /etc/os-release && echo $PRETTY_NAME"), "kernel": platform.release(),
        "python": platform.python_version(), "packages": pkgs,
        "hart_backend_build": json.loads(build.read_text()) if build.exists() else None,
        "ac_power": ac, "math": math_flags() if torch.cuda.is_available() else None,
        "alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        "upstream": _git(upstream_dir()), "fastvar": _git(ROOT / "baselines" / "FastVAR"),
    }
    return info


def checkpoint_hashes():
    """SHA-256 of the weight files (cached by path, size and mtime)."""
    files = [CKPT / "hart-0.7b-1024px" / "llm" / "ema_model.bin", CKPT / "hart-0.7b-1024px" / "llm" / "config.json",
             CKPT / "hart-0.7b-1024px" / "tokenizer" / "pytorch_model.bin",
             *sorted((CKPT / "Qwen2-VL-1.5B-Instruct").glob("model-*.safetensors"))]
    cache_p = RESULTS / "checksums.json"
    cache = json.loads(cache_p.read_text()) if cache_p.exists() else {}
    out = {}
    for f in files:
        rel = str(f.relative_to(ROOT))
        st = f.stat()
        key = f"{st.st_size}:{int(st.st_mtime)}"
        if cache.get(rel, {}).get("key") != key:
            h = hashlib.sha256()
            with open(f, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 24), b""):
                    h.update(chunk)
            cache[rel] = {"key": key, "sha256": h.hexdigest(), "bytes": st.st_size}
        out[rel] = cache[rel]["sha256"]
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    cache_p.write_text(json.dumps(cache, indent=1))
    return out


# ----------------------------------------------------------------------------- GPU memory
class GPUMemSampler:
    """Peak device memory of this process as the driver sees it (NVML; includes the CUDA context and library
    workspaces -- the analogue of the Mac 'physical footprint'), sampled every `period` s."""

    def __init__(self, period=0.01):
        import pynvml
        pynvml.nvmlInit()
        self.nv = pynvml
        self.h = pynvml.nvmlDeviceGetHandleByIndex(torch.cuda.current_device() if torch.cuda.is_initialized() else 0)
        self.period, self.peak, self._stop = period, 0, threading.Event()

    def used(self):
        try:
            for p in self.nv.nvmlDeviceGetComputeRunningProcesses(self.h):
                if p.pid == os.getpid() and p.usedGpuMemory is not None:
                    return p.usedGpuMemory
        except self.nv.NVMLError:
            pass
        return 0

    def __enter__(self):
        self._stop.clear()
        self.peak = self.used()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self.used())
            time.sleep(self.period)

    def __exit__(self, *a):
        self._stop.set()
        self._t.join()
        self.peak = max(self.peak, self.used())


def summarize(xs):
    """Identical to bench/common.py summarize (that module loads macOS libproc at import)."""
    import statistics
    xs = sorted(xs)
    q = lambda p: xs[min(len(xs) - 1, max(0, int(round(p * (len(xs) - 1)))))]
    return {"median": statistics.median(xs), "p10": q(0.1), "p90": q(0.9), "n": len(xs)}


def variant_name(impl, precision, attn=None):
    """cuda_<precision>[_fastvar|_macfastvar][_<attn> if not the implementation's default backend]."""
    attn = attn or DEFAULT_ATTN[impl]
    name = f"cuda_{precision}" + {"upstream": "", "fastvar": "_fastvar", "macfastvar": "_macfastvar"}[impl]
    return name + (f"_{attn}" if attn != DEFAULT_ATTN[impl] else "")
