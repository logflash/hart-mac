# 3.4 Optimization (branch `3.4-optimization`)

This branch has the optimizations for the MPS port, as runtime patches (`reference/mps_opts.py`: FastVAR, int8
weights, fp16 diffusion guard), plus the profiling tools and all benchmark results. It builds on the `mps` branch.
Built on [HART](https://github.com/mit-han-lab/hart) (MIT HAN Lab, MIT License, see `LICENSE`).

**Full write-up, with profiling, every optimization's speed, memory and quality, and what failed and why:**
[`docs/3.4_optimization.md`](docs/3.4_optimization.md)

## Setup
Use the team environment from the MPS section below (`pip install -e .`, `source .venv/bin/activate`), then:
```bash
python scripts/download.py                 # pinned HART + Qwen2 checkpoints -> models/
```

## Generate with the optimizations
```bash
python -m reference.generate "a melting apple" --seed 8 -o apple.png                   # baseline
python -m reference.generate "a melting apple" --half --fastvar --seed 8 -o apple_fast.png
```
From Python:
```python
from reference import mps_opts
mps_opts.install(model, fastvar=True, w8=False)    # the fp16 diffusion guard is on by default
```

## Benchmark and profile
```bash
python -m bench.bench_torch --device mps --autocast fp16 --half --fastvar --runs 4 --warmup 1
python -m bench.macs                       # analytic MACs per stage and scale
python scripts/roofline.py                 # needs mlx + matplotlib -> docs/figures/roofline.jpg
```

## Results (M4 Pro, 1024², batch 1)
| MPS configuration | Latency | Footprint |
|---|---|---|
| fp32 weights + fp16 autocast | 9.84 s | 22.1 GB |
| **fp16 weights + FastVAR** | **6.58 s (1.50×)** | 18.2 GB |
| fp16 weights + W8 | 9.86 s | 17.6 GB |

- FastVAR is the only large speed lever: 1.50× MPS, 1.66× MLX, 1.35× official CUDA.
- FastVAR shows no significant KID/CLIP loss, but produces visible blocky texture in smooth regions on many prompts.
- HART is compute-bound on Apple Silicon (about 85% of the measured matmul peak), so weight-only quantization saves
  memory but not time.
- Tested on this branch's MPS port: FastVAR gives the same validation errors as on our own port, and FastVAR + W8 runs
  at 6.81 s.

Details and MLX numbers: `docs/`.


---

## MPS port (from the `mps` branch)

The instructions below are the `mps` branch's README. The Gradio demo section was removed, together with
`app.py`, in this branch.

### One time Setup
Make sure your Hugging Face account has access to `google/shieldgemma-2b` 
For setting up the repo/venv
```bash
git clone https://github.com/logflash/hart-mac.git --> switch to mps branch 
cd hart-mac
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
```
### Every time you want to run the code, you need to activate the virtual environment first. 
For downloading models
```bash
hf auth login
hf download mit-han-lab/hart-0.7b-1024px --local-dir models/hart-0.7b-1024px
hf download mit-han-lab/Qwen2-VL-1.5B-Instruct --local-dir models/Qwen2-VL-1.5B-Instruct
hf download google/shieldgemma-2b --local-dir models/shieldgemma-2b
```

### Generate sample image

```bash
python sample.py \
  --model_path models/hart-0.7b-1024px/llm \
  --text_model_path models/Qwen2-VL-1.5B-Instruct \
  --shield_model_path models/shieldgemma-2b \
  --prompt "[YOUR PROMPT]" \
  --seed 1 \
  --sample_folder_dir samples/ --store_seperately
```

### Test latency
```bash
python latency_profile.py \
  --model_path models/hart-0.7b-1024px/llm \
  --text_model_path models/Qwen2-VL-1.5B-Instruct \
  --batch_size 1 --warmup_iter 2 --profile_iter 5
```

### Comparison w NVIDIA GPUs 
On an NVIDIA GPU, in the original HART repo:
```bash
    python <path>/eval/compare_kernels_cuda_mps.py --mode reference --out hart_kernels_cuda.pt
    python <path>/eval/compare_cuda_mps.py --mode record --out hart_cuda_reference.pt \
      --model_path <...>/hart-0.7b-1024px/llm --text_model_path <...>/Qwen2-VL-1.5B-Instruct
```
On the Mac, in this repo:
```bash
    python eval/compare_kernels_cuda_mps.py --mode compare --ref hart_kernels_cuda.pt
    python eval/compare_cuda_mps.py --mode replay --ref hart_cuda_reference.pt \
      --model_path models/hart-0.7b-1024px/llm --text_model_path models/Qwen2-VL-1.5B-Instruct
```
