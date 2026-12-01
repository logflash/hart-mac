# 3.1 Reference implementation (branch `3.1-reference-implementation`)

This branch provides the ground truth for validating the HART ports. The official HART (and official FastVAR) code
on an NVIDIA GPU records every intermediate tensor, and an implementation is replayed against them under strict
teacher forcing. It builds on the `mps` branch, so the same tools validate the team's MPS port. Built on
[HART](https://github.com/mit-han-lab/hart) (MIT HAN Lab, MIT License, see `LICENSE`).

**Full write-up, with method, dump format and results:** [`docs/3.1_reference_implementation.md`](docs/3.1_reference_implementation.md)

## Setup
Use the team environment from the MPS section below (`pip install -e .`, `source .venv/bin/activate`), then:
```bash
python scripts/download.py                 # pinned HART + Qwen2 checkpoints -> models/
```

## Validate against the official CUDA references
The CUDA dumps (`results/dumps/cuda_*`, about 9 GB) are not committed. To regenerate them on Linux with an NVIDIA GPU:
```bash
git clone https://github.com/csguoh/FastVAR.git baselines/FastVAR && git -C baselines/FastVAR checkout de2b489
cuda/setup_env.sh
cuda/run_dumps.sh
```
Copy them to the Mac, then run the teacher-forced cross-checks of the MPS port:
```bash
python -m cuda.crosscheck --device mps --ref results/dumps/cuda_fp32 --impl upstream --precision fp32 --strict
python -m cuda.crosscheck --device mps --ref results/dumps/cuda_fp16 --impl upstream --precision fp16 --strict
python -m cuda.crosscheck --device mps --ref results/dumps/cuda_fp16_fastvar --impl macfastvar --precision fp16 --strict
python -m cuda.summarize_mac
```
A local CPU reference without an NVIDIA GPU: `python reference/dump_reference.py --device cpu --n 4`.

## Results
- The MPS port reproduces official CUDA fp32 to rounding (KL ≤ 2×10⁻⁸, image ≥ 80 dB), and stays within the official
  fp16 error budget.
- In the team environment, the MPS port of this branch gives exactly the same errors as our independent runtime-shim
  port.
- Upstream's fp32 guards for RoPE and the quantizer do nothing on MPS. Both MPS ports fix this.

Details: `docs/` and `results/cuda/APPLE_VALIDATION.md`.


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
