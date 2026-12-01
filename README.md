# 3.5 Evaluation (branch `3.5-evaluation`)

This branch has the evaluation protocol and tools:
- latency and memory benchmarks;
- MJHQ-30K image quality: FID, KID and CLIP, with paired bootstrap confidence intervals;
- the visual review;
- the diffusion baselines;
- the HART paper's Figure 11–12 prompts;
- the cross-platform results for CUDA, PyTorch MPS and MLX.

It builds on the `mps` branch. The quality tools work on folders of images, so they evaluate any implementation.
Built on [HART](https://github.com/mit-han-lab/hart) (MIT HAN Lab, MIT License, see `LICENSE`).

**Full write-up, with protocol, how to evaluate an implementation, and all results:**
[`docs/3.5_evaluation.md`](docs/3.5_evaluation.md)

## Setup
Use the team environment from the MPS section below (`pip install -e .`, `source .venv/bin/activate`), then:
```bash
pip install -r requirements/eval.txt       # clean-fid, open-clip-torch
python scripts/download.py mjhq            # models/ + MJHQ-30K (prompts and 30k reference images)
python -m eval.metrics ref                 # cache the reference features once
```

## Evaluate an implementation
Write the 150-prompt set as `results/images/<name>/<category>/<id>.png`, with prompts and seeds from
`eval.prompts.quality_set(15)`. For the MPS port:
```bash
python -m eval.generate_torch --per_category 15 --half --fastvar
```
Then score it and compare it with a baseline (paired, on identical prompts):
```bash
python -m eval.metrics score results/images/<name>
python -m eval.stats --base <baseline_name> --out quality_stats_<name>.json --only <name>
```

## Latency and the HART paper prompts
```bash
python -m bench.bench_torch --device mps --autocast fp16 --half --fastvar --runs 4 --warmup 1
python -m paper_figs.generate_mac --variant torch_mps_fp16_half_fastvar
python -m paper_figs.make_figure
```

## Results
- No statistically significant difference was detected between the CUDA, MPS and MLX image distributions (150
  shared prompts, paired KID/CLIP).
- FastVAR passes KID and CLIP on every platform, but shows visible artifacts on 25–65% of prompts, including with
  the official code.
- At 1024² on an M4 Pro, HART with FastVAR is 9.1× faster than Core ML SDXL and 12.6× faster than FLUX.1-schnell.
  This is a speed comparison only; their image quality was not measured.
- In the team environment (SciPy 1.18, transformers 4.50.3), the metrics reproduce our recorded values exactly.

Full tables: `docs/`.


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
