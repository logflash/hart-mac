# One time Setup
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

# Generate sample image

```bash
python sample.py \
  --model_path models/hart-0.7b-1024px/llm \
  --text_model_path models/Qwen2-VL-1.5B-Instruct \
  --shield_model_path models/shieldgemma-2b \
  --prompt "[YOUR PROMPT]" \
  --seed 1 \
  --sample_folder_dir samples/ --store_seperately
```

# Test latency
```bash
python latency_profile.py \
  --model_path models/hart-0.7b-1024px/llm \
  --text_model_path models/Qwen2-VL-1.5B-Instruct \
  --batch_size 1 --warmup_iter 2 --profile_iter 5
```

# Demo 
```bash
python app.py \
  --model_path models/hart-0.7b-1024px/llm \
  --text_model_path models/Qwen2-VL-1.5B-Instruct \
  --shield_model_path models/shieldgemma-2b
```

# Comparison w NVIDIA GPUs 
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
## MLX on Apple Silicon

Install the optional dependency in the same environment with `pip install -e '.[mlx]'`.
Add `--backend mlx` to the sample or latency command above. The MLX path uses the
local 1024px HART and Qwen2 checkpoints, including the tokenizer directory next to
`llm`. It converts inference weights in memory during startup. Text encoding,
autoregressive sampling, residual diffusion, and pixel decoding run in MLX.
The sample command uses the same PyTorch ShieldGemma prompt check for both backends.

For a local generation check with the benchmark's built-in prompts:

```bash
python latency_profile.py --backend mlx \
  --model_path models/hart-0.7b-1024px/llm \
  --text_model_path models/Qwen2-VL-1.5B-Instruct \
  --batch_size 1 --warmup_iter 2 --profile_iter 5 \
  --sample_folder_dir samples/mlx
```

The MPS and MLX text encoders compute Qwen’s rotary angles, sine, and cosine in FP32.
To compare their prompt conditioning under mixed precision:

```bash
python eval/compare_qwen_mlx.py --text_model_path models/Qwen2-VL-1.5B-Instruct
```

The check compares position IDs exactly and reports relative L2 error over all
hidden states, valid prompt tokens, and padding separately. Its default 1%
regression threshold applies to these fixtures with the system prompt on and off.

## Teacher-forced replay

Replay a standard HART dump from Nicolas’ CUDA recorder on the Mac. The reference
directory must contain its `manifest.json` and a per-prompt `.npz` for each seed
listed in the manifest. From the repository root, run:

```bash
python -m eval.teacher_forcing --backend mps --strict \
  --ref samples/cuda-reference/gpu10_fp16 \
  --model_path models/hart-0.7b-1024px/llm \
  --text_model_path models/Qwen2-VL-1.5B-Instruct \
  --out samples/teacher-forcing/gpu10_fp16
```

Use `--backend cpu` for PyTorch CPU in FP32 or `--backend mlx` for native MLX.
All three backends compare their own Qwen outputs,
then generate with the recorded text states, token IDs, Gumbel draws, and diffusion
noise. With `--strict`, each scale's latent and next input are measured before
being replaced with the recorded values. Omit `--strict` to carry the computed
values forward. Each run writes a decoded PNG and a JSON report. Decoder-only
PSNR uses the recorded final latent as input.

The MLX backend also replays FastVAR and quantized runs: add `--fastvar` with a CUDA
FastVAR trace, or `--quant_bits 8` with a standard trace.

## Warm latency and peak memory (MLX)

The MLX pipeline has two optional speed-ups, both off by default:

- **FastVAR** (`fastvar=True`): caches each block's attention and FFN outputs at the 36×36 grid,
  then runs only the 50% (48×48) and 25% (64×64) of tokens that deviate most from the grid mean,
  as in the published HART configuration of FastVAR.
- **W8** (`quant_bits=8`): 8-bit weights for the transformer blocks' linear layers (MLX affine
  quantization, groups of 64). The text encoder, diffusion head and decoder stay in float16.

To time fp16, FastVAR and W8 on 16 fixed prompts (`eval/latency_prompts.json`: the 10 HART paper
prompts and 6 MJHQ-30K prompts, with the seeds of the official CUDA runs), run from the repository
root, plugged in, with other apps closed:

```bash
python -m eval.latency_memory
```

Each variant runs in its own process: 2 warm-ups, then 3 timed runs per prompt. The script writes
`results/latency_memory/<chip>_<ram>gb.json` and prints a table. `mlx_peak_gb` is MLX's peak of
live buffers and is comparable across machines. `footprint_peak_gb` is the process footprint, which
also counts MLX's buffer cache and so grows with the machine's RAM. Images go to
`samples/latency_memory/`. Options: `--variants fp16 fastvar w8 fastvar_w8 w4`, `--repeats`,
`--cache_limit_gb`, `--no_images`.
