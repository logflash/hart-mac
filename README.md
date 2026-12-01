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

To compare MLX Qwen conditioning with the pinned PyTorch MPS autocast path:

```bash
python eval/compare_qwen_mlx.py --text_model_path models/Qwen2-VL-1.5B-Instruct
```

The check compares position IDs exactly and reports relative L2 error over all
hidden states, valid prompt tokens, and padding separately. Its default 1%
regression threshold applies to these fixtures with the system prompt on and off.
