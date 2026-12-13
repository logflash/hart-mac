#!/bin/bash
# Recreate the three Linux environments of the CUDA track (run from the repo root; needs uv, conda, g++, curl, network).
#   .venv-cuda       official HART runtime: upstream pins (torch 2.3.0+cu121, transformers 4.42.2, numpy 1.26.4) +
#                    the upstream fused kernels (hart_backend) built from an unmodified copy, + flash-attn 2.6.3
#                    (used only by the official FastVAR fork, which requires it; upstream runs block it -> SDPA)
#   .venv-cuda-eval  the Mac metric stack (.venv-ref): torch 2.15.0, clean-fid 0.1.35, open-clip-torch 4.2.2
#   .venv-mlx-cpu    the Mac MLX stack (.venv): mlx 0.32.5 (CPU backend), mlx-lm 0.32.2, transformers 5.24.1
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=$PWD
UPSTREAM=${HART_UPSTREAM:-$( [ -d ../hart ] && echo ../hart || echo ../tinyhart_nvidia/hart )}

# ---------------------------------------------------------------- .venv-cuda
uv venv --python 3.12 .venv-cuda
uv pip install --python .venv-cuda/bin/python --index-url https://download.pytorch.org/whl/cu121 \
  --extra-index-url https://pypi.org/simple "torch==2.3.0" "torchvision==0.18.0"
uv pip install --python .venv-cuda/bin/python "numpy==1.26.4" "transformers==4.42.2" "tokenizers>=0.15.2,<0.20" \
  "sentencepiece==0.2.0" safetensors scipy tqdm psutil "huggingface_hub<0.26" nvidia-ml-py packaging setuptools wheel \
  ninja einops "flash_attn @ https://github.com/Dao-AILab/flash-attention/releases/download/v2.6.3/flash_attn-2.6.3+cu123torch2.3cxx11abiFALSE-cp312-cp312-linux_x86_64.whl"
# xformers==0.0.26.post1 (upstream pin) has no cp312 wheel; HART never calls it at inference (using_xform = False).

# CUDA 12.1 compiler (matches torch's CUDA 12.1): NVIDIA redistributables, sha256-checked against redistrib_12.1.1.json
CH=$PWD/.venv-cuda/cuda-12.1; mkdir -p "$CH" .venv-cuda/cuda-dl
declare -A SHA=(
  [cuda_nvcc-linux-x86_64-12.1.105-archive.tar.xz]=0b85f7eee17788abbd170b0b493c74ce2e9fd5a9604461b99c2c378165e1083b
  [cuda_cudart-linux-x86_64-12.1.105-archive.tar.xz]=6096ec878c8c443258d39c6e9cf2decef127f8aa8da594fdc5a336d047ab6bd9
  [cuda_cccl-linux-x86_64-12.1.109-archive.tar.xz]=b84ef3ec3dc1b4891267be25846f0c3ed7f9fa84154d59eba805402b86991baa)
for f in "${!SHA[@]}"; do
  pkg=${f%%-linux*}
  curl -sfL -o ".venv-cuda/cuda-dl/$f" "https://developer.download.nvidia.com/compute/cuda/redist/$pkg/linux-x86_64/$f"
  echo "${SHA[$f]}  .venv-cuda/cuda-dl/$f" | sha256sum -c -
  tar -xJf ".venv-cuda/cuda-dl/$f" -C "$CH" --strip-components=1
done
rm -rf .venv-cuda/cuda-dl
SP=$PWD/.venv-cuda/lib/python3.12/site-packages/nvidia
for pkg in cublas cusparse cusolver curand cufft nvtx; do for h in "$SP/$pkg/include/"*; do ln -sf "$h" "$CH/include/"; done; done
mkdir -p "$CH/lib64" && cp -an "$CH/lib/." "$CH/lib64/"
# nvcc 12.1 rejects the system g++ 13 / glibc 2.39 headers -> conda-forge GCC 12 (own glibc 2.17 sysroot)
conda create -y -q -p "$PWD/.venv-cuda/gcc12" -c conda-forge --override-channels "gxx_linux-64=12"

# upstream kernels, built from an unmodified copy (TORCH_CUDA_ARCH_LIST must stay unset: upstream setup.py
# indexes a set when it is given; unset, it targets the installed GPU)
B=$(mktemp -d); cp -r "$UPSTREAM/hart/kernels/." "$B"
G=$PWD/.venv-cuda/gcc12/bin
( cd "$B" && env -u TORCH_CUDA_ARCH_LIST CUDA_HOME="$CH" PATH="$CH/bin:$REPO/.venv-cuda/bin:$PATH" \
    CC=$G/x86_64-conda-linux-gnu-gcc CXX=$G/x86_64-conda-linux-gnu-g++ \
    NVCC_PREPEND_FLAGS="-ccbin $G/x86_64-conda-linux-gnu-g++" MAX_JOBS=16 \
    "$REPO/.venv-cuda/bin/python" setup.py bdist_wheel -d "$REPO/.venv-cuda/wheels" )
rm -rf "$B"
uv pip install --python .venv-cuda/bin/python .venv-cuda/wheels/hart_backend-0.1.0-*.whl

# ---------------------------------------------------------------- .venv-cuda-eval
uv venv --python 3.12 .venv-cuda-eval
uv pip install --python .venv-cuda-eval/bin/python "torch==2.15.0" "torchvision==0.29.2" "clean-fid==0.1.35" \
  "open-clip-torch==4.2.2" "scipy<1.16" pillow tqdm "numpy<2.4"   # clean-fid 0.1.35 passes sqrtm(disp=)

# ---------------------------------------------------------------- .venv-mlx-cpu
uv venv --python 3.12 .venv-mlx-cpu
uv pip install --python .venv-mlx-cpu/bin/python "torch==2.15.0" "mlx[cpu]==0.32.5" "mlx-lm==0.32.2" \
  safetensors scipy pillow tqdm psutil
echo "environments ready"
