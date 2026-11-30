#!/bin/zsh
# One command from a fresh clone to a working install on Apple Silicon:
#   scripts/setup.sh            # environments + HART/Qwen2 checkpoints + MLX weight conversion
#   scripts/setup.sh --eval     # ... plus MJHQ-30K (evaluation only, ~7 GB)
# Needs uv (https://docs.astral.sh/uv/) and ~15 GB free disk (~22 GB with --eval).
set -euo pipefail
cd "$(dirname "$0")/.."
command -v uv >/dev/null || { echo "install uv first: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }
# Two environments: mlx-lm needs transformers>=5.7, upstream HART pins transformers 4.42.2.
[ -x .venv/bin/python ]     || uv venv --python 3.12 .venv
[ -x .venv-ref/bin/python ] || uv venv --python 3.12 .venv-ref
uv pip install --python .venv/bin/python     -r requirements/mlx.txt
uv pip install --python .venv-ref/bin/python -r requirements/ref.txt
# Upstream HART (only needed for the PyTorch/MPS path and validation), pinned, never modified.
[ -d ../hart ] || git clone https://github.com/mit-han-lab/hart.git ../hart
git -C ../hart checkout -q e28a41fe15025baf3d48ab004f5d3727c88d8fc7
if [ "${1:-}" = "--eval" ]; then .venv/bin/python scripts/download.py mjhq; else .venv/bin/python scripts/download.py; fi
.venv/bin/python -m mlx_hart.convert
echo "ready:  .venv/bin/python -m mlx_hart.cli \"a lighthouse in a giant wave, origami style\" -o out.png"
