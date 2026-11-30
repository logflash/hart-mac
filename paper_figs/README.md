# paper_figs: HART paper Figures 11–12 prompts

This folder reproduces the ten text-to-image prompts of HART Figures 11–12 with the official CUDA HART and CUDA HART
+ FastVAR, and with the Mac configurations. All outputs, settings, latency tables, the comparison figure and Mac
instructions are in [`results/paper_figs/README.md`](../results/paper_figs/README.md).

| file | what |
|---|---|
| `prompts.py` | the ten prompts (verbatim, caption-expanded), fixed seeds, paper-panel mapping, column order |
| `generate_cuda.py`, `run_cuda.sh` | official CUDA HART / HART + FastVAR in the benchmark configuration (uses `cuda/common.py` unchanged) |
| `generate_mac.py` | the same prompts and seeds with the existing MPS / MLX configurations, same output layout |
| `extract_paper.py` | the paper's own HART panels from the PDF (reference column) |
| `make_figure.py`, `summarize.py` | side-by-side figure and latency tables over all configuration folders present |
