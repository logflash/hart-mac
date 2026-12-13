# Apple-GPU validation against the official CUDA references (strict teacher forcing)

Worst case over the 4 reference prompts unless noted. `logit rel 0–11` = sampling calls before FastVAR's pruned scales; `12–13` = the 48×48 and 64×64 scales. Budget rows = the NVIDIA-side strict difference between two correct runs (see results/cuda/SUMMARY.md).

| check | reference | n | text_cos | logit_rel_0_11 | logit_rel_12_13 | kl_max | top1_min | fhat_rel_max | decoder_psnr_min | image_psnr_min | image_psnr_median |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MLX fp32 | cuda_fp32 | 4 | 1.000 | 5.1e-5 | 7.2e-5 | 1.9e-8 | 0.999 | 3.3e-4 | 117.258 | 81.236 | 90.801 |
| ↳ budget: official CUDA vs. upstream on Mac CPU, fp32 | | 4 | -- | 5.1e-5 | 7.0e-5 | 2.3e-8 | 0.998 | 4.1e-4 | 123.882 | 82.116 | 89.276 |
| MLX fp16 | cuda_fp16 | 4 | 0.954 | 0.033 | 0.039 | 4.7e-3 | 0.875 | 0.130 | 56.827 | 37.451 | 43.151 |
| ↳ budget: official fp16 autocast vs. official fp32 | | 4 | -- | 0.033 | 0.039 | 4.9e-3 | 0.875 | 0.122 | 70.913 | 36.854 | 41.721 |
| MLX fp32 + FastVAR | cuda_fp32_fastvar | 4 | 1.000 | 5.1e-5 | 5.0e-5 | 8.6e-9 | 1.000 | 0.013 | 116.707 | 87.780 | 89.257 |
| ↳ budget: Mac FastVAR vs. official FastVAR, same GPU, fp32 | | 4 | -- | 3.5e-5 | 7.8e-3 | 1.8e-4 | 0.996 | 1.6e-4 | 200.000 | 52.665 | 92.123 |
| MLX fp16 + FastVAR | cuda_fp16_fastvar | 4 | 0.954 | 0.033 | 0.928 | 2.608 | 0.253 | 0.441 | 56.354 | 23.792 | 24.788 |
| ↳ budget: official FastVAR fp16 vs. fp32 | | 4 | -- | 0.033 | 0.332 | 0.302 | 0.707 | 0.256 | 70.354 | 29.786 | 33.660 |
| MPS fp32 | cuda_fp32 | 4 | 1.000 | 5.2e-5 | 7.2e-5 | 1.9e-8 | 0.999 | 3.6e-4 | 129.068 | 80.575 | 90.905 |
| ↳ budget: official CUDA vs. upstream on Mac CPU, fp32 | | 4 | -- | 5.1e-5 | 7.0e-5 | 2.3e-8 | 0.998 | 4.1e-4 | 123.882 | 82.116 | 89.276 |
| MPS fp16 | cuda_fp16 | 4 | 1.000 | 0.031 | 0.036 | 3.9e-3 | 0.875 | 0.124 | 69.979 | 38.536 | 43.869 |
| ↳ budget: official fp16 autocast vs. official fp32 | | 4 | -- | 0.033 | 0.039 | 4.9e-3 | 0.875 | 0.122 | 70.913 | 36.854 | 41.721 |
| MPS fp32 + FastVAR | cuda_fp32_fastvar | 4 | 1.000 | 5.2e-5 | 5.0e-5 | 9.0e-9 | 0.996 | 0.013 | 128.047 | 86.691 | 88.660 |
| ↳ budget: Mac FastVAR vs. official FastVAR, same GPU, fp32 | | 4 | -- | 3.5e-5 | 7.8e-3 | 1.8e-4 | 0.996 | 1.6e-4 | 200.000 | 52.665 | 92.123 |
| MPS fp16 + FastVAR | cuda_fp16_fastvar | 4 | 1.000 | 0.031 | 0.247 | 0.089 | 0.808 | 0.198 | 69.414 | 32.565 | 33.915 |
| ↳ budget: official FastVAR fp16 vs. fp32 | | 4 | -- | 0.033 | 0.332 | 0.302 | 0.707 | 0.256 | 70.354 | 29.786 | 33.660 |
