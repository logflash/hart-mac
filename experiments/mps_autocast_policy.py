"""Which ops run in fp16 under torch.autocast on MPS (vs. CUDA autocast's documented fp32 list)."""
import torch, torch.nn.functional as F
dev = torch.device("mps")
x16 = torch.randn(4, 64, device=dev, dtype=torch.float16)
x32 = torch.randn(4, 64, device=dev)
w = torch.randn(64, 64, device=dev)
ops = {"linear(fp32 in)": lambda: F.linear(x32, w), "matmul(fp32 in)": lambda: x32 @ w,
       "normalize(fp16)": lambda: F.normalize(x16, dim=-1), "norm(fp16)": lambda: x16.norm(dim=-1),
       "softmax(fp16)": lambda: x16.softmax(-1), "log_softmax(fp16)": lambda: x16.log_softmax(-1),
       "layer_norm(fp16)": lambda: F.layer_norm(x16, (64,)), "exp(fp16)": lambda: x16.exp(),
       "pow(fp16)": lambda: x16.pow(2), "sum(fp16)": lambda: x16.sum(-1), "rsqrt(fp16)": lambda: x16.abs().rsqrt(),
       "sdpa(fp32 in)": lambda: F.scaled_dot_product_attention(x32[None, None], x32[None, None], x32[None, None])}
print("torch", torch.__version__)
with torch.autocast("mps", dtype=torch.float16):
    for k, f in ops.items():
        print(f"{k:20s} -> {f().dtype}")
