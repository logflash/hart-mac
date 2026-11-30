"""Why upstream on MPS with fp16 autocast exceeds the official CUDA fp16 budget (results/cuda/APPLE_VALIDATION.md):
precision of single fp16 ops on MPS vs fp64, at HART's shapes. Prints relative error per op / implementation.
  .venv-ref/bin/python experiments/mps_fp16_ops.py      (writes results/v3/mps_fp16_ops.json)"""
import json, os
import torch
import torch.nn.functional as F

torch.manual_seed(0)
dev = torch.device("mps")
rel = lambda a, b: float((a.float().cpu().double() - b).norm() / b.norm())
out = {}
H, D = 12, 128  # HART 0.7B: 1536 = 12 heads x 128
for Lq, Lk in [(16, 330), (256, 1200), (1296, 4700), (4096, 9750)]:
    q = torch.randn(2, H, Lq, D) * 2.0
    k = torch.randn(2, H, Lk, D) * 2.0
    v = torch.randn(2, H, Lk, D)
    ref = F.scaled_dot_product_attention(q.double(), k.double(), v.double())
    r = {}
    qh, kh, vh = (t.to(dev, torch.float16) for t in (q, k, v))
    r["mps_sdpa_fp16"] = rel(F.scaled_dot_product_attention(qh, kh, vh), ref)
    with torch.autocast("mps", dtype=torch.float16):
        r["mps_sdpa_autocast"] = rel(F.scaled_dot_product_attention(*(t.to(dev) for t in (q, k, v))), ref)
    s = (qh @ kh.transpose(-1, -2)).float() / D ** 0.5
    r["mps_manual_fp16_qk_fp32_softmax"] = rel((s.softmax(-1).half() @ vh), ref)
    r["cpu_sdpa_fp16"] = rel(F.scaled_dot_product_attention(q.half(), k.half(), v.half()), ref)
    r["mps_sdpa_fp32"] = rel(F.scaled_dot_product_attention(*(t.to(dev) for t in (q, k, v))), ref)
    try:
        import mlx.core as mx, numpy as np
        m = [mx.array(t.numpy()).astype(mx.float16) for t in (q, k, v)]
        o = mx.fast.scaled_dot_product_attention(*m, scale=D ** -0.5)
        r["mlx_sdpa_fp16"] = rel(torch.from_numpy(np.array(o.astype(mx.float32))), ref)
    except ImportError:
        pass
    out[f"sdpa_Lq{Lq}_Lk{Lk}"] = r
    print(f"sdpa Lq={Lq} Lk={Lk}", {k_: f"{v_:.1e}" for k_, v_ in r.items()}, flush=True)
for M, K, N in [(2 * 4096, 1536, 1536), (2 * 4096, 1536, 6144), (2 * 4096, 6144, 1536)]:
    a, b = torch.randn(M, K), torch.randn(K, N) / K ** 0.5
    ref = a.double() @ b.double()
    r = {"mps_mm_fp16": rel(a.to(dev).half() @ b.to(dev).half(), ref),
         "cpu_mm_fp16": rel(a.half() @ b.half(), ref)}
    out[f"mm_{M}x{K}x{N}"] = r
    print(f"mm {M}x{K}x{N}", {k_: f"{v_:.1e}" for k_, v_ in r.items()}, flush=True)
os.makedirs("results/v3", exist_ok=True)
json.dump({"torch": torch.__version__, "ops": out}, open("results/v3/mps_fp16_ops.json", "w"), indent=1)
