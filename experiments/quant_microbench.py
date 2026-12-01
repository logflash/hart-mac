"""Why weight-only quantization slows HART down: quantized vs fp16 matmul at HART's shapes.

For each HART linear shape (qkv 1536->4608, gate/up 1536->4096, down 4096->1536) and each row count HART
actually uses (2 CFG sequences x tokens of a scale), time fp16 x @ W^T, mx.quantized_matmul (W8 / W4, group 64)
and the one-off cost of mx.dequantize of the weight (the "dequantize just-in-time" alternative).

  .venv/bin/python -m experiments.quant_microbench
"""
import json
import time

import mlx.core as mx

from bench.hart_dims import CTX, PATCH_NUMS

SHAPES = {"qkv": (1536, 4608), "gate/up": (1536, 4096), "down": (4096, 1536)}
ROWS = [2 * CTX] + [2 * p * p for p in PATCH_NUMS[1:]]


def bench(f, iters=30):
    for _ in range(3):
        mx.eval(f())
    t = time.perf_counter()
    for _ in range(iters):
        mx.eval(f())
    return (time.perf_counter() - t) / iters * 1e3


def main():
    out = []
    for name, (k, n) in SHAPES.items():
        w = (mx.random.normal((n, k)) * 0.02).astype(mx.float16)
        q = {b: mx.quantize(w, group_size=64, bits=b) for b in (8, 4)}
        mx.eval(w, *[t for b in q for t in q[b]])
        deq = {b: bench(lambda b=b: mx.dequantize(*q[b], group_size=64, bits=b)) for b in (8, 4)}
        for m in ROWS:
            x = mx.random.normal((m, k)).astype(mx.float16)
            mx.eval(x)
            iters = 30 if m < 2000 else 10
            r = {"layer": name, "rows": m, "fp16_ms": bench(lambda: x @ w.T, iters)}
            for b in (8, 4):
                wq, s, bi = q[b]
                r[f"w{b}_ms"] = bench(lambda: mx.quantized_matmul(x, wq, s, bi, transpose=True, group_size=64, bits=b), iters)
                r[f"dequant_w{b}_ms"] = deq[b]
            out.append(r)
            print(json.dumps({k2: (round(v, 4) if isinstance(v, float) else v) for k2, v in r.items()}), flush=True)
    json.dump(out, open("results/v2/quant_microbench.json", "w"), indent=1)


if __name__ == "__main__":
    main()
