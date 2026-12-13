"""Practical GPU matmul peak (MLX) on this machine, for the roofline argument."""
import json
import time

import mlx.core as mx


def peak(dtype, n=8192, iters=20):
    a = mx.random.normal((n, n)).astype(dtype)
    b = mx.random.normal((n, n)).astype(dtype)
    mx.eval(a, b)
    for _ in range(3):
        mx.eval(a @ b)
    t = time.perf_counter()
    for _ in range(iters):
        mx.eval(a @ b)
    dt = (time.perf_counter() - t) / iters
    return 2 * n ** 3 / dt / 1e12


if __name__ == "__main__":
    res = {"fp16_tflops": max(peak(mx.float16, n) for n in (4096, 8192)),
           "fp32_tflops": max(peak(mx.float32, n) for n in (4096, 8192)),
           "bf16_tflops": max(peak(mx.bfloat16, n) for n in (4096, 8192))}
    # memory bandwidth: large copy
    x = mx.random.normal((256 * 1024 * 1024 // 4,))  # 1 GiB fp32
    mx.eval(x)
    for _ in range(3):
        mx.eval(x + 1)
    t = time.perf_counter()
    for _ in range(10):
        mx.eval(x + 1)
    dt = (time.perf_counter() - t) / 10
    res["bandwidth_gbs"] = 2 * x.nbytes / dt / 1e9  # read + write
    json.dump(res, open("results/matmul_peak.json", "w"), indent=1)
    print(res)
