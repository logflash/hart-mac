"""Does mx.fast.scaled_dot_product_attention materialize the score matrix at HART's final scale?"""
import json
import time

import mlx.core as mx

res = []
for dt in (mx.float16, mx.float32):
    for chunk in (None, 1024):
        q = mx.random.normal((2, 24, 4096, 64)).astype(dt)
        k = mx.random.normal((2, 24, 9750, 64)).astype(dt)
        v = mx.random.normal((2, 24, 9750, 64)).astype(dt)
        mx.eval(q, k, v)
        f = lambda: (mx.fast.scaled_dot_product_attention(q, k, v, scale=1 / 32) if chunk is None else
                     mx.concatenate([mx.fast.scaled_dot_product_attention(q[:, :, i:i + chunk], k, v, scale=1 / 32)
                                     for i in range(0, 4096, chunk)], axis=2))
        mx.eval(f())
        mx.clear_cache()
        base = mx.get_active_memory()
        mx.reset_peak_memory()
        t = time.perf_counter()
        for _ in range(5):
            mx.eval(f())
        dt_s = (time.perf_counter() - t) / 5
        r = {"dtype": str(dt), "q_chunk": chunk, "extra_peak_gb": (mx.get_peak_memory() - base) / 1e9,
             "ms": 1000 * dt_s, "scores_if_materialized_gb": 2 * 24 * 4096 * 9750 * (2 if dt == mx.float16 else 4) / 1e9}
        print(json.dumps(r))
        res.append(r)
json.dump(res, open("results/sdpa_mem.json", "w"), indent=1)
