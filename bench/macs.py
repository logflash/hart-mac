"""Analytic multiply-accumulate (MAC) and weight-traffic model of one HART 1024px generation (batch 1,
CFG on, so the transformer runs on 2 sequences). Used to turn stage latencies into achieved TFLOPS
and to decide whether a stage is compute- or bandwidth-bound."""
from bench.hart_dims import C, CTX, DEPTH, PATCH_NUMS, V

FFN = 4096
LIN_PER_TOKEN = C * 3 * C + C * C + 3 * C * FFN  # qkv, proj, gate/up/down
HEAD_PER_TOKEN = C * V + C * 2 * C              # head + head AdaLN (per token; AdaLN is per sequence, negligible)


def transformer_scale_macs(si, n_ctx=CTX, fastvar_keep=1.0):
    """MACs of one scale's transformer pass (both CFG sequences), incl. the head."""
    l = n_ctx if si == 0 else PATCH_NUMS[si] ** 2
    kv = n_ctx + sum(p * p for p in PATCH_NUMS[1:si + 1]) if si > 0 else n_ctx
    q = int(l * fastvar_keep)
    lin = 2 * q * LIN_PER_TOKEN * DEPTH
    attn = 2 * q * 2 * kv * C * DEPTH          # QK^T and AV over all heads
    head = 2 * l * HEAD_PER_TOKEN
    return lin + attn + head


def diffusion_macs(steps=8, tokens=4096, width=1024, blocks=6):
    rows = 2 * tokens
    per_row = 32 * width + blocks * (2 * width * width + width * 3 * width) + width * 2 * width + width * 64
    per_row_time = 256 * width + width * width
    cond = rows * C * width  # cond_embed, once
    return steps * rows * (per_row + per_row_time) + cond


def vae_macs():
    """Conv decoder (ch=160, mult 1,1,2,2,4; 3 resnet blocks per level, attn at 64x64)."""
    import math
    tot, res, ch = 0, 64, 640
    conv = lambda h, cin, cout, k=3: h * h * cin * cout * k * k
    tot += conv(64, 32, 32) + conv(64, 32, 640)            # post_quant_conv, conv_in
    def resblock(h, cin, cout):
        m = conv(h, cin, cout) + conv(h, cout, cout)
        return m + (conv(h, cin, cout, 1) if cin != cout else 0)
    def attn(h, c):
        n = h * h
        return n * c * 3 * c + 2 * n * n * c + n * c * c  # qkv, QK^T + AV, proj
    tot += 2 * resblock(64, 640, 640) + attn(64, 640)    # mid
    mult = (1, 1, 2, 2, 4)
    for i in reversed(range(5)):
        cout = 160 * mult[i]
        for j in range(3):
            tot += resblock(res, ch if j == 0 else cout, cout)
            if i == 4:
                tot += attn(res, cout)
        ch = cout
        if i != 0:
            res *= 2
            tot += conv(res, cout, cout)
    tot += conv(1024, 160, 3)
    return tot


def text_macs(n_tokens, layers=28, d=1536, ffn=8960, kv_heads=2, heads=12):
    hd = d // heads
    lin = d * d + 2 * d * kv_heads * hd + d * d + 3 * d * ffn
    return n_tokens * layers * lin + layers * 2 * n_tokens * n_tokens * d // 2  # causal attention


def summary(n_sys_tokens=139, fastvar=None):
    fastvar = fastvar or {}
    scales = [transformer_scale_macs(si, fastvar_keep=1 - fastvar.get(PATCH_NUMS[si], 0.0))
              for si in range(len(PATCH_NUMS))]
    return {
        "text": text_macs(n_sys_tokens + CTX),
        "scales": scales,
        "ar_loop": sum(scales[:-1]),
        "final_scale": scales[-1],
        "diffusion": diffusion_macs(),
        "decode": vae_macs(),
    }


if __name__ == "__main__":
    s = summary()
    for k, v in s.items():
        if k != "scales":
            print(f"{k:12s} {v / 1e12:7.3f} TMAC")
    print("per scale (TMAC):", [round(x / 1e12, 3) for x in s["scales"]])
    print("total", round((s["text"] + s["ar_loop"] + s["final_scale"] + s["diffusion"] + s["decode"]) / 1e12, 2), "TMAC")
