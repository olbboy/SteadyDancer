"""Spike: how fast are the DiT's heavy kernels on this Apple GPU, at real sizes?

Measures bf16 matmul throughput, attention over 480p / 576p sequence lengths with
different chunk budgets, int8-weight expansion overhead, and MLX's fused attention.
Run: sdenv/bin/python plans/261130-1628-macos-mps-port/spikes/spike_mps_kernels.py
"""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

dev = torch.device("mps")
torch.manual_seed(0)


def bench(fn, warmup=1, iters=3):
    for _ in range(warmup):
        fn()
    torch.mps.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.mps.synchronize()
    return (time.perf_counter() - t) / iters


def gb(x):
    return x / 2**30


# Token counts: 480p 81 frames -> 21+2 latent frames of 30x52 patches; 576p -> 36x64.
SEQ = {"480p (832x480)": 23 * 30 * 52, "576p (1024x576)": 23 * 36 * 64}

print(f"torch {torch.__version__}")
print("== bf16 matmul ==")
for name, L in SEQ.items():
    x = torch.randn(L, 5120, device=dev, dtype=torch.bfloat16)
    for (k, n) in [(5120, 5120), (5120, 13824), (13824, 5120)]:
        w = torch.randn(n, k, device=dev, dtype=torch.bfloat16)
        xi = x if k == 5120 else torch.randn(L, k, device=dev, dtype=torch.bfloat16)
        s = bench(lambda: torch.nn.functional.linear(xi, w))
        print(f"  {name} L={L} [{k}->{n}] {s*1e3:7.1f} ms  {2*L*k*n/s/1e12:5.1f} TFLOPS")
    del x, w, xi
    torch.mps.empty_cache()

print("== int8 expansion overhead (ffn up-projection) ==")
from wan.modules.quant import Int8Linear
L = SEQ["480p (832x480)"]
lin = torch.nn.Linear(5120, 13824).to(dev, torch.bfloat16)
q8 = Int8Linear.from_linear(lin)
x = torch.randn(L, 5120, device=dev, dtype=torch.bfloat16)
s_bf = bench(lambda: lin(x))
s_q8 = bench(lambda: q8(x))
print(f"  bf16 {s_bf*1e3:.1f} ms vs int8-expanded {s_q8*1e3:.1f} ms (+{(s_q8/s_bf-1)*100:.0f}%)")
del lin, q8, x
torch.mps.empty_cache()

print("== attention, 40 heads x 128, bf16 ==")
from wan.modules.attention import sdpa_attention
for name, L in SEQ.items():
    q, k, v = (torch.randn(1, L, 40, 128, device=dev, dtype=torch.bfloat16) for _ in range(3))
    flops = 4 * L * L * 128 * 40
    for mb in (512, 1024, 2048, 4096):
        torch.mps.empty_cache()
        base = torch.mps.driver_allocated_memory()
        s = bench(lambda: sdpa_attention(q, k, v, max_chunk_bytes=mb << 20), warmup=1, iters=1)
        peak = torch.mps.driver_allocated_memory() - base
        print(f"  {name} L={L} chunk={mb:5d}MB {s*1e3:8.1f} ms  {flops/s/1e12:5.1f} TFLOPS  +{gb(peak):.1f} GiB")
    del q, k, v
    torch.mps.empty_cache()

print("== MLX fused attention (reference ceiling) ==")
try:
    import mlx.core as mx
    for name, L in SEQ.items():
        q, k, v = (mx.random.normal((1, 40, L, 128)).astype(mx.bfloat16) for _ in range(3))
        mx.eval(q, k, v)
        f = lambda: mx.eval(mx.fast.scaled_dot_product_attention(q, k, v, scale=128 ** -0.5))
        f()
        t = time.perf_counter(); f(); s = time.perf_counter() - t
        print(f"  {name} L={L} {s*1e3:8.1f} ms  {4*L*L*128*40/s/1e12:5.1f} TFLOPS")
        del q, k, v
except Exception as e:  # noqa: BLE001
    print("  MLX unavailable:", e)
