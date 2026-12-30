"""The wgmma attention kernel alone (attn_plugin.run): error against fp32 attention and time per call.

    python tools/bench_attn.py [--len 684] [--batches 1 4 8 16]
"""

import argparse
import statistics

import torch
import torch.nn.functional as F

from nemotron_diar_trt import attn_plugin
from nemotron_diar_trt.config import ModelConfig


def gpu_us(fn, n=50, repeats=5):
    """GPU time per call, from a CUDA graph of n calls: launching one by one, the host is the bottleneck."""
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(n):
            fn()
    times = []
    for _ in range(repeats):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        graph.replay()
        b.record()
        torch.cuda.synchronize()
        times.append(a.elapsed_time(b) * 1000 / n)
    return statistics.median(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--len", type=int, default=684)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 4, 8, 16])
    ap.add_argument("--configs", nargs="*", help="BM,BN,warps,qreg")
    args = ap.parse_args()
    cfg = ModelConfig()
    torch.manual_seed(0)
    for dtype, name in ((torch.float16, "fp16"), (torch.float32, "fp32")):
        for b in args.batches:
            q, k, v = ((torch.randn(b, cfg.n_heads, args.len, cfg.head_dim, device="cuda") * 1.5).to(dtype)
                       for _ in range(3))
            lengths = torch.full((b,), args.len, dtype=torch.int32, device="cuda")
            lengths[b // 2:] = args.len - 101  # some rows padded
            ref = attn_plugin.attn(q, k, v, lengths).float()
            full = torch.full_like(lengths, args.len)
            sdpa = gpu_us(lambda: F.scaled_dot_product_attention(q, k, v))
            print(f"{name} B={b} torch sdpa : {sdpa:.1f} us", flush=True)
            for config in args.configs and [tuple(map(int, c.split(","))) for c in args.configs] or attn_plugin.TACTICS[name]:
                try:
                    err = (attn_plugin.run(q, k, v, lengths, config).float() - ref).abs()
                    y = torch.empty_like(ref, dtype=dtype)
                    us = gpu_us(lambda: attn_plugin.run(q, k, v, full, config, y))
                    shared = attn_plugin.compile_ptx(8, name, config)[2]
                    print(f"{name} B={b} {config}: {us:.1f} us, max err {err.max():.1e}, mean {err.mean():.1e}, "
                          f"smem {shared}", flush=True)
                except Exception as e:  # noqa: BLE001 - report every configuration
                    print(f"{name} B={b} {config}: FAILED {type(e).__name__}: {str(e)[:1500]}", flush=True)


if __name__ == "__main__":
    main()
