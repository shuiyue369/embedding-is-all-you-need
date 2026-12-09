# -*- coding: utf-8 -*-
"""Test packing all tokens into the channel dim (one grouped conv) vs batched conv."""
import time

import torch
import torch.nn.functional as F

torch.backends.cudnn.benchmark = True
dev = "cuda"
BT, s, r = 768, 46, 27


def timeit(fn, n=30):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / n * 1000


def batched_conv(dtype):
    h0 = torch.randn(BT, 1, s, s, device=dev, dtype=dtype)
    w0 = torch.randn(1, 1, r, r, device=dev, dtype=dtype)

    def fn():
        h = h0.detach().requires_grad_(True)
        w = w0.detach().requires_grad_(True)
        F.conv2d(h, w).sum().backward()
        return h.grad, w.grad

    return timeit(fn)


def packed_grouped(dtype):
    """All BT tokens as channels of one image; weight replicated per group."""
    h0 = torch.randn(1, BT, s, s, device=dev, dtype=dtype)
    w1 = torch.randn(1, 1, r, r, device=dev, dtype=dtype)

    def fn():
        h = h0.detach().requires_grad_(True)
        w = w1.detach().requires_grad_(True)
        W = w.expand(BT, 1, r, r)          # one kernel per group
        out = F.conv2d(h, W, groups=BT)
        out.sum().backward()
        return h.grad, w.grad

    return timeit(fn)


def matmul_readout(dtype):
    """im2col + a single GEMM contraction over the r^2 taps."""
    h0 = torch.randn(BT, 1, s, s, device=dev, dtype=dtype)
    w0 = torch.randn(r * r, device=dev, dtype=dtype)

    def fn():
        h = h0.detach().requires_grad_(True)
        w = w0.detach().requires_grad_(True)
        p = F.unfold(h, kernel_size=r)                     # [BT, r2, n2]
        out = torch.einsum("bkp,k->bp", p, w)
        out.sum().backward()
        return h.grad, w.grad

    return timeit(fn)


for name, fn in (("batched conv fp32", lambda: batched_conv(torch.float32)),
                 ("batched conv fp16", lambda: batched_conv(torch.float16)),
                 ("packed grouped fp32", lambda: packed_grouped(torch.float32)),
                 ("packed grouped fp16", lambda: packed_grouped(torch.float16)),
                 ("matmul readout fp16", lambda: matmul_readout(torch.float16))):
    try:
        print("%-22s %.2f ms" % (name, fn()))
    except Exception as exc:
        print("%-22s FAILED %s" % (name, str(exc)[:80]))
