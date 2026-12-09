# -*- coding: utf-8 -*-
"""Readout conv2d: NCHW vs channels_last, fp16 vs fp32."""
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


def run(dtype, channels_last):
    h0 = torch.randn(BT, 1, s, s, device=dev, dtype=dtype)
    w0 = torch.randn(1, 1, r, r, device=dev, dtype=dtype)
    if channels_last:
        h0 = h0.contiguous(memory_format=torch.channels_last)
        w0 = w0.contiguous(memory_format=torch.channels_last)

    def fn():
        h = h0.detach().requires_grad_(True)
        w = w0.detach().requires_grad_(True)
        out = F.conv2d(h, w)
        out.sum().backward()
        return h.grad, w.grad

    return timeit(fn)


for dtype, name in ((torch.float16, "fp16"), (torch.float32, "fp32")):
    for cl in (False, True):
        try:
            print("%s %-14s %.2f ms" % (name, "channels_last" if cl else "nchw", run(dtype, cl)))
        except Exception as exc:
            print("%s %s FAILED %s" % (name, cl, exc))
