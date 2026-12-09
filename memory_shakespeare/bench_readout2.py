# -*- coding: utf-8 -*-
"""Readout conv at the n=18 size: dtype / layout / packing."""
import time

import torch
import torch.nn.functional as F

torch.backends.cudnn.benchmark = True
dev = "cuda"
BT, s, r = 768, 63, 46


def timeit(fn, n=20):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / n * 1000


def run(dtype, autofp16, pack=False):
    h0 = torch.randn(BT, 1, s, s, device=dev, dtype=dtype)
    w0 = torch.randn(1, 1, r, r, device=dev, dtype=dtype)

    def fn():
        h = h0.detach().requires_grad_(True)
        w = w0.detach().requires_grad_(True)
        with torch.amp.autocast("cuda", enabled=autofp16):
            if pack:
                hp = h.float().permute(1, 0, 2, 3).contiguous()
                wp = w.float().reshape(1, 1, r, r).expand(BT, 1, r, r)
                out = F.conv2d(hp, wp, groups=BT)
            else:
                out = F.conv2d(h, w)
        out.float().sum().backward()
        return h.grad, w.grad

    return timeit(fn)


print("fp16 autocast (current)   : %.2f ms" % run(torch.float16, True))
print("fp32 no autocast          : %.2f ms" % run(torch.float32, False))
print("fp16 no autocast          : %.2f ms" % run(torch.float16, False))
print("packed grouped fp32       : %.2f ms" % run(torch.float32, False, pack=True))
