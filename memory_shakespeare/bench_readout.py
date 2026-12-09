# -*- coding: utf-8 -*-
"""Benchmark readout variants (forward+backward) for the memory block."""
import time

import torch
import torch.nn.functional as F

torch.backends.cudnn.benchmark = True
dev = "cuda"
BT, s, r, n = 768, 46, 27, 20
hidden = torch.randn(BT, 1, s, s, device=dev, dtype=torch.float16, requires_grad=True)
w = torch.randn(1, 1, r, r, device=dev, dtype=torch.float16, requires_grad=True)


def timeit(fn, n=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / n * 1000


def conv_variant():
    h = hidden.detach().requires_grad_(True)
    ww = w.detach().requires_grad_(True)
    out = F.conv2d(h, ww)
    out.sum().backward()
    return h.grad, ww.grad


def unfold_einsum():
    h = hidden.detach().requires_grad_(True)
    ww = w.detach().requires_grad_(True)
    p = F.unfold(h, kernel_size=r)                 # [BT, r2, n2]
    out = torch.einsum("bkp,k->bp", p, ww.reshape(-1))
    out.sum().backward()
    return h.grad, ww.grad


def unfold_broadcast():
    h = hidden.detach().requires_grad_(True)
    ww = w.detach().requires_grad_(True)
    p = F.unfold(h, kernel_size=r)
    out = (p * ww.reshape(1, -1, 1)).sum(dim=1)
    out.sum().backward()
    return h.grad, ww.grad


def unfold_matmul():
    h = hidden.detach().requires_grad_(True)
    ww = w.detach().requires_grad_(True)
    p = F.unfold(h, kernel_size=r)                 # [BT, r2, n2]
    out = torch.bmm(p.transpose(1, 2), ww.reshape(1, -1, 1).expand(BT, -1, -1)).squeeze(-1)
    out.sum().backward()
    return h.grad, ww.grad


for name, fn in [("conv2d", conv_variant), ("unfold+einsum", unfold_einsum),
                 ("unfold+broadcast", unfold_broadcast), ("unfold+bmm", unfold_matmul)]:
    try:
        print("%-18s %.2f ms (fwd+bwd)" % (name, timeit(fn)))
    except Exception as exc:
        print("%-18s FAILED %s" % (name, exc))

g1 = conv_variant()[0]
g2 = unfold_einsum()[0]
print("conv vs einsum grad input max diff:", (g1.float() - g2.float()).abs().max().item())
