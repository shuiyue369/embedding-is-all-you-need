# -*- coding: utf-8 -*-
"""Readout as a Toeplitz matmul: numerical check + speed test."""
import time

import torch
import torch.nn.functional as F

dev = "cuda"
BT, s, r, n = 768, 63, 46, 18


def toeplitz_indices(s, r, n, device):
    a = torch.arange(r, device=device)
    b = torch.arange(r, device=device)
    i = torch.arange(n, device=device)
    j = torch.arange(n, device=device)
    rows = ((a[:, None, None, None] + i[None, None, :, None]) * s
            + (b[None, :, None, None] + j[None, None, None, :]))
    cols = (i[None, None, :, None] * n + j[None, None, None, :]).expand_as(rows)
    return (rows * (n * n) + cols).reshape(-1)


def toeplitz_readout(hidden, w, idx_flat, s, n):
    """hidden [BT,1,s,s], w [1,1,r,r] -> [BT,1,n,n]."""
    BT = hidden.shape[0]
    flat = torch.zeros(s * s * n * n, device=hidden.device, dtype=hidden.dtype)
    flat[idx_flat] = w.reshape(-1, 1).expand(-1, n * n).reshape(-1)
    T = flat.view(s * s, n * n)
    R = hidden.reshape(BT, s * s)
    return (R @ T).reshape(BT, 1, n, n)


def timeit(fn, steps=20, warm=5):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(steps):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / steps * 1000


torch.manual_seed(0)
h64 = torch.randn(BT, 1, s, s, device=dev, dtype=torch.float64, requires_grad=True)
w64 = torch.randn(1, 1, r, r, device=dev, dtype=torch.float64, requires_grad=True)
idx_flat = toeplitz_indices(s, r, n, dev)

ref = F.conv2d(h64, w64)
mine = toeplitz_readout(h64, w64, idx_flat, s, n)
print("fwd max diff:", (ref - mine).abs().max().item())
gr = torch.autograd.grad(ref.sum(), [h64, w64], retain_graph=True)
gm = torch.autograd.grad(mine.sum(), [h64, w64], retain_graph=True)
print("grad hidden diff:", (gr[0] - gm[0]).abs().max().item())
print("grad w diff:     ", (gr[1] - gm[1]).abs().max().item())

for dtype, name in ((torch.float16, "fp16"), (torch.float32, "fp32")):
    h = torch.randn(BT, 1, s, s, device=dev, dtype=dtype)
    w = torch.randn(1, 1, r, r, device=dev, dtype=dtype)

    def conv_fn():
        hh = h.detach().requires_grad_(True)
        ww = w.detach().requires_grad_(True)
        F.conv2d(hh, ww).sum().backward()

    def toe_fn():
        hh = h.detach().requires_grad_(True)
        ww = w.detach().requires_grad_(True)
        toeplitz_readout(hh, ww, idx_flat, s, n).sum().backward()

    print("%s conv  fwd+bwd: %.2f ms" % (name, timeit(conv_fn)))
    print("%s toepl fwd+bwd: %.2f ms" % (name, timeit(toe_fn)))
