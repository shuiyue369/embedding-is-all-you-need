# -*- coding: utf-8 -*-
"""Count unfold/conv calls and time the pieces of the memory block."""
import time

import torch
import torch.nn.functional as F

from model import build_model

dev = "cuda"
model, cfg = build_model("memory", vocab_size=256, n=20, m=200, n_layer=8,
                         n_head=8, latent_mult=4)
model = model.to(dev)
model.use_checkpoint = False

counts = {"unfold": 0, "conv2d": 0, "bmm": 0}
_u, _c, _b = F.unfold, F.conv2d, torch.bmm


def unfold(*a, **k):
    counts["unfold"] += 1
    return _u(*a, **k)


def conv2d(*a, **k):
    counts["conv2d"] += 1
    return _c(*a, **k)


def bmm(*a, **k):
    counts["bmm"] += 1
    return _b(*a, **k)


F.unfold, F.conv2d, torch.bmm = unfold, conv2d, bmm

B, T = 12, 64
x = torch.randint(0, 256, (B, T), device=dev)
blk = model.blocks[0]
z = (torch.randn(B, T, cfg.d_model, device=dev) * 0.1).detach().requires_grad_(True)
for _ in range(2):
    r, _, _ = blk.memory_forward(z)
    r.sum().backward()
torch.cuda.synchronize()
counts.update({"unfold": 0, "conv2d": 0, "bmm": 0})

r, _, _ = blk.memory_forward(z)
r.sum().backward()
torch.cuda.synchronize()
print("calls per memory_forward+backward:", counts)

# time scan vs readout separately
def timeit(fn, n=30):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / n * 1000


def scan():
    r, _, _ = blk._scan(z)
    r.sum().backward()


print("scan only  (fwd+bwd): %.2f ms" % timeit(scan))
feat, _, _ = blk._scan(z.detach())
hidden = F.gelu(feat)
out = blk._readout(hidden, B * T)
print("readout only (fwd): %.2f ms" % timeit(lambda: blk._readout(hidden, B * T)))
print("full memory_forward+backward: %.2f ms" % timeit(lambda: blk.memory_forward(z)[0].sum().backward()))
