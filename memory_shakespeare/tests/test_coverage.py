# -*- coding: utf-8 -*-
"""Coverage audit for the M1 scan: which memory elements are actually touched?

A window at start k*stride covers [k*stride, k*stride + n).  If stride > n the
windows leave gaps; only the union of all windows is ever updated.
"""
import sys

import torch
import torch.nn.functional as F

from model import build_model


def coverage(n, m, stride):
    s = (m - n) // stride + 1
    r = s - n + 1
    row = torch.zeros(m, dtype=torch.bool)
    for k in range(s):
        row[k * stride:k * stride + n] = True
    mask = row[:, None] & row[None, :]
    return s, r, mask, float(mask.float().mean())


def report(label, n, m, stride):
    s, r, mask, cov = coverage(n, m, stride)
    dead = m * m - int(mask.sum())
    print("%-14s n=%d m=%d stride=%d -> s=%d r=%d | coverage %.4f%% | dead %d (%.2f%%)"
          % (label, n, m, stride, s, r, 100 * cov, dead, 100 * (1 - cov)))
    return s, r, mask, cov


print("[1] analytic coverage")
s_old, r_old, mask_old, cov_old = report("old (buggy)", 24, 2520, 39)
s_new, r_new, mask_new, cov_new = report("fixed", 24, 2520, 24)
print("    expected old coverage 38.32%%, got %.2f%%" % (100 * cov_old))
assert abs(cov_old - 0.3832) < 0.001, cov_old
assert cov_new == 1.0
print("    gaps per axis:", int((~mask_old[0]).sum() / s_old), "elements between windows")

print()
print("[2] dead-zone gradients must be exactly zero (small model with gaps)")
n, m, stride = 4, 24, 5
s, r, mask, cov = report("toy", n, m, stride)
model, cfg = build_model("memory", vocab_size=64, block_size=16, n=n, m=m, stride=stride,
                         n_layer=1, n_head=2, latent_mult=4)
model.train()
idx = torch.randint(0, 64, (1, 16))
logits = model(idx)
loss = F.cross_entropy(logits.reshape(-1, 64), idx.reshape(-1))
loss.backward()
g = model.blocks[0].M1.grad[0, 0]
dead_max = g[~mask].abs().max().item()
live_max = g[mask].abs().max().item()
print("    max |grad| in dead zone: %.3e   in live zone: %.3e" % (dead_max, live_max))
assert dead_max == 0.0, dead_max
assert live_max > 0.0
print("    ok: dead zone never receives gradient")

print()
print("[3] parameter count of the fixed 124M config")
fixed, fcfg = build_model("memory", vocab_size=50257, block_size=1024, n=24, m=2520,
                          stride=24, n_layer=12, n_head=12, latent_mult=4, d_attn=672)
p = sum(x.numel() for x in fixed.parameters())
mem = 12 * (2520 * 2520 + fcfg.r * fcfg.r)
print("    s=%d r=%d  total params %d  (memory %d)" % (fcfg.s, fcfg.r, p, mem))
print("    expected 124,417,365 -> diff %+d" % (p - 124417365))
assert abs(p - 124417365) <= 10, p
print()
print("ALL COVERAGE CHECKS PASSED")
