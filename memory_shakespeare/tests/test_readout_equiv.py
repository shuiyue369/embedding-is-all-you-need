# -*- coding: utf-8 -*-
"""Numerical check: conv2d readout == unfold+bmm readout (float64)."""
import torch
import torch.nn.functional as F

from model import build_model

torch.manual_seed(0)
m, cfg = build_model("memory", vocab_size=64, n=6, m=30, n_layer=1, n_head=2,
                     latent_mult=4, n_channel=2)
m = m.double()
blk = m.blocks[0]
z = torch.randn(3, 5, cfg.d_model, dtype=torch.float64).requires_grad_(True)

out_new, _, hidden = blk.memory_forward(z)
hidden = hidden.detach().requires_grad_(True)


def old_readout(hidden, BT, blk):
    outs = []
    for c in range(blk.C):
        patches = F.unfold(hidden[:, c:c + 1], kernel_size=blk.r, stride=1)
        weight = blk.M2[c].reshape(-1, 1).expand(BT, -1, -1)
        outs.append(torch.bmm(patches.transpose(1, 2), weight))
    out = torch.stack(outs, dim=0).sum(dim=0) / (blk.C ** 0.5)
    return out.reshape(BT, 1, blk.n, blk.n)


out_old = old_readout(hidden, 15, blk)
out_new4 = out_new.reshape(-1, 1, blk.n, blk.n)
print("C =", blk.C, "| max |new-old| =", (out_new4 - out_old).abs().max().item())

g_new = torch.autograd.grad(blk._readout(hidden, 15).sum(), [hidden, blk.M2], retain_graph=True)
g_old = torch.autograd.grad(old_readout(hidden, 15, blk).sum(), [hidden, blk.M2], retain_graph=True)
print("grad hidden diff:", (g_new[0] - g_old[0]).abs().max().item())
print("grad M2 diff:    ", (g_new[1] - g_old[1]).abs().max().item())
