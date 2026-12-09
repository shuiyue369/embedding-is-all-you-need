# -*- coding: utf-8 -*-
import os
import torch
import torch.nn.functional as F
import model as M

M.PACK_TOKENS = False
from model import build_model

torch.manual_seed(0)
m, cfg = build_model("memory", vocab_size=64, n=6, m=30, n_layer=1, n_head=2, latent_mult=0)
m = m.double()
blk = m.blocks[0]
z = torch.randn(3, 5, cfg.d_model, dtype=torch.float64)
_, _, hidden = blk.memory_forward(z)
hidden = hidden.detach().requires_grad_(True)

M.PACK_TOKENS = False
out_a = blk._readout(hidden, 15)
ga = torch.autograd.grad(out_a.sum(), [hidden, blk.M2], retain_graph=True)
M.PACK_TOKENS = True
out_b = blk._readout(hidden, 15)
gb = torch.autograd.grad(out_b.sum(), [hidden, blk.M2], retain_graph=True)
print("packed vs batched out diff:", (out_a - out_b).abs().max().item())
print("grad hidden diff:", (ga[0] - gb[0]).abs().max().item())
print("grad M2 diff:", (ga[1] - gb[1]).abs().max().item())
