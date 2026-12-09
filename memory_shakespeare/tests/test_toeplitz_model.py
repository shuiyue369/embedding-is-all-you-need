# -*- coding: utf-8 -*-
"""Check that the toeplitz readout matches the conv readout inside the model."""
import torch
import torch.nn.functional as F

import model as M

torch.manual_seed(0)
m, cfg = M.build_model("memory", vocab_size=64, n=6, m=30, stride=4, n_layer=1,
                       n_head=2, latent_mult=4, n_channel=1)
m = m.double()
blk = m.blocks[0]
z = torch.randn(3, 5, cfg.d_model, dtype=torch.float64)
_, _, hidden = blk.memory_forward(z)
hidden = hidden.detach().requires_grad_(True)
BT = 15

M.PACK_TOKENS = False
conv_out = blk._readout(hidden, BT)
gc = torch.autograd.grad(conv_out.sum(), [hidden, blk.M2], retain_graph=True)
toe_out = blk._readout_toeplitz(hidden, BT)
gt = torch.autograd.grad(toe_out.sum(), [hidden, blk.M2], retain_graph=True)
print("out diff      :", (conv_out - toe_out).abs().max().item())
print("grad hidden   :", (gc[0] - gt[0]).abs().max().item())
print("grad M2       :", (gc[1] - gt[1]).abs().max().item())

# also confirm the model-level forward agrees
r1, _, _ = blk.memory_forward(z)
M.READOUT = "conv"
r2, _, _ = blk.memory_forward(z)
M.READOUT = "toeplitz"
print("memory_forward diff:", (r1 - r2).abs().max().item())
