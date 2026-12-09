# -*- coding: utf-8 -*-
"""How far did M1 move from its initialisation?"""
import numpy as np
import torch

from model import build_model

ck = torch.load("/root/convmem/runs/convmem_124m_10b_a2/last.pt", map_location="cpu",
                weights_only=False)
model, mcfg = build_model("memory", **ck["cfg"])
model.load_state_dict(ck["model"])

n = ck["cfg"]["n"]
init_abs = np.sqrt(2.0 / np.pi) / n      # E|N(0, 1/n)|
print("init E|M1| = %.4f" % init_abs)
for li in (0, 5, 11):
    m = model.blocks[li].M1.detach().float()
    w = model.blocks[li].M2.detach().float()
    print("L%02d  mean|M1| %.4f (x%.2f init)  std %.4f  ||M1||_F %.1f  ||M2||_F %.3f  mean|M2| %.4f"
          % (li, m.abs().mean(), m.abs().mean() / init_abs, m.std(),
             m.norm(), w.norm(), w.abs().mean()))
print("gamma:", [round(float(b.gamma), 3) for b in model.blocks])
print("eta_attn %.3f  eta_mem %.3f" % (float(model.eta_attn), float(model.eta_mem)))
