# -*- coding: utf-8 -*-
"""检查 row_emb 是否正交、跨行是否零均值，训练后是否保持。"""
import os
import sys

import torch

sys.path.insert(0, "/root/exp/code")
from gpt2_matrix import build        # noqa: E402


def report(tag, E):
    E = E.float()
    r, d = E.shape
    G = E @ E.t()
    off = G - torch.diag(torch.diagonal(G))
    En = torch.nn.functional.normalize(E, dim=1)
    C = En @ En.t()
    mean = E.mean(dim=0)
    print(f"  {tag}")
    print(f"    每行范数 {[round(float(x),4) for x in E.norm(dim=1)]}")
    print(f"    非对角最大绝对值 {float(off.abs().max()):.3e}（正交=0）")
    print("    余弦矩阵：")
    for i in range(r):
        print("      " + "  ".join(f"{float(C[i,j]):+.4f}" for j in range(r)))
    print(f"    跨行均值向量范数 {float(mean.norm()):.4f}   每行范数/√r = "
          f"{float(E.norm(dim=1).mean())/r**0.5:.4f}（正交行的均值必然是这个值，不是 0）")
    print()


torch.manual_seed(1337)
m = build(r=4)
report("初始化 row_emb（r=4, seed=1337）", m.row_emb.detach().clone())

for name in ("r3_full", "r4_full"):
    p = f"/root/exp/ckpt/{name}.pt"
    if os.path.exists(p):
        ck = torch.load(p, map_location="cpu", weights_only=False)
        report(f"{name}（step {ck.get('step')}）训练后", ck["model"]["row_emb"])
