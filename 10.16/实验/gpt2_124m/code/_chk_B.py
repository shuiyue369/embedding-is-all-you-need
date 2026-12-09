# -*- coding: utf-8 -*-
"""跨行混合矩阵 B 的真相：自权重 vs 他权重，以及通道内的变化幅度。"""
import torch

for name in ("r3_full", "r4_full"):
    p = f"/root/exp/ckpt/{name}.pt"
    try:
        ck = torch.load(p, map_location="cpu", weights_only=False)
    except FileNotFoundError:
        continue
    r = ck["r"]
    sd = ck["model"]
    print(f"  {name}  r={r}  step {ck.get('step')}")
    print("   block  自权重   他权重    λ=self-other  通道std   行和")
    lams = []
    for L in range(12):
        B = sd[f"blocks.{L}.Bp"].float()          # (i, j, d)
        eye = torch.eye(r, dtype=torch.bool)
        diag_part = B[eye]                        # (r, d) 取 i==j
        off_part = B[~eye]                        # (r*(r-1), d) 取 i!=j
        self_w = diag_part.mean().item()
        other = off_part.mean().item()
        lam = self_w - other
        lams.append(lam)
        cstd = B.std(dim=2).mean().item()
        rowsum = B.sum(dim=1).mean().item()
        print(f"   {L:>4}  {self_w:7.4f}  {other:7.4f}   {lam:+9.4f}  {cstd:7.4f}  {rowsum:.4f}")
    print(f"   平均 λ = {sum(lams)/len(lams):+.5f}   （0=纯平均/塌陷，1=各行独立）")
    B0 = sd["blocks.0.Bp"].float()
    d0 = torch.diagonal(B0, dim1=0, dim2=1).mean(dim=1)     # (d,) 每通道 self 均值
    print(f"   block0 逐通道 self：min {d0.min():.3f} / mean {d0.mean():.3f} / max {d0.max():.3f}")
    print()
