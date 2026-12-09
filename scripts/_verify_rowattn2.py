# -*- coding: utf-8 -*-
"""验证"完整 d 维逐行注意力"：张量实现 vs 纯循环手算。"""
import math
import torch

torch.manual_seed(0)
B, T, r, d = 2, 5, 3, 8
q = torch.randn(B, T, r, d)
k = torch.randn(B, T, r, d)
v = torch.randn(B, T, r, d)

# ---- 手算参考：只对 d 收缩，保留行 ----
ref_s = torch.zeros(B, r, T, T)
for b in range(B):
    for row in range(r):
        for i in range(T):
            for j in range(T):
                ref_s[b, row, i, j] = (q[b, i, row, :] * k[b, j, row, :]).sum() \
                    / math.sqrt(d)
qr = q.permute(0, 2, 1, 3)      # (B,r,T,n)
kr = k.permute(0, 2, 1, 3)      # (B,r,S,n)
got_s = torch.einsum("btrl,bsrl->brts", qr, kr) / math.sqrt(d)
print(f"score 参考 {tuple(ref_s.shape)}  实现 {tuple(got_s.shape)}  "
      f"一致={torch.allclose(got_s, ref_s, atol=1e-5)}")

att = got_s.softmax(dim=-1)
print(f"softmax 后每个 (b,row,i) 的权重和 = 1 -> "
      f"{torch.allclose(att.sum(-1), torch.ones(B, r, T), atol=1e-5)}")

ref_c = torch.zeros(B, T, r, d)
for b in range(B):
    for i in range(T):
        for row in range(r):
            ref_c[b, i, row, :] = sum(att[b, row, i, j] * v[b, j, row, :]
                                      for j in range(T))
got_c = torch.einsum("brts,bsrl->btrl", att, v)
print(f"ctx   参考 {tuple(ref_c.shape)}  实现 {tuple(got_c.shape)}  "
      f"max|diff|={(got_c - ref_c).abs().max().item():.2e}  "
      f"一致={torch.allclose(got_c, ref_c, atol=1e-5)}")

print()
print("对照三种注意力的 score 形状：")
print(f"  原标量版(头内,行+列收缩) : (B,H,T,S)   = {(B, 2, T, T)}")
print(f"  上一版(头内,仅列收缩)    : (B,H,T,S,r) = {(B, 2, T, T, r)}   <- 每行只用 nh 维")
print(f"  本版 (完整 d,仅 d 收缩)  : (B,r,T,S)   = {tuple(got_s.shape)}   <- 每行用满 d 维")
