# -*- coding: utf-8 -*-
"""把逐行注意力的 ctx 广播写法调通（与手算逐元素对齐）。"""
import math
import torch

torch.manual_seed(0)
B, T, r, d = 2, 6, 5, 16
q = torch.randn(B, T, r, d)
k = torch.randn(B, T, r, d)
v = torch.randn(B, T, r, d)

# score: (B,T,S,r) -> (B,r,T,S)
sc = (q[:, :, None] * k[:, None, :]).sum(-1) / math.sqrt(d)
sc = sc.permute(0, 3, 1, 2)
att = sc.softmax(-1)
print("att shape =", tuple(att.shape), " 期望 (B,r,T,S) =", (B, r, T, T))

# ctx: 对每个 (b,row,i) 用 att[b,row,i,:] 加权 v[b,:,row,:]
# att: (B,r,T,S) -> (B,r,T,1,S)
# v  : (B,T,r,d) -> (B,1,1,T,d) 不行，需要 (B,r,S,d) 再 broadcast 到 (B,r,1,S,d)
# 用 einsum：att (B,r,T,S) 与 vp (B,r,S,d) -> 对 S 收缩 -> (B,r,T,d)
# 多余/缺失的下标会直接报错，正好当保护
vp = v.permute(0, 2, 1, 3)                 # (B,r,S,d)
ctx = torch.einsum("brts,brsd->brtd", att, vp)
ctx = ctx.permute(0, 2, 1, 3)              # (B,T,r,d)
print("ctx shape =", tuple(ctx.shape), " 期望 (B,T,r,d) =", (B, T, r, d))

ref = torch.zeros(B, T, r, d)
for b in range(B):
    for i in range(T):
        for row in range(r):
            ref[b, i, row, :] = sum(att[b, row, i, j] * v[b, j, row, :]
                                    for j in range(T))
print("ctx 与手算一致 =", torch.allclose(ctx, ref, atol=1e-5),
      f" max|diff|={(ctx - ref).abs().max().item():.2e}")

# score 核对
refs = torch.zeros(B, r, T, T)
for b in range(B):
    for row in range(r):
        for i in range(T):
            for j in range(T):
                refs[b, row, i, j] = (q[b, i, row, :] * k[b, j, row, :]).sum() \
                    / math.sqrt(d)
print("score 与手算一致 =", torch.allclose(sc, refs, atol=1e-5))
print()
print("要点：a=(B,r,T,1,S) 与 vp=(B,r,1,S,d) 相乘 -> (B,r,T,S,d)，"
      "再对 S 求和 -> (B,r,T,d)")
