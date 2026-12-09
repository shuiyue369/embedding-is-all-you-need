# -*- coding: utf-8 -*-
"""严格验证逐行注意力：张量实现 vs 纯循环手算（逐元素对齐）。"""
import math
import torch

torch.manual_seed(0)
B, T, r, H, nh = 2, 5, 3, 2, 4
qh = torch.randn(B, T, H, r, nh)      # (B,T,H,m=r,nh)
kh = torch.randn(B, T, H, r, nh)
vh = torch.randn(B, T, H, r, nh)

# ---- 手算参考 ----
ref_s = torch.zeros(B, H, T, T, r)
for b in range(B):
    for h in range(H):
        for i in range(T):
            for j in range(T):
                for row in range(r):
                    ref_s[b, h, i, j, row] = (
                        qh[b, i, h, row, :] * kh[b, j, h, row, :]).sum() \
                        / math.sqrt(nh)

got_s = torch.einsum("bthml,bshml->bhtsm", qh, kh) / math.sqrt(nh)
print(f"score 参考 {tuple(ref_s.shape)}  实现 {tuple(got_s.shape)}  "
      f"一致={torch.allclose(got_s, ref_s, atol=1e-5)}")

# ---- softmax 只在位置维（dim=-2）做，行不互相干扰 ----
att = got_s.softmax(dim=-2)
chk = torch.allclose(att.sum(-2), torch.ones(B, H, T, r), atol=1e-5)
print(f"softmax(dim=-2) 后每行权重和 = 1  -> {chk}")

# ---- ctx 参考 ----
ref_c = torch.zeros(B, T, H, r, nh)
for b in range(B):
    for h in range(H):
        for i in range(T):
            for row in range(r):
                ref_c[b, i, h, row, :] = sum(
                    att[b, h, i, j, row] * vh[b, j, h, row, :] for j in range(T))
got_c = torch.einsum("bhtsm,bshml->bthml", att, vh)
print(f"ctx   参考 {tuple(ref_c.shape)}  实现 {tuple(got_c.shape)}  "
      f"max|diff|={ (got_c-ref_c).abs().max().item():.2e}  "
      f"一致={torch.allclose(got_c, ref_c, atol=1e-5)}")

# ---- 对照：原来的标量版 ----
old = torch.einsum("bthml,bshml->bhts", qh, kh) / math.sqrt(r * nh)
print(f"\n原标量版 score 形状 = {tuple(old.shape)}  （行被压缩掉）")
