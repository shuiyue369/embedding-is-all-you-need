# -*- coding: utf-8 -*-
"""隔离验证 einsum 下标语义（用互不相同的维度，杜绝巧合）。"""
import torch

print("torch", torch.__version__)
B, T, H, m, nh = 2, 3, 5, 7, 11
q = torch.randn(B, T, H, m, nh)
k = torch.randn(B, T, H, m, nh)
print("q shape =", tuple(q.shape), " (B,T,H,m,nh)")
for eq in ("bthml,bshml->bhtsl", "bthml,bshml->bhts", "bthml,bshml->bhtls"):
    try:
        o = torch.einsum(eq, q, k)
        print(f"  {eq:<24} -> {tuple(o.shape)}")
    except Exception as e:
        print(f"  {eq:<24} ERR {e}")
print()
print("期望 bhtsl -> (B,H,T,T,m) =", (B, H, T, T, m))
print("期望 bhts  -> (B,H,T,T)   =", (B, H, T, T))

a = torch.zeros(1, 1, 1, m, nh)
b = torch.zeros(1, 1, 1, m, nh)
a[0, 0, 0, 3, 5] = 1.0
b[0, 0, 0, 3, 5] = 1.0
o = torch.einsum("bthml,bshml->bhtsl", a, b)
nz = torch.nonzero(o)
print()
print(f"只在 (m=3, nh=5) 位置各放一个 1：")
print(f"  输出形状 {tuple(o.shape)}；非零元素个数 = {nz.shape[0]}；"
      f"非零位置 = {nz.tolist()}")
print("  解释：q 和 k 在 (m=3, nh=5) 各有一个 1，两者相乘只有在【同一个 nh 下标】上才非零，"
      "而 m 被求和消掉，所以只应有 1 个非零值。")
