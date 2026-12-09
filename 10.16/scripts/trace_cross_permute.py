# -*- coding: utf-8 -*-
"""定位 cross 分支的维度重排错误（r=1 时两版必须相等）。"""
import torch
import torch.nn.functional as F

torch.manual_seed(0)
B, T, r, H, nh = 1, 4, 1, 2, 3      # 小规模，肉眼可查
d = H * nh
q = torch.randn(B, T, r, d)
k = torch.randn(B, T, r, d)
v = torch.randn(B, T, r, d)

sh = (B, T, r, H, nh)
qh = q.view(sh).permute(0, 1, 3, 2, 4)     # (B,T,H,r,nh)
kh = k.view(sh).permute(0, 1, 3, 2, 4)
vh = v.view(sh).permute(0, 1, 3, 2, 4)
scale = nh ** -0.5

# ---------------- row 分支（参考实现） ----------------
q2 = qh.reshape(B * H, T, r, nh).permute(0, 2, 1, 3).reshape(B * H * r, T, nh)
k2 = kh.reshape(B * H, T, r, nh).permute(0, 2, 1, 3).reshape(B * H * r, T, nh)
v2 = vh.reshape(B * H, T, r, nh).permute(0, 2, 1, 3).reshape(B * H * r, T, nh)
att_row = (torch.matmul(q2, k2.transpose(-1, -2)) * scale).softmax(-1)
ctx_row = torch.matmul(att_row, v2)                      # (B*H*r, T, nh)
ctx_row = ctx_row.reshape(B, H, r, T, nh).permute(0, 3, 2, 1, 4)   # (B,T,r,H,nh)

# ---------------- cross 分支 ----------------
score = torch.einsum("bshim,btjhm->bsthij", qh, kh) * scale   # (B,s,t,h,i,j)
att = score.softmax(-1)                                        # 沿 j
print("att 每个 (b,s,t,h,i) 的和 =", float(att.sum(-1).mean()))
ctx_cross = torch.einsum("bsthij,btjhm->bsihm", att, vh)       # (B,s,i,h,m)
print("cross einsum 输出形状 =", tuple(ctx_cross.shape), "（期望 (B,T,r,H,nh)）")

# r=1 时 j 维只有 1 个元素，att 恒为 1，所以 cross 应当退化成纯 V
if r == 1:
    expect = vh.permute(0, 1, 3, 2, 4)         # (B,T,H,r,nh) -> 需要 (B,s,i,h,m)
    # vh 是 (B,T,H,r,nh)，即 (b,t,h,i,m)；期望输出 (b,s,i,h,m)
    expect = vh.permute(0, 1, 3, 2, 4)         # (B,T,r,H,nh)
    print("期望（r=1 时应等于 V 本身）形状 =", tuple(expect.shape))
    print("cross 与 V 的最大差 =", float((ctx_cross - expect).abs().max()))
    print("=> r=1 时 cross 应当恒等于 V（因为 softmax 只有一个元素）")

# 把 row 的输出也排成 (B,T,r,H,nh) 去比
print()
print("row 分支输出形状 =", tuple(ctx_row.shape))
print("两者形状一致?", tuple(ctx_row.shape) == tuple(ctx_cross.shape))
print("最大差 =", float((ctx_row - ctx_cross).abs().max()))
print()
print("逐元素对照（B=0,T=0）：")
print("  row   [r=0,h=0,:] =", [round(x, 4) for x in ctx_row[0, 0, 0, 0].tolist()])
print("  cross [r=0,h=0,:] =", [round(x, 4) for x in ctx_cross[0, 0, 0, 0].tolist()])
print("  V     [t=0,h=0,:] =", [round(x, 4) for x in vh[0, 0, 0, 0].tolist()])
