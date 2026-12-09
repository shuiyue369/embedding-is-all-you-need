# -*- coding: utf-8 -*-
"""把 r=1 时 row 与 cross 的 score / att 并排打出来，定位差异。"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rowmodel_L import BlockL, BlockRowL  # noqa

torch.manual_seed(0)
d, T, B, H = 8, 4, 1, 2
nh = d // H
a = BlockRowL(d=d, r=1, n_heads=H)
b = BlockL(d=d, r=1, n_heads=H)
sd, dd = a.state_dict(), b.state_dict()
for k in sd:
    dd[k] = sd[k].clone()
b.load_state_dict(dd)
x = torch.randn(B, T, 1, d)

with torch.no_grad():
    h = a.n1(x)
    bq, bk, bv = a.row_qkv_bias.chunk(3, dim=-1)
    q = a.q(h) + bq
    k = a.k(h) + bk
    v = a.v(h) + bv
    sh = (B, T, 1, H, nh)

    # ---- row 分支的 score ----
    q2 = q.view(sh).permute(0, 3, 2, 1, 4).reshape(B * H, T, nh)
    k2 = k.view(sh).permute(0, 3, 2, 1, 4).reshape(B * H, T, nh)
    s_row = torch.matmul(q2, k2.transpose(-1, -2)) * (d ** -0.5)   # (B*H,T,T)
    print("row: s_row 形状", tuple(s_row.shape))
    print("row: head0 的 score 矩阵（行=s, 列=t）:")
    for i, row in enumerate(s_row[0].tolist()):
        print("   s=%d" % i, [round(z, 4) for z in row])

    # ---- cross 分支的 score ----
    qh = q.view(sh)          # (B,T,1,H,nh) = (b,s,i,h,m)
    kh = k.view(sh)
    s_cross = torch.einsum("bsihm,btjhm->bstijh", qh, kh) * (d ** -0.5)
    print()
    print("cross: s_cross 形状", tuple(s_cross.shape), " (b,s,t,i,j,h)")
    print("cross: head0、i=0、j=0 的 score（对每个 s，列出 t 维）:")
    for s in range(T):
        print("   s=%d" % s, [round(z, 4) for z in s_cross[0, s, :, 0, 0, 0].tolist()])

    print()
    print("=> row 的 (s,t) 得分应当与 cross 的 (s,t,i=0,j=0,h=0) 完全一致")
    same = True
    for s in range(T):
        for t in range(T):
            if abs(s_row[0][s, t].item() - s_cross[0, s, t, 0, 0, 0].item()) > 1e-6:
                same = False
    print("   逐元素一致 ?", same)
    print()
    print("row   att[0] (softmax 沿 t):")
    at = s_row[0].softmax(-1)
    for i, row in enumerate(at.tolist()):
        print("   s=%d" % i, [round(z, 4) for z in row])
    print("cross att[0,:,0,0,0] (softmax 沿 t):")
    atc = s_cross[0, :, :, 0, 0, 0].softmax(-1)      # 形状 (T,T)，沿 dim0=s?
    for i, row in enumerate(atc.tolist()):
        print("   s=%d" % i, [round(z, 4) for z in row])
    print()
    print("检查 cross 的 softmax 维：s_cross 形状 (b,s,t,i,j,h)，沿 dim=1 是 s 还是 t？")
    print("  dim0=b, dim1=s, dim2=t, dim3=i, dim4=j, dim5=h")
    print("  -> softmax(1) 是沿 **s** 归一化，不是沿 t！这是错的。")
    print("  -> 正确应当 softmax(dim=2)（t 维）。")
