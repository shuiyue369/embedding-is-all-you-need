# -*- coding: utf-8 -*-
"""检验：若 Q 与 K 共用同一投影矩阵（QQV 方案），注意力得分是否对称。"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "models"))

import torch

from rowmodel_spec import SpecBlock

torch.manual_seed(0)
B, L, d, r = 2, 16, 64, 3
blk = SpecBlock(d=d, r=r, mlp_ratio=4, dropout=0.0, norm="row", mlp="3d",
                j_mode="sqrt", rope=False).double()


def asym(block):
    h = block.n1(torch.randn(B, L, r, d, dtype=torch.double))
    q = block.q(h) + block.q_bias
    k = block.k(h) + block.k_bias
    s = torch.einsum("bsim,btjm->bstij", q, k)
    return (s - s.transpose(1, 2).transpose(3, 4)).abs().max().item(), s.abs().max().item()


print("检验：Q 与 K 共用同一个 W 时，score[s,t,i,j] 是否等于 score[t,s,j,i]")
print()

# (1) 共用 W，且两套逐行偏置都为 0
with torch.no_grad():
    blk.k.weight.copy_(blk.q.weight)
    blk.q_bias.zero_()
    blk.k_bias.zero_()
a1, s1 = asym(blk)
verdict1 = "完全对称" if a1 < 1e-12 else "不对称"
print(f"  (1) 偏置都为 0         : 最大非对称量 {a1:.3e}  -> {verdict1}")

# (2) 共用 W，但保留各自不同的逐行偏置
with torch.no_grad():
    blk.k.weight.copy_(blk.q.weight)
    blk.q_bias.normal_(0, 0.1)
    blk.k_bias.normal_(0, 0.1)
a2, s2 = asym(blk)
print(f"  (2) 保留不同的逐行偏置 : 最大非对称量 {a2:.3e}  "
      f"相对幅度 {a2/max(s2,1e-12)*100:.1f}%")

# (3) 对照：W 不共用（当前实现）
with torch.no_grad():
    blk.k.weight.normal_(0, d ** -0.5)
a3, s3 = asym(blk)
print(f"  (3) 对照：W 不共用     : 最大非对称量 {a3:.3e}  "
      f"相对幅度 {a3/max(s3,1e-12)*100:.1f}%")

print()
print("结论：")
print("  - 共用 W 且无偏置 -> score 严格对称（s,t 与 i,j 同时转置相等），方向性信息丢失")
print("  - 但 r 维引入的逐行偏置 q_bias/k_bias 会重新引入非对称性，所以不是完全退化")
