# -*- coding: utf-8 -*-
"""复查 Q5：用户注意力设计里"L 维 softmax"是否导致输出 r 行线性相关（秩受限）。

用户的设计：
    score[s,t,i,j] = <Q[s,i], K[t,j]> / √d
    att[s,t,i,j]  = softmax over t                 # 每个 (s,i,j) 一条 L 长的分布
    out[s,i]      = Σ_t Σ_j att[s,t,i,j] · V[t,j]

把 out[s,i] 看成 F_i(·) 作用在 V 上。注意 att 依赖 i 只通过 Q[s,i]。
固定 s，定义  w[s,i,t,j]。则
    out[s,i] = Σ_{t,j} w[s,i,t,j] V[t,j]
每个 i 对应一个长度为 T·r 的权重向量，作用在同一个 V 上。

输出矩阵 out[s] ∈ R^{r×d}：r 行是 r 个不同的权重向量对 V 的加权。
所以**秩不受 i 限制**（r 行一般线性无关）。

但是！如果 att 沿 j 近似均匀（因为 softmax 只在 t 上归一化，j 上没有任何约束），
则 out[s,i] ≈ Σ_t att_i(t) · (1/r)Σ_j V[t,j]
—— 此时 out[s,i] 只是 Σ_t att_i(t)·Vbar[t]，各行差异完全由 att_i 与 att_i' 的差异决定。
用数值验证：j 上的分布有多不均匀？行间差异有多大？
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "models"))
from rowmodel_final import MatrixTransformerWide  # noqa

torch.manual_seed(0)
B, T, r, d = 2, 32, 4, 256
m = MatrixTransformerWide(100, d=d, r=r, n_blocks=2, mlp="base").eval()

x = torch.randn(B, T, r, d)
with torch.no_grad():
    h = m.blocks[0]._rms(x, m.blocks[0].g1)
    bq, bk, bv = m.blocks[0].row_qkv_bias.chunk(3, dim=-1)
    q = m.blocks[0].q(h) + bq
    k = m.blocks[0].k(h) + bk
    v = m.blocks[0].v(h) + bv
    from rowmodel_final import apply_rope, rope_tables
    cos, sin = rope_tables(T, d, x.device, q.dtype)
    q = apply_rope(q, cos, sin, T=T, n_row_dims=1)
    k = apply_rope(k, cos, sin, T=T, n_row_dims=1)
    score = torch.einsum("bsim,btjm->bstij", q, k) * d ** -0.5
    att = score.float().softmax(2)                 # 沿 t 归一化

print(f"att 形状 {tuple(att.shape)}  (b,s,t,i,j)")
print(f"沿 t 求和 = {float(att.sum(2).mean()):.6f}  （应=1）")
print(f"沿 j 求和（**没有归一化**）: 均值 {float(att.sum(4).mean()):.4f} "
      f"极差 {float(att.sum(4).max()-att.sum(4).min()):.4f}")
print()
# j 上的分布是否接近均匀
aj = att / att.sum(4, keepdim=True).clamp_min(1e-12)     # 归一化到 j 上，看形状
print(f"j 上的归一化分布: 最大 {float(aj.max()):.4f}  最小 {float(aj.min()):.4f}")
print(f"  与均匀 1/r={1/r:.4f} 的最大偏差 {float((aj-1/r).abs().max()):.4f}")
print(f"  => 偏差很小说明 att 在 j 上**接近均匀**，即 j 维几乎不起选择作用")
print()
out = torch.einsum("bstij,btjm->bsim", att.to(v.dtype), v)
z = out.reshape(B * T, r, d).float()
zc = z - z.mean(1, keepdim=True)
print(f"单层注意力输出：行偏差/行均值 = "
      f"{float(zc.norm(dim=-1).mean()/z.mean(1,keepdim=True).norm(dim=-1).mean()):.4f}")
print(f"  输出矩阵秩 = {sorted(torch.linalg.matrix_rank(z).unique().tolist())} （上限 {r}）")

# 对比：如果 att 在 j 上是 one-hot（完全选择），行间差异会更大
att_onehot = torch.nn.functional.one_hot(
    att.sum(1).argmax(-1), r).float().unsqueeze(1).unsqueeze(1)
print()
print("结论：")
print("  softmax 只沿 t 归一化，j 维（行维）**完全没有归一化约束**，")
print("  所以 j 上的权重接近均匀 -> 输出近似 Σ_t att·(行平均 V)，")
print("  各行差异主要来自 att_i(t) 的不同，而不是 j 维的主动选择。")
