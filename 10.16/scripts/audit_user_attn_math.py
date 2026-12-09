# -*- coding: utf-8 -*-
"""把用户描述的注意力做严格数学检验。

用户描述："Q×K的转置（记得除以根号d），理论上会产生一个L×L的矩阵，
里面的每一个参数都是 r×r 的得分，然后呢，我希望这个 r×r 的矩阵，
每一个位置，对同一行的相同位置做 softmax，这样最后我们得到的注意力总得分，
是一个 L×r×r 的得分矩阵，我们再乘以 V，V 是 r×d 的，
最后应当得出一个 L×r×d 的输出"

按字面实现：softmax 作用在 **j（输入行）维**，对每个 (token对, 输出行 i) 归一化：
    att[s,t,i,j] = softmax_j( score[s,t,i,j] )
    out[s,i] = Σ_t Σ_j att[s,t,i,j] · V[t,j]

然后检验：out 在 i 这个维度上还有没有自由度？
即 r 行输出是不是线性相关（秩是多少）。
"""
import torch
import torch.nn.functional as F

torch.manual_seed(0)
T, r, d, B = 16, 4, 64, 2
q = torch.randn(B, T, r, d)
k = torch.randn(B, T, r, d)
v = torch.randn(B, T, r, d)
scale = d ** -0.5

# score[b,s,t,i,j] = Σ_m q[b,s,i,m]·k[b,t,j,m] * scale
score = torch.einsum("bsim,btjm->bstij", q, k) * scale
print("score 形状", tuple(score.shape), " (B,s,t,i,j)")

# ---- 按字面：softmax 在 j 维（输入行）上，每个 (s,t,i) 一条分布 ----
att = score.softmax(-1)
print("att 形状", tuple(att.shape),
      " 每个 (b,s,t,i) 的分布和 =", round(float(att.sum(-1).mean()), 6))
out = torch.einsum("bstij,btjd->bsid", att, v)
print("out 形状", tuple(out.shape), " (B,s,i,d) = L×r×d OK")
print()

# 关键检验：out 在 i 维上的秩
print("=== 检验：out 在 i（行）维上的秩 ===")
row_dim_rank = torch.linalg.matrix_rank(out.reshape(B * T, r, d).float())
print(f"  每个 token 的 r×d 输出矩阵的秩 = {row_dim_rank.unique().tolist()}（上限 {min(r,d)}）")
# 更直接：看输出行之间是不是成比例
o = out.reshape(B * T, r, d).float()
# 把第 0 行当作基准，第 i 行应当是它的倍数
ratio = (o[:, 1:] / o[:, 0:1].clamp_min(1e-9))
print(f"  第 i 行 / 第 0 行的逐元素比值：均值={ratio.mean():.4f} "
      f"标准差={ratio.std():.4f}  最大偏差={ (ratio - ratio.mean(-1,keepdim=True)).abs().max():.4f}")
print("  （如果比值是常数，说明各行严格成比例 -> 秩 1）")
print()

# ---- 数学上验证：按字面算，out 等价于 Q @ (K^T V) 的一个加权和 ----
# out[s,i] = Σ_t Σ_j softmax_j(...) V[t,j]
# 由于 softmax 沿 j 归一，Σ_j att[s,t,i,j] = 1；而 score[s,t,i,j] 依赖 i 只通过 Q[s,i]
print("=== 解析检验 ===")
KtV = torch.einsum("tbjd,btje->bde", k.reshape(B, T, -1).reshape(B, T, r, d), v)  # (B,r,d) 近似
# 更严格：att[s,t,i,:] 是 score[s,t,i,:] 的 softmax，而 score[s,t,i,j] = <Q[s,i], K[t,j]>*scale
# 所以 out[s,i] = Σ_t Σ_j exp(<Q[s,i],K[t,j]>*scale) V[t,j] / Σ_j exp(<Q[s,i],K[t,j]>*scale)
# 当 scale 很小或 K 各项接近时，att approx 1/r，此时 out[s,i] approx (1/r)Σ_t Σ_j V[t,j]，与 i 完全无关
print("  推导：out[s,i] = Σ_t Σ_j softmax_j(<Q[s,i],K[t,j]>·scale)·V[t,j]")
print("  当 att 接近均匀（1/r）时：out[s,i] approx (1/r)·Σ_t Σ_j V[t,j]  --> 与 i 完全无关")
print("  当 att 不均匀时：out[s,i] 是 V 的一个加权和，权重沿 j 归一")
print(f"  实测 att 与均匀 1/r={1/r} 的最大偏差 = {(att-1/r).abs().max():.6f}")
print(f"  实测 out 行间差异 / 行均值 = "
      f"{((o-o.mean(1,keepdim=True)).norm(dim=-1).mean()/o.mean(1,keepdim=True).norm(dim=-1).mean()):.6f}")
