# -*- coding: utf-8 -*-
"""验证因果掩码的作用方式：L×L 上取右上角，被遮的位置**整块 r×r 清零**。

做法（也是模型里的实现）：
  1. score[s,t,i,j] = Σ_m Q[s,i,m]·K[t,j,m] / sqrt(d)      # 每个 token 对一个 r×r 块
  2. 先对 j（行维）做 softmax -> 每个 (s,t,i) 一个概率分布，和为 1
  3. 在 L×L 上取 mask = triu(..., 1)（右上角）
     att[s,t,:,:] = 0 当 s > t                             # 整块清零
  4. out[s,i] = Σ_t Σ_j att[s,t,i,j]·V[t,j]
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    T, r, d, B = 8, 4, 256, 1
    torch.manual_seed(0)
    q = torch.randn(B, T, r, d, device=DEV)
    k = torch.randn(B, T, r, d, device=DEV)
    v = torch.randn(B, T, r, d, device=DEV)
    score = torch.einsum("bsim,btjm->bstij", q, k) * d ** -0.5
    print(f"score 形状        = {tuple(score.shape)}   (B, s, t, i, j)")
    att = score.float().softmax(-1)
    print(f"softmax(沿 j) 后：每块(i)的行和 = {att.sum(-1).mean():.6f}（应为 1）")

    mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=DEV), 1)
    print(f"\n掩码 = triu(ones({T},{T}), 1)（右上角），True 的个数 = {int(mask.sum())}")
    print("掩码表（X = 整块被清零）：")
    for s in range(T):
        print("   s=%d  " % s + " ".join("X" if mask[s, t] else "." for t in range(T)))

    att_m = att.masked_fill(mask[None, :, :, None, None], 0.0)
    # 验证 1：被遮的 (s,t) 上，整个 r×r 块都必须是 0
    blocked = att_m[:, mask]                     # (B, n_masked, r, r)
    print(f"\n被遮位置的块：全为 0 ? {bool((blocked == 0).all())}"
          f"   最大绝对值 = {blocked.abs().max():.1e}")
    # 验证 2：没被遮的 (s,t) 上，块内仍然是一个和为 1 的分布
    kept = att_m[:, ~mask]
    print(f"未遮位置的块：块内行和是否仍为 1 ? "
          f"{bool(torch.allclose(kept.sum(-1), torch.ones_like(kept.sum(-1)), atol=1e-5))}"
          f"   均值 = {kept.sum(-1).mean():.6f}")
    # 验证 3：对角线上的块（s=t）必须是完整的（允许自己看自己）
    diag = att_m[:, torch.arange(T), torch.arange(T)]
    print(f"对角块 (s=t)：行和 = {diag.sum(-1).mean():.6f}（应为 1，说明自己看自己没被遮）")

    out = torch.einsum("bstij,btjd->bsid", att_m.to(v.dtype), v)
    print(f"\nout 形状 = {tuple(out.shape)}   (B, s, i, d) = L×r×d ✓")
    print(f"out 有限 ? {bool(torch.isfinite(out).all())}")

    # 验证 4：把它和"先清零再 softmax"对比，说明顺序为什么必须是"先 softmax 再清零"
    bad = score.masked_fill(mask[None, :, :, None, None], float("-inf")).softmax(-1)
    print(f"\n若先置 -inf 再 softmax：NaN 比例 = "
          f"{torch.isnan(bad).float().mean():.4f}  <- 这就是之前 NaN 的原因")


if __name__ == "__main__":
    main()
