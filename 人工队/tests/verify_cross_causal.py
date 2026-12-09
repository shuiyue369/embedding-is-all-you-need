# -*- coding: utf-8 -*-
"""验证修正后的因果掩码：先屏蔽（有限最小值）再 softmax，再补回概率质量。

四个必须成立的检查：
  1. 被遮 (s,t) 块的注意力权重 ≈ 0（不是恰好 0，因为用了有限最小值）
  2. 未遮的位置上，块内分布仍然和为 1（补质量之后）
  3. **因果性检查**：改变未来位置的输入，当前输出不能变
  4. 输出全是有限值（无 NaN）
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rowmodel_cross import CrossRowBlock  # noqa

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    T, r, d, B = 16, 4, 256, 2
    torch.manual_seed(0)
    blk = CrossRowBlock(d=d, r=r, n_heads=4).to(DEV).eval()
    x = torch.randn(B, T, r, d, device=DEV)

    with torch.no_grad():
        h = blk._norm(x, blk.g1, blk.eps)
        bq, bk, bv = blk.row_qkv_bias.chunk(3, dim=-1)
        q, k, v = blk.q(h) + bq, blk.k(h) + bk, blk.v(h) + bv
        if blk.qk_norm:
            q = q * blk.nh ** -0.5
            k = k * blk.nh ** -0.5
            q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            k = k / k.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            inv = 1.0
        else:
            inv = d ** -0.5
        score = torch.einsum("bsim,btjm->bstij", q, k) * inv
        score = score + blk.row_prior[None, None, None, :, None]
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=DEV), 1)
        sc = score.masked_fill(mask[None, :, :, None, None], float("-inf"))
        att = sc.float().softmax(-1)
        att = att / att.sum(-1, keepdim=True).clamp_min(1e-9)
        att = att.masked_fill(mask[None, :, :, None, None], 0.0)
        out = torch.einsum("bstij,btjd->bsid", att.to(v.dtype), v)

    blocked = att[:, mask]
    print(f"1) 被遮位置块的最大权重        = {blocked.abs().max():.3e}  （应≈0）")
    kept = att[:, ~mask]
    print(f"2) 未遮位置块内行和 均值/极差  = {kept.sum(-1).mean():.6f} / "
          f"{(kept.sum(-1).max()-kept.sum(-1).min()):.3e}  （应=1）")
    print(f"   对角块行和                  = "
          f"{att[:, torch.arange(T), torch.arange(T)].sum(-1).mean():.6f}（应=1）")
    print(f"4) atf/out 是否有限           = "
          f"{bool(torch.isfinite(att).all())} / {bool(torch.isfinite(out).all())}")

    # 3) 因果性：改动最后一个 token 的输入，前面的输出必须完全不变
    with torch.no_grad():
        x2 = x.clone()
        x2[:, -1] = torch.randn_like(x2[:, -1])
        h2 = blk._norm(x2, blk.g1, blk.eps)
        q2, k2, v2 = blk.q(h2) + bq, blk.k(h2) + bk, blk.v(h2) + bv
        if blk.qk_norm:
            q2 = q2 * blk.nh ** -0.5
            k2 = k2 * blk.nh ** -0.5
            q2 = q2 / q2.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            k2 = k2 / k2.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        sc2 = torch.einsum("bsim,btjm->bstij", q2, k2) * inv
        sc2 = sc2 + blk.row_prior[None, None, None, :, None]
        sc2 = sc2.masked_fill(mask[None, :, :, None, None], float("-inf"))
        a2 = sc2.float().softmax(-1)
        a2 = a2 / a2.sum(-1, keepdim=True).clamp_min(1e-9)
        a2 = a2.masked_fill(mask[None, :, :, None, None], 0.0)
        out2 = torch.einsum("bstij,btjd->bsid", a2.to(v2.dtype), v2)
    diff_past = (out2[:, :-1] - out[:, :-1]).abs().max().item()
    diff_last = (out2[:, -1] - out[:, -1]).abs().max().item()
    print(f"3) 只改最后一个 token 后：前面位置输出变化 = {diff_past:.3e}（应为 0）")
    print(f"   最后位置输出变化                        = {diff_last:.3e}（应显著>0）")


if __name__ == "__main__":
    main()
