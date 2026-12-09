# -*- coding: utf-8 -*-
"""读出头的设计空间：r×d 的语义矩阵，怎么变成一个词表上的概率分布？

先把当前实现的事实钉死：
    logits = Σ_i (x_i @ E^T)  ==  (Σ_i x_i) @ E^T  ==  (r · mean_i(x_i)) @ E^T
也就是"逐行投影再相加"**恒等于**"先平均再投影"，
矩阵的 r 行里只有"行平均"这一个方向进入了词表。

所以要真正用上矩阵，读出头必须**不是线性地对行求和**。可选方案（参数量都算给你）：

  A. sum/mean        : 逐行投影后相加 / 先平均再投影        —— 现状，等价
  B. perrow_learned  : 每行各自的 logits 用可学权重加权求和  —— r 个参数
                       （注意：线性加权仍然等价于"先加权平均再投影"，行还是被压成一条）
  C. flatten_lowrank : 把 r×d 摊平，用低秩 WL(rd→d) 再投影  —— r·d² + (d·V, 权重绑定)
  D. flatten_full    : 把 r×d 摊平，直接线性映到 V          —— r·d·V
  E. attn_bias_rows  : 每个 (词, 行) 对有一个偏置，逐行 logits 加权后再求和
                       —— r·V（最省，且保留"行"在输出层的独立身份）
  F. slot            : 先把每行各自池化成一个标量（可学 query），拼成 r 维再投到 V
                       —— r·d + r·V

本文件的 main() 负责：把当前实现里"sum == mean"这个恒等式用数值证明，
并把各方案的参数量算出来（纯解析，不训练）。
"""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main():
    from rowmodel import RowTransformer  # noqa
    DEV = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={DEV}\n")

    print("=" * 78)
    print("一、数值验证：'逐行投影再相加' 是否恒等于 '先平均再投影'")
    print("=" * 78)
    for r in (2, 8, 16):
        torch.manual_seed(0)
        m = RowTransformer(1000, d=256, r=r, n_blocks=2, n_heads=4,
                           causal=True, readout_scale="none").to(DEV).eval()
        ids = torch.randint(0, 1000, (4, 32), device=DEV)
        with torch.no_grad():
            x = m.tok(ids)[:, :, None, :] + (m.row_emb * r ** -0.5)[None, None]
            for blk in m.blocks:
                x = blk(x, causal=True)
            x = m.tok.weight.new_zeros(1)  # 占位
            from rowmodel import RowBlock
            x = m.tok(ids)[:, :, None, :] + (m.row_emb * r ** -0.5)[None, None]
            for blk in m.blocks:
                x = blk(x, causal=True)
            x = RowBlock._rms(x, m.gf, m.eps)               # (B,T,r,d)
            E = m.tok.weight
            a = torch.einsum("btrd,vd->btrv", x, E).sum(2)   # 逐行投影后相加
            b = (x.mean(2) * r) @ E.t()                      # 先平均再投影（×r）
            d = (a - b).abs().max().item()
        print(f"  r={r:>2}: max|逐行相加 - (r×平均)投影| = {d:.3e}  "
              f"-> {'恒等（证明成立）' if d < 1e-3 else '不相等'}")

    print()
    print("=" * 78)
    print("二、各种读出头的参数量（d=256, V=1000, 权重绑定）")
    print("=" * 78)
    print(f"  {'方案':<20}{'参数量':>14}  说明")
    V, d = 1000, 256
    rows = []
    for r in (1, 2, 4, 8, 16):
        a = 0
        b = r
        c = r * d * d
        dd = r * d * V
        e = r * V
        f = r * d + r * V
        rows.append((r, a, b, c, dd, e, f))
    print(f"  {'r':>3} | {'sum/mean':>10}{'perrow_learned':>16}"
          f"{'flatten_lowrank':>17}{'flatten_full':>14}{'attn_rows_bias':>16}")
    for r, a, b, c, dd, e, f in rows:
        print(f"  {r:>3} | {a:>10,}{b:>16,}{c:>17,}{dd:>14,}{e:>16,}")
    print("\n  注：sum/mean 为 0（权重绑定下逐行投影不需要新参数）；")
    print("      flatten_lowrank = r·d²（把 r×d 压回 d 的那一个矩阵）；")
    print("      flatten_full = r·d·V（直接映到词表，最贵但最通用）；")
    print("      attn_rows_bias = r·V（每个字、每一行一个偏置，可学出'哪一行管哪类字'）。")


if __name__ == "__main__":
    main()
