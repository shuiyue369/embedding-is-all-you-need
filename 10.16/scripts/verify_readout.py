# -*- coding: utf-8 -*-
"""验证四种读出方式到底是不是不同的函数（用同一个 backbone 权重、同样的输入）。

如果四种读出的输出在同一个 state 上就完全相同，那说明"压回向量"这一步
确实什么都没丢（因为行之间本来就几乎相同）；
如果不同，那就要看它们各自训练之后能不能拉开差距。
"""
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rowmodel_pg import RowTransformerPG  # noqa

DEV = "cuda" if torch.cuda.is_available() else "cpu"
V, r, d, T, B = 1000, 8, 256, 64, 8


def main():
    torch.manual_seed(0)
    ids = torch.randint(0, V, (B, T), device=DEV)
    outs = {}
    for ro in ("sum", "mean", "learned", "attn"):
        torch.manual_seed(0)
        m = RowTransformerPG(V, d=d, r=r, n_blocks=2, n_heads=4, causal=True,
                             readout=ro).to(DEV).eval()
        with torch.no_grad():
            st = m.forward_rows(ids)
            x = m._row_aggregate(st[-1])
            lg = torch.einsum("btd,vd->btv", x, m.tok.weight)
        outs[ro] = {"hidden": x.clone(), "logits": lg.clone()}
        extra = ""
        if ro == "learned":
            extra = f" row_w={m.row_w.tolist()[:4]} softmax={m.row_w.softmax(0)[:4].tolist()}"
        if ro == "attn":
            q = m.row_q
            lg2 = torch.einsum("btrd,d->btr", st[-1], q) * d ** -0.5
            w = lg2.float().softmax(-1)
            extra = (f" attn 权重: min={w.min():.5f} max={w.max():.5f} "
                     f"std={w.std():.5f}（均匀=1/r={1/r:.5f}）")
        print(f"{ro:>8}: 聚合后 |x| 均值={x.abs().mean():.6f} "
              f"logits 均值={lg.mean():.6f}{extra}")

    print("\n两两比较聚合后的表示（同一个 backbone 权重，逐元素最大差）：")
    names = list(outs)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = outs[names[i]]["hidden"], outs[names[j]]["hidden"]
            print(f"  {names[i]:>8} vs {names[j]:<8}: max|x_a-x_b|={ (a-b).abs().max():.6e} "
                  f"相对={((a-b).abs().max()/a.abs().max()).item():.3e}")

    # 关键：行之间到底差多少（在倒数第二层的表示上）
    with torch.no_grad():
        torch.manual_seed(0)
        m = RowTransformerPG(V, d=d, r=r, n_blocks=2, n_heads=4, causal=True,
                             readout="sum").to(DEV).eval()
        st = m.forward_rows(ids)
        z = st[-1]
        zc = z - z.mean(2, keepdim=True)
        print(f"\n行间差异：|z - 行均值| / |行均值| = "
              f"{(zc.norm(dim=-1).mean()/z.mean(2,keepdim=True).norm(dim=-1).mean()).item():.4f}")
        print(f"逐行 256 维向量的两两余弦（绝对值平均）= ", end="")
        zn = zc / zc.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        c = torch.matmul(zn, zn.transpose(-1, -2)).abs()
        print(f"{((c.sum() - c.diagonal(dim1=-2,dim2=-1).sum())/(c.shape[0]*r*(r-1))).item():.4f}")


if __name__ == "__main__":
    main()
