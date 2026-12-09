# -*- coding: utf-8 -*-
"""把 max / maxabs / mean 三个读出用具体数字摊开，并统计"谁被选中"。

maxabs 的定义（逐维、跨行、带符号取绝对值最大的那一个）：

    j* = argmax_j |x[j, i]|          j 遍历 r 行，i 是某一维
    out[i] = x[j*, i]                （取值本身，不是绝对值）

它和 max 的区别只在"选谁"：max 永远选最大的**正**值，
maxabs 选**幅度**最大的那个（可能是负的），所以没有正偏差。
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rowmodel_pg import RowTransformerPG  # noqa

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def aggr(x, mode):
    if mode == "mean":
        return x.mean(2)
    if mode == "max":
        return x.amax(dim=2)
    if mode == "maxabs":
        idx = x.abs().argmax(dim=2, keepdim=True)
        return torch.gather(x, 2, idx).squeeze(2)
    raise ValueError(mode)


def main():
    print("=" * 78)
    print("一、手工例子：r=4 行、某一维上的 4 个取值")
    print("=" * 78)
    v = torch.tensor([0.30, -0.50, 0.10, -0.20])
    print(f"  四行的同一维取值 x[:, i] = {v.tolist()}")
    print(f"  行平均                 = {v.mean().item():+.4f}")
    print(f"  取最大（max，只看正值） = {v.max().item():+.4f}   <- 选第 1 行")
    print(f"  取绝对值最大（maxabs）  = {v[v.abs().argmax()].item():+.4f}   "
          f"<- 选第 2 行（|-0.50| 最大，但值是负的）")
    print()
    print("  所以：max 永远只会选到正值，天然带一个**正的直流偏置**；")
    print("        maxabs 按幅度选，符号保留，因此没有这个偏置。")

    print()
    print("=" * 78)
    print("二、真实模型里：每个维度最后是哪一行胜出（r=8，未训练初始化）")
    print("=" * 78)
    torch.manual_seed(0)
    m = RowTransformerPG(1000, d=256, r=8, n_blocks=2, n_heads=4,
                         causal=True, readout="mean").to(DEV).eval()
    ids = torch.randint(0, 1000, (4, 32), device=DEV)
    with torch.no_grad():
        x = m.forward_rows(ids)[-1]                    # (B,T,r,d)
        z = x.reshape(-1, 8, 256).float()              # (N,8,256)
        i_max = z.argmax(2)                            # 谁被 max 选中
        i_abs = z.abs().argmax(2)                      # 谁被 maxabs 选中
        picks_max = torch.bincount(i_max.reshape(-1), minlength=8).float()
        picks_abs = torch.bincount(i_abs.reshape(-1), minlength=8).float()
        picks_max /= picks_max.sum()
        picks_abs /= picks_abs.sum()
    print(f"  {'行号':>4}{'被 max 选中比例':>18}{'被 maxabs 选中比例':>20}")
    for j in range(8):
        print(f"  {j:>4}{picks_max[j].item():>17.3f}{picks_abs[j].item():>19.3f}")
    print("  （如果所有行大致均匀被选中，说明两个算子都用到了全部行；")
    print("    如果集中在一两行，说明那个算子把矩阵塌回了单行。）")

    print()
    print("=" * 78)
    print("三、三个算子的输出差异（同一份激活上）")
    print("=" * 78)
    for mode in ("mean", "max", "maxabs"):
        o = aggr(x, mode)
        print(f"  {mode:>7}: 输出均值 {o.mean():+.5f}  "
              f"绝对值均值 {o.abs().mean():.5f}  标准差 {o.std():.5f}")
    print("  注意 max 的输出均值明显偏正（正偏差），mean/maxabs 贴近 0。")

    print()
    print("=" * 78)
    print("四、梯度：哪个算子把梯度分给了更多行")
    print("=" * 78)
    for mode in ("mean", "max", "maxabs"):
        torch.manual_seed(0)
        mm = RowTransformerPG(1000, d=256, r=8, n_blocks=2, n_heads=4,
                              causal=True, readout=mode).to(DEV)
        mm.train()
        ids2 = torch.randint(0, 1000, (4, 32), device=DEV)
        tgt = torch.randint(0, 1000, (4, 32), device=DEV)
        o = mm(ids2)
        loss = torch.nn.functional.cross_entropy(o.reshape(-1, o.shape[-1]),
                                                 tgt.reshape(-1))
        loss.backward()
        g = mm.row_emb.grad.norm(dim=-1)
        print(f"  {mode:>7}: row_emb 梯度每行范数 "
              f"{[round(float(t),4) for t in g]}  非零行数 "
              f"{int((g > 0).sum())}/8")
        del mm
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
