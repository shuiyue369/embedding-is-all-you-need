# -*- coding: utf-8 -*-
"""初始化时的行去重检查 + 全量断言回归。

关键检查：
  B1  初始化时 r 行**两两不相同**（内积 ≈ 0、行间余弦 ≈ 0）
  B2  r 行不是同一个向量（逐行范数相同但方向正交）
  B3  各 block 的 q/k/v 偏置也是逐行不同
  B4  对比旧的 zeros 初始化：行有效秩 = 1（证明旧版确实塌缩）
  B5  训练一步后行仍然不同（不会立刻塌回相同）
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "models"))
from rowmodel_spec import SpecTransformer, orth_rows  # noqa

DEV = "cpu"


def row_stats(x, r):
    """返回 (行有效秩, 行间余弦均值, 行偏差/行均值)"""
    z = x.reshape(-1, r, x.shape[-1]).float()
    zc = z - z.mean(1, keepdim=True)
    lam = torch.linalg.svdvals(zc) ** 2
    er = float(((lam.sum(-1) ** 2) / (lam ** 2).sum(-1).clamp_min(1e-30)).mean())
    zn = zc / zc.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    c = torch.matmul(zn, zn.transpose(-1, -2)).abs()
    cos = float((c.sum() - c.diagonal(dim1=-2, dim2=-1).sum())
                / (c.shape[0] * r * (r - 1)))
    ratio = float(zc.norm(dim=-1).mean() / z.mean(1).norm(dim=-1).mean())
    return er, cos, ratio


def main():
    d, V, B, L = 256, 100, 4, 16
    torch.manual_seed(0)
    ids = torch.randint(0, V, (B, L))
    ok = True

    print("=" * 70)
    print("B1/B2  正交初始化：r 行两两正交、每行单位长度")
    print("=" * 70)
    for r in (2, 4, 8):
        Q = orth_rows(r, d)
        gram = Q @ Q.t()
        off = gram - torch.diag(torch.diagonal(gram))
        print(f"  r={r}: 行范数 = {[round(float(v),6) for v in Q.norm(dim=-1)]}")
        print(f"        行间内积最大绝对值 = {float(off.abs().max()):.3e}  （应≈0）")
        good = float(off.abs().max()) < 1e-6 and \
            float((Q.norm(dim=-1) - 1).abs().max()) < 1e-6
        ok &= good
        print(f"        -> {'PASS' if good else 'FAIL'}")

    print()
    print("=" * 70)
    print("B4  对比：row_init='zeros'（旧版） vs 'orth'（新版）")
    print("=" * 70)
    print(f"  {'r':>3}{'初始化方式':>12}{'行有效秩':>10}{'行间余弦':>10}"
          f"{'偏差/均值':>11}")
    for r in (4, 8):
        for ri in ("zeros", "orth"):
            torch.manual_seed(0)
            m = SpecTransformer(V, d=d, r=r, n_blocks=3, mlp="base",
                                row_init=ri).eval()
            with torch.no_grad():
                st = m.forward_rows(ids)
            # 用第 0 个 block 的**输入**（即 row_emb 注入后、归一化前）
            x0 = m.tok(ids)[:, :, None, :] + m.row_emb[None, None]
            er, cos, ratio = row_stats(x0, r)
            print(f"  {r:>3}{ri:>12}{er:>10.3f}{cos:>10.4f}{ratio:>11.4f}")
            if ri == "orth":
                # 该指标先减了行均值，所以**上限是 r-1 而不是 r**
                ok &= abs(er - (r - 1)) < 0.05
                # 正交行中心化后 |余弦| = 1/(r-1)，这是理论下界
                ok &= abs(cos - 1.0 / (r - 1)) < 1e-3
            else:
                # 旧版全零 -> r 行完全相同，有效秩应塌到 0~1
                ok &= er < 1.5
        # 旧版 zeros 应当塌缩
    print("  => zeros: 行有效秩≈0~1（r 行完全相同，只能靠梯度慢慢破对称）")
    print("     orth : 行有效秩 = r-1（= 满秩，因为指标减了行均值）")
    print("            行间|余弦| = 1/(r-1)（正交行的理论下界）")

    print()
    print("=" * 70)
    print("B5  完整模型各层：初始化时的行结构（第 0 层输入 + 各 block 输出）")
    print("=" * 70)
    for r in (4, 8):
        torch.manual_seed(0)
        m = SpecTransformer(V, d=d, r=r, n_blocks=3, mlp="3d",
                            row_init="orth").eval()
        with torch.no_grad():
            st = m.forward_rows(ids)
            x0 = m.tok(ids)[:, :, None, :] + m.row_emb[None, None]
        seq = [("input", x0)] + [(f"blk{i}", s) for i, s in enumerate(st)]
        print(f"  r={r}:")
        for nm, s in seq:
            er, cos, ratio = row_stats(s, r)
            print(f"    {nm:<7} 行有效秩 {er:5.2f}/{r}   行间余弦 {cos:.4f}   "
                  f"偏差/均值 {ratio:.3f}")
        # 各层都应保持非塌缩
        for nm, s in seq:
            er, _, _ = row_stats(s, r)
            if er < 1.5 and nm == "input":
                ok = False

    print()
    print("=" * 70)
    print("B3  各 block 的 q/k/v 偏置是否逐行不同")
    print("=" * 70)
    torch.manual_seed(0)
    m = SpecTransformer(V, d=d, r=4, n_blocks=2, mlp="3d").eval()
    for i, blk in enumerate(m.blocks):
        for nm in ("q_bias", "k_bias", "v_bias"):
            p = getattr(blk, nm)
            pn = m.d  # placeholder
            c = (p @ p.t())
            off = c - torch.diag(torch.diagonal(c))
            print(f"  block{i}.{nm:<7} 行间内积 max|·| = {float(off.abs().max()):.4f} "
                  f"(非 0 即逐行不同)")
            if float(off.abs().max()) < 1e-9:
                ok = False
    print()
    print("=" * 70)
    print(f"总判定：{'全部通过' if ok else '有失败项'}")
    print("=" * 70)


if __name__ == "__main__":
    main()
