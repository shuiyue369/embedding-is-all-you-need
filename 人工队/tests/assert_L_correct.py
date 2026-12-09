# -*- coding: utf-8 -*-
"""验证 L 维 softmax 版本的跨行注意力。

必须成立的两条：
  1. r=1 时与"每行标准注意力"**逐元素完全相等**（这是实现正确性的硬标准）
  2. 每个 (i,j) 位置沿 t 的概率和 = 1；r>1 时输出各行确实不同
另外量一下：输出的 r 行是不是"成比例的"（这决定它有没有额外表达力）。
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rowmodel_L import BlockL, BlockRowL  # noqa

DEV = "cpu"


def cp(src, dst):
    sd, dd = src.state_dict(), dst.state_dict()
    for k in sd:
        assert k in dd and sd[k].shape == dd[k].shape, f"参数不匹配 {k}"
        dd[k] = sd[k].clone()
    dst.load_state_dict(dd)


def main():
    d, T, B, H = 256, 12, 2, 4
    ok = True
    for causal in (False, True):
        for r in (1, 4):
            torch.manual_seed(0)
            a = BlockRowL(d=d, r=r, n_heads=H)
            b = BlockL(d=d, r=r, n_heads=H)
            cp(a, b)
            x = torch.randn(B, T, r, d)
            ca = a._attn(x, causal)
            cb = b._attn(x, causal)
            diff = float((ca - cb).abs().max())
            tag = "causal" if causal else "非causal"
            if r == 1:
                good = diff < 1e-5
                ok &= good
                print(f"r=1 {tag}: _attn 最大差 = {diff:.3e}  -> "
                      f"{'OK 与标准注意力严格相等' if good else 'FAIL 不等'}")
            else:
                good = diff > 1e-4
                ok &= good
                print(f"r={r} {tag}: _attn 最大差 = {diff:.3e}  -> "
                      f"{'OK 跨行生效' if good else 'FAIL 跨行无效'}")

    print()
    print("=== 概率归一化检查 ===")
    torch.manual_seed(0)
    b = BlockL(d=d, r=4, n_heads=H)
    x = torch.randn(B, T, 4, d)
    h = b.n1(x)
    bq, bk, bv = b.row_qkv_bias.chunk(3, dim=-1)
    q = b.q(h) + bq
    k = b.k(h) + bk
    v = b.v(h) + bv
    sh = (B, T, 4, H, d // H)
    qh, kh, vh = q.view(sh), k.view(sh), v.view(sh)
    score = torch.einsum("bsihm,btjhm->bstijh", qh, kh) * d ** -0.5
    att = score.softmax(1)
    print(f"  att 形状 = {tuple(att.shape)}  (b,s,t,i,j,h)")
    print(f"  沿 t(dim=1) 求和：均值 = {float(att.sum(1).mean()):.6f}  "
          f"极差 = {float(att.sum(1).max()-att.sum(1).min()):.3e}  （应=1）")
    ctx = torch.einsum("bstijh,btjhm->bsihm", att, vh)
    z = ctx.reshape(B * T, 4, d).float()
    print()
    print("=== 输出 r 行的结构 ===")
    zc = z - z.mean(1, keepdim=True)
    print(f"  行间差异/行均值 = "
          f"{float(zc.norm(dim=-1).mean()/z.mean(1,keepdim=True).norm(dim=-1).mean()):.4f}")
    rk = torch.linalg.matrix_rank(z)
    print(f"  每个 token 输出矩阵的秩 = {sorted(rk.unique().tolist())}（上限 4）")
    # 行是否成比例：第 i 行 / 第 0 行 的比值是否常数
    ratio = z[:, 1:] / z[:, 0:1].clamp_min(1e-6)
    print(f"  第 i 行/第 0 行的比值标准差 = {float(ratio.std()):.4f}  "
          f"（接近 0 说明各行成比例、表达力受限）")
    print()
    print("总判定：", "通过 OK" if ok else "未通过 FAIL")


if __name__ == "__main__":
    main()
