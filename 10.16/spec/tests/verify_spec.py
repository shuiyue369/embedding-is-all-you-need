# -*- coding: utf-8 -*-
"""把用户设计的每一条变成可执行断言。

断言清单：
 A1  score 形状是 (B, L, L, r, r)  —— L×L 个矩阵，每个 r×r
 A2  对固定 (i,j)，L 个得分的 softmax 之和 = 1（沿 t 归一化）
 A3  沿 i、沿 j **都不归一化**（这是设计的直接后果，须确认）
 A4  out 形状 (B, L, r, d)
 A5  因果性：只改未来 token，过去位置的输出必须完全不变
 A6  r=1 时与"标准单头注意力"逐元素相等（同一归一化口径下）
 A7  MLP 不跨 token：改任意一个 token，其它 token 的 MLP 输出必须不变
 A8  输出量级随 r 变化的程度（j 维求和的后果，须量化）
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "models"))
from rowmodel_spec import (SpecBlock, SpecTransformer,  # noqa
                          apply_rope, rope_tables)

DEV = "cpu"


def head(t):
    print()
    print("=" * 70)
    print(t)
    print("=" * 70)


def main():
    torch.manual_seed(0)
    B, L, r, d = 2, 12, 4, 64
    blk = SpecBlock(d=d, r=r, mlp="3d").eval()
    x = torch.randn(B, L, r, d)
    ok = True

    # 先把 att 拿出来看
    h = blk.n1(x)
    q = blk.q(h) + blk.q_bias
    k = blk.k(h) + blk.k_bias
    v = blk.v(h) + blk.v_bias
    cos, sin = rope_tables(L, d, DEV, q.dtype)
    q = apply_rope(q, cos, sin, T=L, n_row_dims=1)
    k = apply_rope(k, cos, sin, T=L, n_row_dims=1)
    score = torch.einsum("bsim,btjm->bstij", q, k) * d ** -0.5
    att = score.float().softmax(2)

    head("A1  score 形状 = (B,L,L,r,r)")
    print(f"  实际 {tuple(score.shape)}   期望 {(B, L, L, r, r)}")
    a1 = tuple(score.shape) == (B, L, L, r, r)
    ok &= a1
    print(f"  -> {'PASS' if a1 else 'FAIL'}")

    head("A2  对固定 (i,j)，沿 t 的 softmax 之和 = 1")
    s_over_t = att.sum(2)                       # (B,L,r,r) -> 每个 s 上的 (i,j)
    print(f"  求和结果：均值 {float(s_over_t.mean()):.8f}  "
          f"极差 {float(s_over_t.max()-s_over_t.min()):.2e}")
    a2 = abs(float(s_over_t.mean()) - 1.0) < 1e-6 and \
        float(s_over_t.max() - s_over_t.min()) < 1e-5
    ok &= a2
    print(f"  -> {'PASS' if a2 else 'FAIL'}")

    head("A3  沿 i、沿 j 不归一化（设计的直接后果）")
    si = att.sum(3)                             # 沿 i
    sj = att.sum(4)                             # 沿 j
    print(f"  沿 i 求和: 均值 {float(si.mean()):.4f}（若归一化应=1，实际自由）")
    print(f"  沿 j 求和: 均值 {float(sj.mean()):.4f}  极差 "
          f"{float(sj.max()-sj.min()):.4f}")
    print("  -> 设计如此：只在 L 维归一化，i/j 维不归一化")

    head("A4  out 形状 = (B,L,r,d)")
    out = torch.einsum("bstij,btjm->bsim", att, v)
    print(f"  实际 {tuple(out.shape)}   期望 {(B, L, r, d)}")
    a4 = tuple(out.shape) == (B, L, r, d)
    ok &= a4
    print(f"  -> {'PASS' if a4 else 'FAIL'}")

    head("A5  因果性：只改未来 token，过去输出必须不变")
    with torch.no_grad():
        y_full = blk.attn(x, causal=True)
        x2 = x.clone()
        x2[:, -1] = torch.randn_like(x2[:, -1])
        y_mod = blk.attn(x2, causal=True)
    dpast = float((y_full[:, :-1] - y_mod[:, :-1]).abs().max())
    dlast = float((y_full[:, -1] - y_mod[:, -1]).abs().max())
    print(f"  改动最后一个 token 后：")
    print(f"    过去位置输出变化 = {dpast:.3e}   （必须 = 0）")
    print(f"    最后位置输出变化 = {dlast:.3e}   （必须 > 0）")
    a5 = dpast < 1e-6 and dlast > 1e-3
    ok &= a5
    print(f"  -> {'PASS' if a5 else 'FAIL'}")

    head("A6  r=1 时与标准单头注意力逐元素相等")
    qw = torch.randn(d, d) * d ** -0.5
    kw = torch.randn(d, d) * d ** -0.5
    vw = torch.randn(d, d) * d ** -0.5
    x1 = torch.randn(B, L, d)
    hh = x1                                  # 归一化后的输入（共用）
    cos, sin = rope_tables(L, d, DEV, torch.float32)
    qs = apply_rope(hh @ qw.t(), cos, sin, T=L, n_row_dims=0)
    ks = apply_rope(hh @ kw.t(), cos, sin, T=L, n_row_dims=0)
    vs = hh @ vw.t()
    sc = torch.matmul(qs, ks.transpose(-1, -2)) * d ** -0.5
    out_std = torch.matmul(sc.softmax(-1), vs)          # (B,L,d)
    xr = hh[:, :, None, :]
    qr = apply_rope(xr @ qw.t(), cos, sin, T=L, n_row_dims=1)
    kr = apply_rope(xr @ kw.t(), cos, sin, T=L, n_row_dims=1)
    vr = xr @ vw.t()
    scr = torch.einsum("bsim,btjm->bstij", qr, kr) * d ** -0.5
    out_mat = torch.einsum("bstij,btjm->bsim", scr.softmax(2), vr)[:, :, 0, :]
    diff = float((out_std - out_mat).abs().max())
    rel = diff / max(1e-9, float(out_std.abs().max()))
    print(f"  最大差 {diff:.3e}   相对差 {rel:.3e}")
    a6 = rel < 1e-5
    ok &= a6
    print(f"  -> {'PASS' if a6 else 'FAIL'}  （r=1 时两者同构）")

    head("A7  MLP 不跨 token")
    blk2 = SpecBlock(d=d, r=r, mlp="3d").eval()
    # fc2 是零初始化（残差块起点为恒等），会让 MLP 输出恒为 0 -> 0==0 假通过。
    # 这里先把它设成随机权重，才能真正检验"是否跨 token"。
    with torch.no_grad():
        blk2.fc2.weight.normal_(std=d ** -0.5)
    with torch.no_grad():
        m1 = blk2.mlp(x)
        x3 = x.clone()
        x3[:, 5] = torch.randn_like(x3[:, 5])     # 只改第 5 个 token
        m2 = blk2.mlp(x3)
    d_other = float((m1[:, :5] - m2[:, :5]).abs().max())
    d_self = float((m1[:, 5] - m2[:, 5]).abs().max())
    print(f"  只改第 5 个 token 后：")
    print(f"    其它 token 的 MLP 输出变化 = {d_other:.3e}   （必须 = 0）")
    print(f"    第 5 个 token 输出变化     = {d_self:.3e}   （必须 > 0）")
    a7 = d_other < 1e-6 and d_self > 1e-3
    ok &= a7
    print(f"  -> {'PASS' if a7 else 'FAIL'}  （符合'mlp负责单token内部'）")

    head("A8  输出量级随 r 的变化（j 维求和的直接后果）")
    print(f"  {'r':>3}{'|V| 均值':>12}{'|out| 均值':>13}{'out/V 比值':>13}")
    for rr in (1, 2, 4, 8):
        b2 = SpecBlock(d=d, r=rr, mlp="base").eval()
        xx = torch.randn(B, L, rr, d)
        with torch.no_grad():
            oo = b2.attn(xx, causal=False)
        vv = b2.v(b2.n1(xx)) + b2.v_bias
        print(f"  {rr:>3}{float(vv.abs().mean()):>12.5f}"
              f"{float(oo.abs().mean()):>13.5f}"
              f"{float(oo.abs().mean()/vv.abs().mean()):>13.3f}")
    print()
    print("  => 比值随 r 增长，因为 att 只在 t 上归一化、j 上是求和。")
    print("     若要输出量级不随 r 变，可设 j_mode='mean'（除以 r）。")
    print("     **默认按你的原设计 sum**，但这是对比不同 r 时必须知道的事实。")

    print()
    print("=" * 70)
    print(f"总判定：{'全部通过' if ok else '有失败项'}")
    print("=" * 70)


if __name__ == "__main__":
    main()
