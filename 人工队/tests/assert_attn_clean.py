# -*- coding: utf-8 -*-
"""干净版断言：给两个 block 喂**同一份输入**，只比注意力模块的输出。

做法：把两个 block 的归一化层设成"恒等"（LayerNorm 的 weight=1/bias=0 做不到恒等，
所以干脆给两边喂**同一个张量**作为归一化后的结果，即直接调用各自内部的注意力通路，
但绕开各自的 norm）。

更简单的办法：把普通版的 ln1 换成恒等（weight=1, bias=0 不是恒等，因为 LayerNorm 会减均值除方差）。
所以这里直接手写两条通路，输入完全一致。
"""
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rowmodel_final import apply_rope, rope_tables  # noqa

DEV = "cpu"


def main():
    torch.manual_seed(0)
    B, T, d = 2, 12, 256
    x = torch.randn(B, T, d)              # 两边共用同一份输入（相当于"已归一化"）
    # 共用的投影权重
    qw = torch.randn(d, d) * d ** -0.5
    kw = torch.randn(d, d) * d ** -0.5
    vw = torch.randn(d, d) * d ** -0.5
    cos, sin = rope_tables(T, d, "cpu", torch.float32)

    for causal in (False, True):
        # ---------- 普通单头通路 ----------
        q = x @ qw.t()
        k = x @ kw.t()
        v = x @ vw.t()
        q = apply_rope(q, cos, sin, T=T, n_row_dims=0)
        k = apply_rope(k, cos, sin, T=T, n_row_dims=0)
        sc = torch.matmul(q, k.transpose(-1, -2)) * d ** -0.5
        if causal:
            m = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
            sc = sc.masked_fill(m, float("-inf"))
        att = sc.float().softmax(-1)
        out_std = torch.matmul(att, v)                      # (B,T,d)

        # ---------- 矩阵版（r=1）通路 ----------
        xm = x[:, :, None, :]                               # (B,T,1,d)
        qm = xm @ qw.t()
        km = xm @ kw.t()
        vm = xm @ vw.t()
        qm = apply_rope(qm, cos, sin, T=T, n_row_dims=1)                       # 逐行 RoPE（r=1 就是整行）
        km = apply_rope(km, cos, sin, T=T, n_row_dims=1)
        scm = torch.einsum("bsim,btjm->bstij", qm, km) * d ** -0.5
        if causal:
            m = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
            scm = scm.masked_fill(m[None, :, :, None, None], float("-inf"))
        attm = scm.float().softmax(2)                       # 沿 t
        out_m = torch.einsum("bstij,btjm->bsim", attm, vm)[:, :, 0, :]

        diff = float((out_std - out_m).abs().max())
        rel = diff / max(1e-9, float(out_std.abs().max()))
        print(f"causal={causal}: 注意力输出最大差={diff:.3e} 相对差={rel:.3e} -> "
              f"{'OK 严格相等' if rel < 1e-5 else 'FAIL'}")

    print()
    print("如果这里通过，说明'跨行注意力 + 逐行 RoPE'在 r=1 时与单头标准注意力同构；")
    print("那么之前 assert_rope_equal 的 FAIL 只来自 LayerNorm vs RMSNorm 的口径差异，")
    print("不是注意力的错。")


if __name__ == "__main__":
    main()
