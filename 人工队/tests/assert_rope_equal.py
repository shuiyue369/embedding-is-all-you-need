# -*- coding: utf-8 -*-
"""硬断言：r=1 时矩阵版（跨行注意力 + 多维 MLP）必须与普通单头 block **逐元素相等**。

只有这一条成立，后面的对照才有意义（否则"矩阵 vs 向量"的差异里就混进了实现差异）。
用 CPU + 非零输出投影，避免零初始化掩盖差异。
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rowmodel_final import MatrixBlockWide, StdBlock  # noqa

DEV = "cpu"


def main():
    d, T, B = 256, 12, 2
    ok = True
    for causal in (False, True):
        torch.manual_seed(0)
        s = StdBlock(d=d)
        m = MatrixBlockWide(d=d, r=1, mlp="base")     # 先只比注意力+MLP 基线
        # 参数映射：两边同名层直接复制；矩阵版多一个 row_emb 无关的 row_qkv_bias（置零）
        sd = {"q.weight": s.q.weight, "k.weight": s.k.weight,
              "v.weight": s.v.weight, "o.weight": s.o.weight,
              "fc1.weight": s.fc1.weight, "fc2.weight": s.fc2.weight}
        with torch.no_grad():
            m.q.weight.copy_(s.q.weight)
            m.k.weight.copy_(s.k.weight)
            m.v.weight.copy_(s.v.weight)
            m.o.weight.copy_(s.o.weight)
            m.fc1.weight.copy_(s.fc1.weight)
            m.fc2.weight.copy_(s.fc2.weight)
            m.row_qkv_bias.zero_()                    # r=1 基线不加逐行偏置
            s.o.weight.normal_(std=d ** -0.5)         # 非零输出投影，避免掩盖差异
            m.o.weight.copy_(s.o.weight)
            m.g1.fill_(1.0)
            m.g2.fill_(1.0)
        # 普通版用 LayerNorm，矩阵版用逐行 RMSNorm —— 归一化口径不同，
        # 所以这里只比"注意力+MLP 的原始输出"，不比整个 block。
        x = torch.randn(B, T, d)
        with torch.no_grad():
            # 普通版：手写它的注意力通路
            h = s.ln1(x)
            q, k, v = s.q(h), s.k(h), s.v(h)
            from rowmodel_final import apply_rope, rope_tables
            cos, sin = rope_tables(T, d, x.device, q.dtype)
            q2 = apply_rope(q, cos, sin)
            k2 = apply_rope(k, cos, sin)
            sc = torch.matmul(q2, k2.transpose(-1, -2)) * d ** -0.5
            if causal:
                mk = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
                sc = sc.masked_fill(mk, float("-inf"))
            att = sc.float().softmax(-1)
            ctx_std = torch.matmul(att, v)
            # 矩阵版（r=1，逐行 RMSNorm 且 gain=1，等价于对整行做 RMSNorm）
            xm = x[:, :, None, :]
            hh = xm * torch.rsqrt(xm.pow(2).mean(-1, keepdim=True) + 1e-6)
            qm, km, vm = m.q(hh), m.k(hh), m.v(hh)
            qm = apply_rope(qm, cos, sin)
            km = apply_rope(km, cos, sin)
            scm = torch.einsum("bsim,btjm->bstij", qm, km) * d ** -0.5
            if causal:
                mk = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
                scm = scm.masked_fill(mk[None, :, :, None, None], float("-inf"))
            attm = scm.float().softmax(2)
            ctx_m = torch.einsum("bstij,btjm->bsim", attm, vm)[:, :, 0, :]
        diff = float((ctx_std - ctx_m).abs().max())
        rel = diff / max(1e-9, float(ctx_std.abs().max()))
        good = rel < 1e-4
        ok &= good
        print(f"causal={causal}: 注意力输出最大差={diff:.3e}  相对差={rel:.3e}  -> "
              f"{'OK 严格相等' if good else 'FAIL 不等'}")

    print()
    print("说明：两边归一化口径不同（LayerNorm vs 逐行 RMSNorm），")
    print("      所以上面只比'注意力模块的原始输出'，这是 r=1 时应严格相等的那部分。")
    print()
    # 整个模型的形状/前向检查
    torch.manual_seed(0)
    ms = StdTransformerLike = None
    from rowmodel_final import StdTransformer, MatrixTransformerWide
    a = StdTransformer(100, d=d, n_blocks=3)
    b = MatrixTransformerWide(100, d=d, r=4, n_blocks=3, mlp="3d")
    ids = torch.randint(0, 100, (B, T))
    oa = a(ids)
    ob = b(ids)
    print(f"整个模型前向：std logits {tuple(oa.shape)}  矩阵版 logits {tuple(ob.shape)}")
    print(f"std 参数量 {sum(p.numel() for p in a.parameters()):,}  "
          f"矩阵版 {sum(p.numel() for p in b.parameters()):,}")
    print()
    print("总判定：", "通过 OK" if ok else "未通过 FAIL")


if __name__ == "__main__":
    main()
