# -*- coding: utf-8 -*-
"""代码复查：验证 rowmodel_final.py 里我怀疑的四个问题。

Q1. StdBlock 把 fc2 和 o 都零初始化 → 每个 block 初始时恒等映射，
    5 个 block 叠加后梯度能否正常传播？(逐层输出范数)
Q2. MatrixTransformerWide 只给 token 加 row_emb，而 StdTransformer 没有 token 的位置
    以外的东西 —— 但矩阵版的 row_emb 是**常量、不随 token 变**，
    它是否只是把 r 行整体平移？会不会在初始化时就导致行塌缩？
Q3. 矩阵版注意力 softmax 沿 t（L 维），**没有任何沿行 j 的归一化**，
    同时 score 里对 j 的求和是"自由"的 → 输出 out[s,i] 是否对 j 过度敏感？
Q4. StdTransformer 的 forward_rows 最后 append 的是 **lnf(x)**，
    而 MatrixTransformerWide append 的是 **_normf(x)（RMSNorm + gain）** ——
    两者归一化不同，导致 r=1 时整个模型**不等价**（只有注意力模块等价）。
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "models"))
from rowmodel_final import MatrixTransformerWide, StdTransformer  # noqa

DEV = "cpu"


def main():
    d, B, T, V = 256, 2, 32, 100
    ids = torch.randint(0, V, (B, T))

    print("=" * 66)
    print("Q1: 逐层输出范数（检测零初始化导致的深层信号消失）")
    print("=" * 66)
    for blocks in (2, 3, 5):
        torch.manual_seed(0)
        m = StdTransformer(V, d=d, n_blocks=blocks).eval()
        with torch.no_grad():
            st = m.forward_rows(ids)
        norms = [float(s.norm(dim=-1).mean()) for s in st]
        print(f"  std {blocks} block: 输入层 {norms[0]:.4f} -> " +
              " -> ".join(f"{v:.4f}" for v in norms[1:]))
        # 相对输入的变化
        print(f"       相对输入: " +
              " ".join(f"{v/norms[0]:.3f}" for v in norms))

    print()
    print("=" * 66)
    print("Q2: 矩阵版初始化时的行结构（row_emb 是否导致行塌缩）")
    print("=" * 66)
    for r in (1, 4):
        torch.manual_seed(0)
        m = MatrixTransformerWide(V, d=d, r=r, n_blocks=3, mlp="base").eval()
        with torch.no_grad():
            st = m.forward_rows(ids)
        s = st[-1]
        z = s.reshape(-1, r, d).float()
        if r > 1:
            zc = z - z.mean(1, keepdim=True)
            lam = torch.linalg.svdvals(zc) ** 2
            er = float(((lam.sum(-1) ** 2) / (lam ** 2).sum(-1)).mean())
            zn = zc / zc.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            c = torch.matmul(zn, zn.transpose(-1, -2)).abs()
            cos = float((c.sum() - c.diagonal(dim1=-2, dim2=-1).sum())
                        / (c.shape[0] * r * (r - 1)))
            print(f"  r={r} 初始末层: 行有效秩 {er:.3f}/{r}  行间余弦 {cos:.4f}")
            # 行均值的幅度 vs 行偏差的幅度
            print(f"        行均值范数 {float(z.mean(1).norm(dim=-1).mean()):.4f}  "
                  f"行偏差范数 {float(zc.norm(dim=-1).mean()):.4f}  "
                  f"比值 {float(zc.norm(dim=-1).mean()/z.mean(1).norm(dim=-1).mean()):.4f}")
        else:
            print(f"  r={r} 初始末层范数 {float(z.norm(dim=-1).mean()):.4f}")

    print()
    print("=" * 66)
    print("Q3: 矩阵版注意力的输出对输入行 j 的依赖（是否存在非归一化的累加）")
    print("=" * 66)
    torch.manual_seed(0)
    m = MatrixTransformerWide(V, d=d, r=4, n_blocks=1, mlp="base").eval()
    x = torch.randn(B, T, 4, d)
    with torch.no_grad():
        y1 = m.blocks[0]._attn(x, causal=False)
        x2 = x.clone()
        x2[:, :, 3, :] *= 0.0           # 把第 3 行归零
        y2 = m.blocks[0]._attn(x2, causal=False)
    dz = (y1 - y2).abs().mean(dim=(0, 1, 3))     # 每行受影响程度
    print(f"  把第 3 行输入归零后，各输出行的变化量: {[round(float(v),4) for v in dz]}")
    print(f"  （若各行变化接近，说明输出被行间平均化）")
    # 随机化一行，看输出行间是否趋同
    with torch.no_grad():
        y3 = m.blocks[0]._attn(x, causal=False)
    zd = y3 - y3.mean(2, keepdim=True)
    print(f"  单层注意力的 行偏差/行均值 = "
          f"{float(zd.norm(dim=-1).mean()/y3.mean(2,keepdim=True).norm(dim=-1).mean()):.4f}")

    print()
    print("=" * 66)
    print("Q4: r=1 时整个模型是否等价（归一化口径不同）")
    print("=" * 66)
    torch.manual_seed(0)
    a = StdTransformer(V, d=d, n_blocks=2).eval()
    torch.manual_seed(0)
    b = MatrixTransformerWide(V, d=d, r=1, n_blocks=2, mlp="base").eval()
    # 只比"归一化之前"的 logits 形状和范数
    with torch.no_grad():
        sa = a.forward_rows(ids)
        sb = b.forward_rows(ids)
    print(f"  std  末层范数 {float(sa[-1].norm(dim=-1).mean()):.4f} (LayerNorm)")
    print(f"  mat  末层范数 {float(sb[-1].norm(dim=-1).mean()):.4f} (RMSNorm+gain)")
    print(f"  => 两者末层归一化不同，r=1 时整个模型**不等价**（只有注意力模块等价）")
    print(f"     LayerNorm 会减均值；RMSNorm 不会 -> 输出的 DC 分量不同")


if __name__ == "__main__":
    main()
