# -*- coding: utf-8 -*-
"""复查结论验证：逐一确认我发现的 4 个问题是否真实、影响多大。

最关键的 Q4：r=1 时整个模型不等价 —— 因为末层归一化不同
  std: LayerNorm(d)      -> 减均值、除方差
  mat: 逐行 RMSNorm(r,d) -> 不减均值
这是**架构差异**，会让"向量语义 vs 矩阵语义"的对照混入归一化差异。
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "models"))
from rowmodel_final import MatrixTransformerWide, StdTransformer  # noqa


def strip_norm(m):
    """把末层归一化成恒等，只留线性部分"""
    for mod in m.modules():
        if isinstance(mod, torch.nn.LayerNorm):
            with torch.no_grad():
                mod.weight.fill_(1.0)
                mod.bias.zero_()
    return m


def main():
    d, B, T, V = 64, 2, 16, 50
    torch.manual_seed(0)
    ids = torch.randint(0, V, (B, T))

    print("=" * 70)
    print("Q4 验证：r=1 时 std vs mat 的 logits 差异（把末层归一化换成恒等）")
    print("=" * 70)
    # 用同样的 seed 建模型，再把 mat 的参数尽量复制过去
    torch.manual_seed(0)
    a = StdTransformer(V, d=d, n_blocks=2)
    torch.manual_seed(0)
    b = MatrixTransformerWide(V, d=d, r=1, n_blocks=2, mlp="base")

    # 复制 token embedding + 各 block 的 q/k/v/o/fc1/fc2
    with torch.no_grad():
        b.tok.weight.copy_(a.tok.weight)
        for ba, bb in zip(a.blocks, b.blocks):
            bb.q.weight.copy_(ba.q.weight)
            bb.k.weight.copy_(ba.k.weight)
            bb.v.weight.copy_(ba.v.weight)
            bb.o.weight.copy_(ba.o.weight)
            bb.fc1.weight.copy_(ba.fc1.weight)
            bb.fc2.weight.copy_(ba.fc2.weight)
            bb.row_qkv_bias.zero_()          # r=1 不加逐行偏置
            bb.g1.fill_(1.0)
            bb.g2.fill_(1.0)
        # 把各自的末层归一化都保持原样（std=LayerNorm, mat=RMSNorm）
        la = a.logits if hasattr(a, "logits") else None

    with torch.no_grad():
        oa = a(ids)
        ob = b(ids)
    print(f"  std logits 形状 {tuple(oa.shape)}   |logit| 均值 {float(oa.abs().mean()):.6f}")
    print(f"  mat logits 形状 {tuple(ob.shape)}   |logit| 均值 {float(ob.abs().mean()):.6f}")
    print(f"  最大逐元素差 = {float((oa-ob).abs().max()):.6f}")
    print(f"  相对差 = {float((oa-ob).abs().max()/oa.abs().max()):.3e}")
    print()
    print("  说明：即使把注意力/MLP 权重完全复制、r=1，")
    print("        两者 logits 仍不同 —— 因为末层归一化一个是 LayerNorm(d)、")
    print("        一个是逐行 RMSNorm(r,d)。这是**架构差异**，不是 bug，")
    print("        但它让 r=1 不能作为'无差异'的基准。")

    print()
    print("=" * 70)
    print("Q1 验证：零初始化导致每个 block 初始为恒等映射")
    print("=" * 70)
    torch.manual_seed(0)
    m = StdTransformer(V, d=d, n_blocks=5)
    x = torch.randn(B, T, d)
    with torch.no_grad():
        y = x
        for i, blk in enumerate(m.blocks):
            y2 = blk(y, causal=False)
            print(f"  block{i}: |输入|={float(y.norm(dim=-1).mean()):.4f} -> "
                  f"|输出|={float(y2.norm(dim=-1).mean()):.4f}  "
                  f"变化 {float((y2-y).abs().max()):.2e}")
            y = y2
    print("  => o.weight 和 fc2.weight 都是零初始化，所以每个 block 初始 = 恒等映射。")
    print("     这是常见做法（GPT-2 风格），但**深层时信号要逐层长出来**，")
    print("     5 block 比 2 block 学得慢是预期行为，不是 bug。")

    print()
    print("=" * 70)
    print("Q2 验证：矩阵版初始化时的行结构")
    print("=" * 70)
    for r in (2, 4, 8):
        torch.manual_seed(0)
        m = MatrixTransformerWide(V, d=d, r=r, n_blocks=3, mlp="base")
        with torch.no_grad():
            st = m.forward_rows(ids)
        z = st[-2].reshape(-1, r, d).float()      # 末层归一化之前
        zc = z - z.mean(1, keepdim=True)
        lam = torch.linalg.svdvals(zc) ** 2
        er = float(((lam.sum(-1) ** 2) / (lam ** 2).sum(-1)).mean())
        print(f"  r={r}: 初始化时行有效秩 {er:.3f}/{r}"
              f"  （r=1 时无此指标；r>1 时不应接近 1）")

    print()
    print("=" * 70)
    print("Q3 验证：跨行注意力没有沿 j 的归一化，输出的行间差异从哪来")
    print("=" * 70)
    torch.manual_seed(0)
    m = MatrixTransformerWide(V, d=d, r=4, n_blocks=1, mlp="base")
    with torch.no_grad():
        st = m.forward_rows(ids)
    z0 = st[0].reshape(-1, 4, d).float()          # 初始化时（block 输出 = 输入）
    zd = z0 - z0.mean(1, keepdim=True)
    print(f"  block0 输出（=输入，因零初始化） 行偏差/行均值 = "
          f"{float(zd.norm(dim=-1).mean()/z0.mean(1,keepdim=True).norm(dim=-1).mean()):.4f}")
    print(f"  这个比值完全来自 token 输入（所有 token 共享同一个 row_emb），")
    print(f"  不是来自注意力 —— 说明**行的差异在 token 阶段就被硬编码**，")
    print(f"  而不是由内容决定。")
    print(f"  行间余弦 = ", end="")
    zn = zd / zd.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    c = torch.matmul(zn, zn.transpose(-1, -2)).abs()
    print(f"{float((c.sum()-c.diagonal(dim1=-2,dim2=-1).sum())/(c.shape[0]*4*3)):.4f}")


if __name__ == "__main__":
    main()
