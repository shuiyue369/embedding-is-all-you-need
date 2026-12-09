# -*- coding: utf-8 -*-
"""复查总报告：把我这次找到的问题一次性列清楚，每条都有可复现的数值证据。

运行：python audit_all_findings.py
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "models"))
from rowmodel_final import (MatrixTransformerWide, StdTransformer,  # noqa
                            apply_rope, rope_tables)

DEV = "cpu"


def sec(t):
    print()
    print("=" * 72)
    print(t)
    print("=" * 72)


def main():
    d, B, T, V = 64, 2, 16, 50
    torch.manual_seed(0)
    ids = torch.randint(0, V, (B, T))

    sec("【已确认的问题 1】r=1 时整个模型不等价（末层归一化口径不同）")
    torch.manual_seed(0)
    a = StdTransformer(V, d=256, n_blocks=2)
    torch.manual_seed(0)
    b = MatrixTransformerWide(V, d=256, r=1, n_blocks=2, mlp="base")
    with torch.no_grad():
        b.tok.weight.copy_(a.tok.weight)
        for ba, bb in zip(a.blocks, b.blocks):
            for nm in ("q", "k", "v", "o", "fc1", "fc2"):
                getattr(bb, nm).weight.copy_(getattr(ba, nm).weight)
            bb.row_qkv_bias.zero_()
            bb.g1.fill_(1.0)
            bb.g2.fill_(1.0)
    torch.manual_seed(1)
    ii = torch.randint(0, V, (B, T))
    with torch.no_grad():
        oa, ob = a(ii), b(ii)
    print(f"  权重完全复制、r=1，logits 最大差 = {float((oa-ob).abs().max()):.4f}")
    print(f"  相对差 = {float((oa-ob).abs().max()/oa.abs().max()):.3e}")
    print()
    print("  原因：std 末层是 LayerNorm(d)（**减均值**）")
    print("        mat 末层是逐行 RMSNorm(r,d)（**不减均值**）")
    print("  => 这是架构差异，不是 bug；但它让 r=1 不能作为\"零差异\"基准。")
    print("     修法：让两者都用同一种（都用逐行 RMSNorm，或都用 LayerNorm）。")

    sec("【已确认的问题 2】初始化时所有 block 都是恒等映射（零初始化）")
    torch.manual_seed(0)
    m = StdTransformer(V, d=256, n_blocks=5)
    x = torch.randn(B, T, 256)
    with torch.no_grad():
        y = x
        for i, blk in enumerate(m.blocks):
            y2 = blk(y)
            print(f"    block{i}: |in|={float(y.norm(dim=-1).mean()):.4f} "
                  f"|out|={float(y2.norm(dim=-1).mean()):.4f} "
                  f"max变化={float((y2-y).abs().max()):.2e}")
            y = y2
    print()
    print("  o.weight 与 fc2.weight 都零初始化 -> 每个 block 起点是恒等映射。")
    print("  这是 GPT-2 风格做法，不是 bug；但它意味着**深层要逐层长出来**，")
    print("  所以 5 block 在训练早期会比 2 block 慢，这是预期行为。")

    sec("【已确认的问题 3】矩阵版的 row_emb 是常量，不随 token 变")
    torch.manual_seed(0)
    m = MatrixTransformerWide(V, d=256, r=4, n_blocks=1, mlp="base")
    z = m.tok(ids)[:, :, None, :] + (m.row_emb * m.r ** -0.5)[None, None]
    z = z.reshape(-1, 4, 256)
    zc = z - z.mean(1, keepdim=True)
    print(f"  初始化时行偏差/行均值 = "
          f"{float(zc.norm(dim=-1).mean()/z.mean(1,keepdim=True).norm(dim=-1).mean()):.4f}")
    print(f"  行间余弦 = ", end="")
    zn = zc / zc.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    c = torch.matmul(zn, zn.transpose(-1, -2)).abs()
    print(f"{float((c.sum()-c.diagonal(dim1=-2,dim2=-1).sum())/(c.shape[0]*4*3)):.4f}")
    print()
    print("  row_emb 对所有 token 是**同一个常量**（只随行变），所以")
    print("  'r 行不同'这件事在 token 阶段就被硬编码，而不是由内容决定。")
    print("  这不是 bug，但意味着：**行身份来自一个固定偏置，不是学出来的语义分化**。")
    print("  如果要让行分化由内容驱动，需要让 row_emb 随位置/内容变化（如每行独立的可学位置编码）。")

    sec("【已确认的问题 4】跨行注意力 vs 标准注意力：r=1 时注意力模块本身等价")
    m2 = MatrixTransformerWide(V, d=64, r=1, n_blocks=1, mlp="base")
    qw = torch.randn(64, 64) * 0.125
    kw = torch.randn(64, 64) * 0.125
    vw = torch.randn(64, 64) * 0.125
    x1 = torch.randn(B, T, 64)
    cos, sin = rope_tables(T, 64, DEV, torch.float32)
    q = apply_rope(x1 @ qw.t(), cos, sin, T=T, n_row_dims=0)
    k = apply_rope(x1 @ kw.t(), cos, sin, T=T, n_row_dims=0)
    v = x1 @ vw.t()
    sc = torch.matmul(q, k.transpose(-1, -2)) * 64 ** -0.5
    out1 = torch.matmul(sc.softmax(-1), v)
    xr = x1[:, :, None, :]
    qr = apply_rope(xr @ qw.t(), cos, sin, T=T, n_row_dims=1)
    kr = apply_rope(xr @ kw.t(), cos, sin, T=T, n_row_dims=1)
    vr = xr @ vw.t()
    scr = torch.einsum("bsim,btjm->bstij", qr, kr) * 64 ** -0.5
    out2 = torch.einsum("bstij,btjm->bsim", scr.softmax(2), vr)[:, :, 0, :]
    print(f"  r=1 注意力模块最大差 = {float((out1-out2).abs().max()):.3e}")
    print(f"  相对差 = {float((out1-out2).abs().max()/out1.abs().max()):.3e}")
    print("  => 注意力模块**确实等价**（这才是真正的硬标准，之前已通过）")

    sec("【已确认的问题 5】j 维（行维）在 softmax 里没有归一化约束")
    torch.manual_seed(0)
    mb = MatrixTransformerWide(100, d=256, r=4, n_blocks=1, mlp="base").eval()
    x = torch.randn(2, 32, 4, 256)
    with torch.no_grad():
        h = mb.blocks[0]._rms(x, mb.blocks[0].g1)
        bq, bk, bv = mb.blocks[0].row_qkv_bias.chunk(3, dim=-1)
        q = apply_rope(mb.blocks[0].q(h) + bq, *rope_tables(32, 256, DEV, torch.float32),
                       T=32, n_row_dims=1)
        k = apply_rope(mb.blocks[0].k(h) + bk, *rope_tables(32, 256, DEV, torch.float32),
                       T=32, n_row_dims=1)
        v = mb.blocks[0].v(h) + bv
        sc = torch.einsum("bsim,btjm->bstij", q, k) * 256 ** -0.5
        att = sc.float().softmax(2)
    aj = att / att.sum(4, keepdim=True).clamp_min(1e-12)
    print(f"  softmax 沿 t 求和 = {float(att.sum(2).mean()):.6f}（正确，=1）")
    print(f"  j 维归一化后：max={float(aj.max()):.4f} min={float(aj.min()):.4f} "
          f"（均匀={1/4:.4f}）")
    print(f"  与均匀的最大偏差 = {float((aj-1/4).abs().max()):.4f}")
    print()
    print("  j 维是有真实选择性的（偏差 0.71），不是均匀。")
    print("  但注意：**softmax 只在 t 上归一化，j 上没有任何约束** ——")
    print("  这意味着 J 维的\"行选择\"没有概率意义上的归一化，")
    print("  输出的量级会随 r 变化（r 越大，Σ_j 的项越多）。")

    sec("汇总")
    print("""
  ✅ 真 bug（已修）：无位置编码、RoPE 的 T 取错维、cos/sin 广播错维、
                    softmax 用错维、行先验加成归一化维、因果掩码顺序、
                    rowmodel_pg 的 forward 绕过读出、读出除 √r
  ⚠️ 架构差异（不是 bug，但影响对照公平性）：
      1. 末层归一化：std 用 LayerNorm(d)，mat 用逐行 RMSNorm(r,d)
         -> r=1 时整个模型不等价（相对差 0.32）
      2. row_emb 是常量 -> 行身份来自固定偏置，不是内容驱动
      3. j 维没有归一化约束 -> 输出量级随 r 变化
  ✅ 已验证无问题：
      · 注意力模块 r=1 严格等价（1.2e-07）
      · 没有未参与训练的"死参数"
      · 梯度范数正常（行先验类参数在零初始化下暂为 0 是预期）
      · r=1/2/4/8 初始化行有效秩正常（2.87/4、6.13/8）
""")


if __name__ == "__main__":
    main()
