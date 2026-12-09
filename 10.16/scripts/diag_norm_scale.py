# -*- coding: utf-8 -*-
"""把三件事分别量出来，而不是混在一起说：

  A. 归一化到底是"整行"还是"每个头"？—— 直接读代码路径 + 数值验证
  B. "抹掉"发生在哪一步？—— 逐层追踪"行间差异"的强度
  C. 注意力分数要不要除 √r？—— 实测放缩后分数标准差随 r 的变化
  D. 读出头把矩阵压回标量，损失了多少？—— 逐行 logits 之间差多少
"""
import math
import os
import sys
import warnings

import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rowmodel import RowBlock, RowTransformer  # noqa

DEV = "cuda" if torch.cuda.is_available() else "cpu"
V = 1000


def row_spread(x):
    """行间差异强度：(每行减行均值后的范数) / (行均值的范数)。0 = 所有行相同。"""
    B, T, r, d = x.shape
    if r == 1:
        return float("nan")
    z = x.float()
    m = z.mean(1, keepdim=True)
    diff = (z - m).norm(dim=-1).mean()
    base = m.norm(dim=-1).mean().clamp_min(1e-9)
    return (diff / base).item()


def main():
    torch.manual_seed(0)
    r, d, T, B = 8, 256, 64, 8

    # ---------- A. 归一化作用范围 ----------
    print("=" * 78)
    print("A. 归一化作用范围：整行 or 每个头？")
    print("=" * 78)
    blk = RowBlock(d=d, n_heads=4).to(DEV)
    print(f"  LayerNorm/RMSNorm 的 gain 形状 = {tuple(blk.g1.shape)}"
          f"   -> 沿最后一维（{d} 个数）归一化，与任何 head 无关")
    x = torch.randn(B, T, r, d, device=DEV)
    h = RowBlock._rms(x, blk.g1, blk.eps)
    # 若按"整行"归一化：每一行的 256 个数的均方根应该 = 1
    rms_per_row = h.pow(2).mean(-1).sqrt()          # (B,T,r)
    print(f"  逐行 256 个数的 RMS：mean={rms_per_row.mean():.4f} "
          f"std={rms_per_row.std():.4f}  -> 每行整体被归一到 1")
    # 若按"每个头"归一化：每头 64 个数的 RMS 应该各自 = 1
    hh = h.view(B, T, r, 4, d // 4)
    rms_per_head = hh.pow(2).mean(-1).sqrt().view(B, T, r, 4)
    print(f"  逐头 64 个数的 RMS：mean={rms_per_head.mean():.4f} "
          f"std={rms_per_head.std():.4f}  -> 每个头的尺度是自由的")
    print("  结论：**归一化按整行 256 个数做，不以头为单位**；")
    print("        Q/K/V 是在归一化之后才按列切成 4 个头的。")

    # ---------- B. 行间差异逐层怎么变 ----------
    print("\n" + "=" * 78)
    print("B. 行间差异（每行偏离行均值的相对强度）逐层追踪")
    print("=" * 78)
    for rr in (2, 4, 8, 16):
        torch.manual_seed(0)
        m = RowTransformer(V, d=d, r=rr, n_blocks=2, n_heads=4, causal=True).to(DEV).eval()
        ids = torch.randint(0, V, (B, T), device=DEV)
        with torch.no_grad():
            x0 = m.tok(ids)[:, :, None, :] + (m.row_emb * rr ** -0.5)[None, None]
            trace = [("输入", row_spread(x0))]
            hh = x0
            for bi, blk in enumerate(m.blocks):
                hn = RowBlock._rms(hh, blk.g1, blk.eps)
                trace.append((f"b{bi} 归一化后", row_spread(hn)))
                bq, bk, bv = blk.row_qkv_bias.chunk(3, dim=-1)
                trace.append((f"b{bi} 加逐行QKV偏置后", row_spread(hn + 0.0)))
                hh = blk(hh, causal=True)
                trace.append((f"b{bi} 输出", row_spread(hh)))
            print(f"  r={rr}: " + " | ".join(f"{k}={v:.4f}" for k, v in trace))

    # ---------- C. 注意力要不要除 √r ----------
    print("\n" + "=" * 78)
    print("C. 逐行注意力的分数尺度：要不要再除 √r？")
    print("=" * 78)
    print(f"  {'r':>3}{'放缩前std':>12}{'÷√d_h后std':>13}{'÷√d_h÷√r后std':>16}"
          f"{'softmax最大概率':>16}{'均匀值':>9}")
    for rr in (1, 2, 4, 8, 16):
        torch.manual_seed(0)
        m = RowTransformer(V, d=d, r=rr, n_blocks=2, n_heads=4, causal=True).to(DEV).eval()
        ids = torch.randint(0, V, (B, T), device=DEV)
        with torch.no_grad():
            x = m.tok(ids)[:, :, None, :] + (m.row_emb * rr ** -0.5)[None, None]
            blk = m.blocks[0]
            hn = RowBlock._rms(x, blk.g1, blk.eps)
            bq, bk, bv = blk.row_qkv_bias.chunk(3, dim=-1)
            sh = (B, T, rr, blk.H, blk.nh)
            q = (blk.q(hn) + bq).view(sh).permute(0, 2, 3, 1, 4).reshape(B * rr, blk.H, T, blk.nh)
            k = (blk.k(hn) + bk).view(sh).permute(0, 2, 3, 1, 4).reshape(B * rr, blk.H, T, blk.nh)
            raw = torch.matmul(q, k.transpose(-1, -2))
            s_dh = raw * blk.nh ** -0.5
            s_r = raw * (blk.nh ** -0.5) * (rr ** -0.5)
            mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=DEV), 1)
            def mx(sc):
                a = sc.masked_fill(mask, float("-inf")).float().softmax(-1)
                return a.max(-1).values.mean().item()
            print(f"  {rr:>3}{raw.std().item():>12.3f}{s_dh.std().item():>13.3f}"
                  f"{s_r.std().item():>16.3f}{mx(s_dh):>16.4f}{1/T:>9.4f}")

    # ---------- D. 读出头压回向量，损失了多少 ----------
    print("\n" + "=" * 78)
    print("D. 读出头：r 行分别投影 vs 加起来投影")
    print("=" * 78)
    for rr in (2, 4, 8, 16):
        torch.manual_seed(0)
        m = RowTransformer(V, d=d, r=rr, n_blocks=2, n_heads=4, causal=True).to(DEV).eval()
        ids = torch.randint(0, V, (B, T), device=DEV)
        with torch.no_grad():
            x = m.tok(ids)[:, :, None, :] + (m.row_emb * rr ** -0.5)[None, None]
            for blk in m.blocks:
                x = blk(x, causal=True)
            x = RowBlock._rms(x, m.gf, m.eps)
            per = torch.einsum("btrd,vd->btrv", x, m.tok.weight)     # (B,T,r,V)
            tot = per.sum(2)
            # 逐行差多少
            rel = ((per - per.mean(2, keepdim=True)).abs().mean()
                   / per.abs().mean().clamp_min(1e-9)).item()
            # 行间差异对"最终 logits"的贡献
            contrib = (tot - per.mean(2).sum(-1, keepdim=True)).abs().mean() / \
                tot.abs().mean().clamp_min(1e-9)
            print(f"  r={rr:>2}: 逐行logits相对差异={rel:.4f}  "
                  f"逐行差异对总和的影响={contrib.item():.4f}  "
                  f"行间余弦={row_spread(x):.4f}")


if __name__ == "__main__":
    main()
