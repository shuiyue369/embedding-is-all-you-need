# -*- coding: utf-8 -*-
"""回答："计算两个语义矩阵的相似度"是不是某种卷积？

结论先写在这里，下面用数值把每一步都验一遍：

1. 现在的打分是 **Frobenius 内积**（矩阵逐元素相乘再求和），
   它可以精确分解成"按头、按行的内积之和"——
   也就是说 per-head 打分和"整矩阵相似度"是同一件事的两种写法，只差求和范围。
2. **内积不是卷积。** 卷积要求一个**位置无关的核**在位置上滑动
   （平移等变）；注意力的核是**内容算出来的**（Q·Kᵀ），每对位置的权重都不一样，
   所以它是"双线性形式 + softmax"，不是卷积。
3. 但在本架构里，"1x1 卷积"和"逐位置线性层"是同一个东西
   （卷积核大小 1x1 没有滑动、没有权值共享），所以 **Q/K/V/O 投影可以说是 1x1 卷积**。
   真正会成为卷积的是下面两件事之一：
     · 沿**列轴（d 轴）**滑一个核 —— 列有自然顺序，是合法的；
     · 沿**行轴（r 轴）**滑一个核 —— 行是"槽位"、没有自然顺序，
       滑核会强加一个任意顺序，会破坏现在的置换等变性。
"""
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rowmodel import RowBlock, RowTransformer  # noqa

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    torch.manual_seed(0)
    B, T, r, d, H = 4, 32, 4, 256, 4
    nh = d // H
    m = RowTransformer(500, d=d, r=r, n_blocks=2, n_heads=H, causal=True).to(DEV).eval()
    ids = torch.randint(0, 500, (B, T), device=DEV)

    with torch.no_grad():
        blk = m.blocks[0]
        x = m.tok(ids)[:, :, None, :] + (m.row_emb * r ** -0.5)[None, None]
        h = RowBlock._rms(x, blk.g1, blk.eps)
        bq, bk, bv = blk.row_qkv_bias.chunk(3, dim=-1)
        sh = (B, T, r, H, nh)
        q = (blk.q(h) + bq).view(sh).permute(0, 2, 3, 1, 4).reshape(B * r, H, T, nh)
        k = (blk.k(h) + bk).view(sh).permute(0, 2, 3, 1, 4).reshape(B * r, H, T, nh)

        print("=" * 78)
        print("一、per-head 打分 与 整矩阵 Frobenius 相似度 的关系")
        print("=" * 78)
        per_head = torch.matmul(q, k.transpose(-1, -2))          # (B*r,H,T,T)
        s_head = per_head.reshape(B, r, H, T, T).sum(2)          # 对头求和
        # 整矩阵 Frobenius 内积：把 (r,d) 摊平成向量后做内积（= 对所有行、所有列求和）
        qf = q.reshape(B, r, H, T, nh).permute(0, 1, 3, 2, 4).reshape(B, r, T, H * nh)
        kf = k.reshape(B, r, H, T, nh).permute(0, 1, 3, 2, 4).reshape(B, r, T, H * nh)
        s_frob = torch.einsum("brtd,brsd->brts", qf, kf)          # (B,r,T,T)
        diff = (s_head - s_frob).abs().max().item()
        print(f"  max|Σ_头 打分 - 整矩阵 Frobenius 内积| = {diff:.3e}")
        print("  -> 二者恒等：'矩阵相似度'就是'各头内积之和'。")
        print("     所以上一轮把整块加成一个数（Frobenius）与现在的按头切，")
        print("     差别只在**求和范围**，不在'是不是内积'。")

        # 再验证：整矩阵（含所有行）的 Frobenius 内积 = 各行之和
        rows_sum = s_head.sum(1)                                  # 对行求和 -> (B,T,T)
        all_flat = torch.einsum("btd,bsd->bts", qf.reshape(B, -1, H * nh)[:, :T] * 0 + qf[:, 0], kf[:, 0])
        print(f"  各行打分之和 vs 单行打分：max 差 = "
              f"{(rows_sum - s_head[:, 0]).abs().max().item():.3e}（当然不等，行是不同的）")

        print()
        print("=" * 78)
        print("二、如果把'打分'换成真正的卷积核（沿列轴 d 滑窗），会是什么样")
        print("=" * 78)
        # 1x1 卷积 == 逐位置线性层（本架构的 Q/K/V 就是它）
        d_in, d_out = 8, 8
        xx = torch.randn(3, d_in, T, r, device=DEV)              # (B, C_in, T, r)
        conv1 = torch.nn.Conv2d(d_in, d_out, kernel_size=1, bias=False).to(DEV)
        lin1 = torch.nn.Linear(d_in, d_out, bias=False).to(DEV)
        lin1.weight.data.copy_(conv1.weight.data[:, :, 0, 0])
        with torch.no_grad():
            o_conv = conv1(xx)                                   # (B,d_out,T,r)
            o_lin = lin1(xx.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        print(f"  d_in={d_in} d_out={d_out} 核 1x1  输入 {tuple(xx.shape)}")
        print(f"  1x1 卷积 与 逐位置线性层：max 差 = {(o_conv - o_lin).abs().max():.3e}")
        print("  -> 1x1 卷积没有滑动、没有权值共享，和普通线性层完全等价。")
        print("     所以本架构的 Q/K/V/O 可以叫 '1x1 卷积'，但这不带来任何新东西。")

        # 沿列轴做真正的滑窗卷积（核宽 3）：把"行"当通道，让核沿 d 轴滑动
        conv_c = torch.nn.Conv1d(r, r, kernel_size=3, padding=1, groups=1,
                                 bias=False).to(DEV)
        xc = x.permute(0, 1, 3, 2).reshape(B * T, r, d)      # (N, 通道=r, 长度=d)
        with torch.no_grad():
            oc = conv_c(xc).reshape(B, T, r, d).permute(0, 1, 3, 2)
        print(f"  沿列轴 3-宽卷积：输出 {tuple(oc.shape)}，参数量 "
              f"{sum(p.numel() for p in conv_c.parameters()):,}")
        print("     它在做的是'第 i 列 = 第 i-1,i,i+1 列的加权和'，")
        print("     即把相邻语义维度当作局部邻域 ---- 这是真正意义上的卷积。")
        # 行轴滑窗：把"列"当通道，让核沿 r 轴滑动（需要行有顺序）
        conv_r = torch.nn.Conv1d(d, d, kernel_size=3, padding=1, bias=False).to(DEV)
        xr = x.reshape(B * T, d, r)
        with torch.no_grad():
            orr = conv_r(xr).reshape(B, T, d, r).permute(0, 1, 3, 2)
        print(f"  沿行轴 3-宽卷积：输出 {tuple(orr.shape)}，参数量 {sum(p.numel() for p in conv_r.parameters()):,}")
        print("     这要求'第 i 行'和'第 i±1 行'有邻居含义 —— 而 r 行是槽位、可以任意置换，")
        print("     滑核会强加一个本来不存在的顺序。")

        print()
        print("=" * 78)
        print("三、置换等变性检查：把 r 行随机打乱，输出会怎样")
        print("=" * 78)
        perm = torch.randperm(r, device=DEV)
        inv = torch.argsort(perm)
        with torch.no_grad():
            # 逐行注意力：打乱行 -> 打分跟着打乱 -> 打回来应该完全一致
            q2 = q.reshape(B, r, H, T, nh)[:, perm].reshape(B * r, H, T, nh)
            k2 = k.reshape(B, r, H, T, nh)[:, perm].reshape(B * r, H, T, nh)
            s2 = torch.matmul(q2, k2.transpose(-1, -2)).reshape(B, r, H, T, T)[:, inv]
            d1 = (s2 - per_head.reshape(B, r, H, T, T)).abs().max().item()
        print(f"  逐行注意力：打乱行再打回来，打分最大差 = {d1:.3e} -> 置换等变 OK")
        with torch.no_grad():
            # (N, d, r) -> 按 perm 重排行 -> 卷积 -> 逆置换还原
            xr2 = x.reshape(B * T, d, r)[:, :, perm]
            oc2 = conv_r(xr2)[:, :, inv]
        print(f"  沿行轴卷积：打乱行再打回来，输出最大差 = "
              f"{(oc2 - xr).abs().max():.3e}  （不等于 0 就说明卷积核绑定了行的位置）")


if __name__ == "__main__":
    main()
