# -*- coding: utf-8 -*-
"""复查：r=1 时，cross 分支和 row 分支到底哪里不一样。

方法：构造两个 CrossBlock，一个 attn="row"、一个 attn="cross"，
**把参数完全复制过去**（同一份权重），再喂同一份输入，逐步对比中间量。

r=1 时 row 分支是"标准 4 头注意力"：
    q/k/v 按列切成 4 个头（每头 d/4=64 维），每头独立做 softmax(·/√64)，再拼回
r=1 时 cross 分支退化成"单头注意力"：
    softmax(Q·Kᵀ/√d)，即一个 256 维的 softmax，只有 1 个头

如果两者输出不同，那 r=1 的差异就来自"头数不同"，而不是"跨行"。
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rowmodel_crossmix import CrossBlock  # noqa

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def copy_params(src, dst):
    """把 src 的所有参数按名字复制到 dst（两边结构同名部分）"""
    sd = src.state_dict()
    dd = dst.state_dict()
    same, missing = [], []
    for k in sd:
        if k in dd and sd[k].shape == dd[k].shape:
            dd[k] = sd[k].clone()
            same.append(k)
        else:
            missing.append(k)
    dst.load_state_dict(dd)
    return same, missing


def main():
    d, r, T, B, H = 256, 1, 16, 2, 4
    torch.manual_seed(0)
    blk_row = CrossBlock(d=d, r=r, n_heads=H, attn="row").to(DEV).eval()
    blk_cross = CrossBlock(d=d, r=r, n_heads=H, attn="cross").to(DEV).eval()
    same, missing = copy_params(blk_row, blk_cross)
    print(f"共有的参数: {len(same)} 个")
    print(f"只在一侧存在的参数: {missing}")
    print()

    x = torch.randn(B, T, r, d, device=DEV)
    with torch.no_grad():
        y_row = blk_row._attn(x, causal=False)
        y_cross = blk_cross._attn(x, causal=False)
    print(f"attn 输出对比（同一权重、同一输入）：")
    print(f"  row   |y| 均值 = {y_row.abs().mean():.6f}")
    print(f"  cross |y| 均值 = {y_cross.abs().mean():.6f}")
    print(f"  最大逐元素差   = {(y_row - y_cross).abs().max():.6e}")
    print(f"  相对差         = {((y_row-y_cross).abs().max()/y_row.abs().max()).item():.3e}")
    print()

    # 逐项对比中间量
    with torch.no_grad():
        h = blk_row.n1(x)
        bq, bk, bv = blk_row.row_qkv_bias.chunk(3, dim=-1)
        q = blk_row.q(h) + bq
        k = blk_row.k(h) + bk
        v = blk_row.v(h) + bv
        print("Q/K/V 生成方式：两边都是 q(h)+bq（bq 形状 (1,r,d)），")
        print(f"  q 形状 {tuple(q.shape)}（r={r}）")
        print()
        # row 分支：按列切 4 头
        nh = d // H
        sh = (B, T, r, H, nh)
        qr = q.view(sh).permute(0, 2, 3, 1, 4).reshape(B * r, H, T, nh)
        kr = k.view(sh).permute(0, 2, 3, 1, 4).reshape(B * r, H, T, nh)
        qr_n = qr / qr.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        kr_n = kr / kr.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        att_row = torch.matmul(qr_n, kr_n.transpose(-1, -2)) * nh ** -0.5
        print(f"row 分支：头数={H}，每头维数={nh}，放缩=1/sqrt({nh})={nh**-0.5:.4f}")
        print(f"  att 形状 {tuple(att_row.shape)}（B*r, H, T, T）")
        print(f"  放缩后分数 std = {att_row.std():.4f}")
        # cross 分支：不切头
        qc = q.reshape(B, T, r, -1)
        kc = k.reshape(B, T, r, -1)
        qc_n = qc / qc.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        kc_n = kc / kc.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        att_cross = torch.einsum("bsim,btjm->bstij", qc_n, kc_n) * nh ** -0.5
        print(f"cross 分支：头数=1，维数={d}，放缩=1/sqrt({nh})={nh**-0.5:.4f}")
        print(f"  score 形状 {tuple(att_cross.shape)}（B,s,t,i,j）")
        print(f"  放缩后分数 std = {att_cross.std():.4f}")
        print()
        print("*** 差异点 ***")
        print(f"  row  把 d 切成 {H} 段、每段 {nh} 维，每个头一条独立 softmax")
        print(f"  cross 用整个 {d} 维做一条 softmax（等价于 1 个头）")
        print(f"  -> r=1 时这两者本来就不是同一个函数！")
        print()
        print("  另一个差异：cross 分支给 score 加了 row_prior（不随 k 变），")
        print(f"     r=1 时 row_prior = {blk_cross.row_prior.item():.4f}，")
        print("     它等价于给 logits 加一个常数 -> softmax 后完全抵消。所以这一项无害。")
        print()
        print("  结论：r=1 时 cross 与 row 的差异，来自【头数：1 头 vs 4 头】，")
        print("        不是来自'跨行'（r=1 根本没有行可跨）。")
        print(f"        这是实现口径不一致，必须统一（两边都用 4 头）才谈得上对照。")


if __name__ == "__main__":
    main()
