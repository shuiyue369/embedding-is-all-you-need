# -*- coding: utf-8 -*-
"""第二轮代码复查：验证我新发现的三个问题（全部 CPU，不碰 GPU）。

F1  三维 MLP 的 B 初始化太小，导致 3d 分支在初始化时被强烈衰减
    y = gelu(einsum(h, B))，B~N(0,0.02^2) => |y| ~ 0.01*|h|（r=1 更惨）
    => "3d MLP" 从起步就把信号压掉两个数量级，必须靠训练慢慢长回来

F2  row_emb 被施加了 weight decay（no_decay 的名字匹配漏了顶层参数）
    名字是 "row_emb"，而判断写的是 n.endswith(".row_emb") -> False
    => wd=0.1 会把行身份往 0 拉，抵消我们刚做的正交初始化

F3  验证集评估只有 8 个 batch = 32768 token，且用 bf16 前向
    => val_loss 的标准误约 0.01，小于 0.02 的差异无法分辨
"""
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "models"))
sys.path.insert(0, os.path.join(HERE, "..", "train"))
from rowmodel_spec import SpecBlock, SpecTransformer  # noqa


def head(t):
    print()
    print("=" * 72)
    print(t)
    print("=" * 72)


def main():
    d = 256
    ok = True

    head("F1  三维 MLP 的 B 初始化：3d 分支在起点被衰减多少倍？")
    print(f"  {'r':>3}{'|h| (归一化后)':>18}{'|y=gelu(h·B)|':>18}{'衰减倍数':>12}")
    for r in (1, 2, 4, 8):
        torch.manual_seed(0)
        blk = SpecBlock(d=d, r=r, mlp="3d").eval()
        x = torch.randn(2, 16, r, d)
        with torch.no_grad():
            h = blk.n2(x)
            y = torch.nn.functional.gelu(torch.einsum("btjd,ijd->btid", h, blk.B))
        nh = float(h.abs().mean())
        ny = float(y.abs().mean())
        print(f"  {r:>3}{nh:>18.6f}{ny:>18.6f}{nh/max(ny,1e-12):>12.1f}x")
    print()
    print("  原因：B ~ N(0, 0.02^2)，einsum 后 |y| ~ 0.02·sqrt(r)·|h|，再 gelu 又减半。")
    print("  后果：fc1 收到的输入比 h 小 1~2 个数量级，3d 分支等于起步被关掉。")
    print("  建议：B 初始化成**近似恒等**（B[i,i,m]=1 + 小噪声），")
    print("        这样起点等价于'每行就是自己'，再学跨行混合。")
    # 演示改成近似恒等后的效果
    print()
    print(f"  {'r':>3}{'恒等初始化后 |y|':>20}{'衰减倍数':>12}")
    for r in (1, 4, 8):
        torch.manual_seed(0)
        blk = SpecBlock(d=d, r=r, mlp="3d").eval()
        with torch.no_grad():
            I = torch.zeros(r, r, d)
            for i in range(r):
                I[i, i, :] = 1.0
            blk.B.copy_(I + torch.randn(r, r, d) * 0.02)
        x = torch.randn(2, 16, r, d)
        with torch.no_grad():
            h = blk.n2(x)
            y = torch.nn.functional.gelu(torch.einsum("btjd,ijd->btid", h, blk.B))
        print(f"  {r:>3}{float(y.abs().mean()):>20.6f}"
              f"{float(h.abs().mean())/float(y.abs().mean()):>12.2f}x")
    print("  => 恒等初始化后衰减约 2 倍（gelu 本身所致），可接受。")

    head("F2  row_emb 是否被 weight decay 拉向 0")
    from train_spec import no_decay    # noqa: E402
    torch.manual_seed(0)
    m = SpecTransformer(100, d=d, r=4, n_blocks=2)
    decay, ndecay = [], []
    for n, p in m.named_parameters():
        (ndecay if (no_decay(n) or p.ndim <= 1) else decay).append(n)
    print(f"  row_emb 落在哪个组："
          f"{'no-decay' if 'row_emb' in ndecay else '**decay(wd=0.1)**'}")
    print(f"  no_decay('row_emb') = {no_decay('row_emb')}")
    print(f"  'row_emb'.endswith('.row_emb') = {'row_emb'.endswith('.row_emb')}")
    bad = 'row_emb' in decay
    ok &= not bad
    print(f"  -> {'FAIL（会被 wd 拉向 0，抵消正交初始化）' if bad else 'PASS'}")
    print()
    print("  其余关键参数分组：")
    for name in ("tok.weight", "row_emb", "blocks.0.q_bias",
                 "blocks.0.B", "blocks.0.n1.g", "blocks.0.o.weight"):
        g = "no-decay" if (no_decay(name) or 0 <= 0) else "decay"
        # 用真实分组
        for n, p in m.named_parameters():
            if n == name:
                g = "no-decay" if (no_decay(n) or p.ndim <= 1) else "decay(wd=0.1)"
        print(f"    {name:<24} {g}")
    print()
    print("  => q_bias（含 'bias'）和 .g 都正确进 no-decay；只有顶层 row_emb 漏了。")

    head("F3  验证集评估的统计精度")
    n_val_tokens = 8 * 32 * 128
    print(f"  当前 eval：nb=8, batch=32, block=128 -> {n_val_tokens:,} 个 token")
    for std_loss in (1.5, 2.0, 2.5):
        se = std_loss / math.sqrt(n_val_tokens)
        print(f"    若每 token 损失标准差={std_loss}: val_loss 标准误 ~ {se:.4f}")
    print()
    print("  对照：训练日志里相邻 checkpoint 的 val 抖动约 0.02~0.03")
    print("  => 模型之间小于 ~0.02 的差异**在统计上分辨不出来**。")
    print()
    print(f"  {'nb':>4}{'验证 token':>12}{'标准误(σ=2.0)':>16}")
    for nb in (8, 16, 32, 64):
        nt = nb * 32 * 128
        print(f"  {nb:>4}{nt:>12,}{2.0/math.sqrt(nt):>16.4f}")
    print("  => 建议 nb>=32（13.1万 token，标准误 0.0055），并且评估用 fp32 而非 bf16。")

    head("F4  其它已核对项")
    print("  1) 注意力 softmax 沿 t=d im2（L 维）：已断言通过")
    print("  2) 因果掩码在 softmax 之前：已断言通过（改未来不影响过去）")
    print("  3) RoPE 逐行、角度相同、置换等变被打破：已断言通过")
    print("  4) r 行正交初始化、行有效秩 = r-1（满秩）：已断言通过")
    print("  5) 归一化增益已注册为参数（能被 .to() 搬运、进优化器）：已修")
    print("  6) j_mode='sum' 使注意力输出量级 ∝ r：见下")
    print()
    print(f"  {'r':>3}{'|V|':>10}{'|attn out|':>14}{'比值':>9}")
    for r in (1, 2, 4, 8):
        torch.manual_seed(0)
        blk = SpecBlock(d=d, r=r, mlp="base").eval()
        x = torch.randn(2, 16, r, d)
        with torch.no_grad():
            o = blk.attn(x, causal=False)
            v = blk.v(blk.n1(x)) + blk.v_bias
        print(f"  {r:>3}{float(v.abs().mean()):>10.4f}"
              f"{float(o.abs().mean()):>14.4f}"
              f"{float(o.abs().mean()/v.abs().mean()):>9.3f}")
    print("  => 按你的原设计（沿 j 求和），r=4 的注意力输出约为 r=1 的 2.2 倍。")
    print("     这会让 r 的对比混入'残差分支幅度不同'。若要做严格 r 对照，")
    print("     可用 j_mode='mean'（除以 r）把量级对齐 —— 但那是改你的设计，先问过你。")

    print()
    print("=" * 72)
    print("结论：F2 是真 bug；F1、F3 是初始化/评估口径问题，会影响结论分辨率")
    print("=" * 72)


if __name__ == "__main__":
    main()
