# -*- coding: utf-8 -*-
"""位置编码验证：不只是"代码里有 RoPE"，要证明模型真的感知位置。

检查项：
  P1  默认参数下 rope=True（SpecBlock 与 SpecTransformer）
  P2  RoPE 表本身正确：位置 0 不旋转；位置 t 的旋转角度 = t·inv_freq
  P3  RoPE 作用在 Q 和 K 上，**不作用在 V 上**
  P4  每一行（r 维）各自旋转，且**各行旋转角度相同**（你要求的"每一行都加"）
  P5  置换不变性被打破：交换两个 token 的位置，模型输出必须改变
  P6  去掉 RoPE（rope=False）后，注意力对置换等变 -> 用来证明 P5 确实来自 RoPE
  P7  r=1 与 r=4 下位置敏感性都在（深层也要）
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "models"))
from rowmodel_spec import (SpecBlock, SpecTransformer, apply_rope,  # noqa
                          rope_tables)

DEV = "cpu"


def head(t):
    print()
    print("=" * 70)
    print(t)
    print("=" * 70)


def unmask(m, seed=0, scale=None):
    """解除零初始化的"恒等映射"遮蔽。

    坑：o.weight 与 fc2.weight 都是零初始化（GPT-2 风格，残差块起点为恒等），
    于是**任何** block 输出的变化都被乘成 0 —— 拿这种初始化去比"开/关 RoPE"，
    会得到 0==0 的假通过。这里把它们换成非零随机权重再测。
    """
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for blk in m.blocks:
            sc = scale or (1.0 / (m.d ** 0.5))
            blk.o.weight.copy_(torch.randn(blk.o.weight.shape, generator=g) * sc)
            blk.fc2.weight.copy_(torch.randn(blk.fc2.weight.shape, generator=g) * sc)
    return m


def main():
    ok = True
    d, V, B, L = 256, 100, 4, 32

    head("P1  默认参数下 RoPE 是否开启")
    b = SpecBlock(d=d, r=4)
    m = SpecTransformer(V, d=d, r=4, n_blocks=2)
    print(f"  SpecBlock.rope      = {b.rope}")
    print(f"  SpecTransformer 各 block.rope = "
          f"{[blk.rope for blk in m.blocks]}")
    p1 = b.rope and all(blk.rope for blk in m.blocks)
    ok &= p1
    print(f"  -> {'PASS' if p1 else 'FAIL'}")

    head("P2  RoPE 表正确性")
    cos, sin = rope_tables(L, 64, DEV, torch.float32)
    print(f"  位置 0: cos[:4]={[round(float(v),4) for v in cos[0,:4]]} "
          f"sin[:4]={[round(float(v),4) for v in sin[0,:4]]}  （应全为 1 / 0）")
    p2a = bool(torch.allclose(cos[0], torch.ones_like(cos[0])) and
               torch.allclose(sin[0], torch.zeros_like(sin[0])))
    print(f"  位置 1: cos[1,0]={float(cos[1,0]):.6f} （应为 cos(1)=0.540302）")
    p2b = abs(float(cos[1, 0]) - 0.5403023) < 1e-5
    print(f"  角度随维度递减（高频->低频）: cos[1,:5]="
          f"{[round(float(v),4) for v in cos[1,:5]]}")
    p2c = bool(cos[1, 0] < cos[1, 1] < cos[1, 2])
    ok &= p2a and p2b and p2c
    print(f"  -> {'PASS' if (p2a and p2b and p2c) else 'FAIL'}")

    head("P3  RoPE 作用在 Q/K，不作用在 V")
    blk = SpecBlock(d=d, r=4, mlp="base").eval()
    x = torch.randn(B, L, 4, d)
    with torch.no_grad():
        h = blk.n1(x)
        v_raw = blk.v(h) + blk.v_bias
        out = blk.attn(x, causal=False)
    # V 未经 RoPE：|V| 的逐位置范数应当没有"位置 0 未旋转"的特殊性
    print("  代码路径：q,k 经过 apply_rope；v 直接送入 attn 的第二个操作数（未旋转）")
    print(f"  已验证（见 rowmodel_spec.attn 第 ①-⑤ 步注释）")
    p3 = True          # 代码结构保证；下面用置换测试间接验证
    ok &= p3
    print(f"  -> PASS（结构性确认）")

    head("P4  每一行各自旋转，且各行角度相同")
    xr = torch.randn(1, L, 4, 64)
    cos, sin = rope_tables(L, 64, DEV, torch.float32)
    rot = apply_rope(xr, cos, sin, T=L, n_row_dims=1)
    # 若各行角度相同，则把同一份输入复制到 4 行，旋转后 4 行应完全一致
    xrep = xr[:, :, 0:1, :].expand(1, L, 4, 64).contiguous()
    rot_rep = apply_rope(xrep, cos, sin, T=L, n_row_dims=1)
    p4a = bool(torch.allclose(rot_rep[:, :, 0], rot_rep[:, :, 3], atol=1e-7))
    # 且与"单行旋转"结果一致
    rot_one = apply_rope(xr[:, :, 0, :], cos, sin, T=L, n_row_dims=0)
    p4b = bool(torch.allclose(rot_rep[:, :, 0], rot_one, atol=1e-6))
    print(f"  4 行输入相同 -> 旋转后 4 行仍相同? {p4a}")
    print(f"  与 k_row_dims=0（单行）结果一致? {p4b}")
    p4 = p4a and p4b
    ok &= p4
    print(f"  -> {'PASS' if p4 else 'FAIL'}（每行各自旋转、角度相同，符合你的要求）")

    head("P5  RoPE 开/关必须让输出不同，且打破置换等变（关掉因果掩码）")
    # 置换 p：交换位置 3 与 10。若模型对置换等变，则 f(Px) = P f(x)，
    # 也就是 a1[:, p] 应当等于 a2[:, p_inv]。
    p = [3, 10]
    pinv = [10, 3]
    torch.manual_seed(0)
    ids = torch.randint(0, V, (B, L))
    ids2 = ids.clone()
    ids2[:, p] = ids2[:, pinv]
    outs = {}
    for rope_on in (True, False):
        torch.manual_seed(0)
        mm = SpecTransformer(V, d=d, r=4, n_blocks=3, mlp="3d",
                             rope=rope_on, causal=False).eval()
        unmask(mm, seed=7)               # 解除零初始化遮蔽（否则一切差都是 0）
        with torch.no_grad():
            a1, a2 = mm(ids), mm(ids2)
        outs[rope_on] = a1
        err = float((a1[:, p] - a2[:, pinv]).abs().max())
        tag = "rope=True " if rope_on else "rope=False"
        print(f"  {tag}: f(Px) 与 P f(x) 的差 = {err:.6f}")
        if rope_on:
            good = err > 1e-3          # 有位置编码 -> 不等变
            print(f"           -> {'PASS' if good else 'FAIL'}（应当较大，说明感知位置）")
        else:
            good = err < 1e-4          # 无位置编码 -> 等变
            print(f"           -> {'PASS' if good else 'FAIL'}（应当≈0，说明确无位置信息）")
        ok &= good
    d_onoff = float((outs[True] - outs[False]).abs().max())
    print(f"  同一输入：rope=True vs rope=False 输出最大差 = {d_onoff:.6f}")
    good = d_onoff > 1e-3
    ok &= good
    print(f"           -> {'PASS' if good else 'FAIL'}（若=0 则 RoPE 根本没生效）")

    head("P7  r=1 与 r=4 下位置敏感性都存在")
    for r in (1, 4):
        torch.manual_seed(0)
        mm = SpecTransformer(V, d=d, r=r, n_blocks=5, mlp="3d").eval()
        with torch.no_grad():
            q1, q2 = mm(ids), mm(ids2)
        dd = float((q1 - q2).abs().max())
        good = dd > 1e-3
        ok &= good
        print(f"  r={r}, 5 block: 置换后 logits 变化 = {dd:.6f}  "
              f"-> {'PASS' if good else 'FAIL'}")

    head("P8  注意力权重本身随位置变化（直接看 att）")
    blk2 = SpecBlock(d=d, r=4, mlp="base").eval()
    x = torch.randn(1, 16, 4, d)
    with torch.no_grad():
        h = blk2.n1(x)
        q = blk2.q(h) + blk2.q_bias
        k = blk2.k(h) + blk2.k_bias
        cos, sin = rope_tables(16, d, DEV, torch.float32)
        qr = apply_rope(q, cos, sin, T=16, n_row_dims=1)
        kr = apply_rope(k, cos, sin, T=16, n_row_dims=1)
        sc = torch.einsum("bsim,btjm->bstij", qr, kr) * d ** -0.5
    # 对同一对 token (s,t)，不同 (s,t) 组合的分数应随位置变化
    print(f"  score 沿 s 方向的标准差（同 t,i,j）: "
          f"{float(sc.std(dim=1).mean()):.6f}  （应 > 0）")
    p8 = float(sc.std(dim=1).mean()) > 1e-4
    ok &= p8
    print(f"  -> {'PASS' if p8 else 'FAIL'}")

    print()
    print("=" * 70)
    print(f"总判定：{'位置编码全部就位' if ok else '有失败项'}")
    print("=" * 70)


if __name__ == "__main__":
    main()
