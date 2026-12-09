# -*- coding: utf-8 -*-
"""硬性断言：r=1 时跨行注意力与标准 4 头注意力必须**逐元素完全相等**。

**踩过的坑（必须记住）**：
  不能用 `_attn_out` 或整个 block 的输出做断言 —— `self.o.weight` 是**零初始化**，
  所以 `_attn_out` 恒等于 0，"两版输出差 0"其实是 0==0 的假通过。
  必须
    (1) 直接比 `_attn`（投影之前）的输出；
    (2) 或者把输出投影设成非零再去比。
  下面两条都做。
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rowmodel_v2 import BlockV2, MixTransformerV2  # noqa

DEV = "cpu"          # 用 CPU，排除 GPU 非确定性


def copy_(src, dst):
    sd, dd = src.state_dict(), dst.state_dict()
    for k in sd:
        assert k in dd and sd[k].shape == dd[k].shape, f"参数不匹配: {k}"
        dd[k] = sd[k].clone()
    dst.load_state_dict(dd)
    for k in dd:
        assert k in sd, f"目标多出参数: {k}"


def main():
    d, T, B, H = 256, 16, 2, 4
    ok = True
    print("断言口径：直接比 _attn（不使用零初始化的输出投影）")
    print()
    for causal in (False, True):
        for r in (1, 4):
            torch.manual_seed(0)
            a = BlockV2(d=d, r=r, n_heads=H, attn="row").eval()
            b = BlockV2(d=d, r=r, n_heads=H, attn="cross").eval()
            copy_(a, b)
            sa = torch.cat([p.reshape(-1) for p in a.parameters()])
            sb = torch.cat([p.reshape(-1) for p in b.parameters()])
            assert torch.equal(sa, sb), "参数复制失败"
            x = torch.randn(B, T, r, d)
            with torch.no_grad():
                ca = a._attn(x, causal=causal)
                cb = b._attn(x, causal=causal)
                # 非零输出投影下的 _attn_out
                a.o.weight.normal_(std=d ** -0.5)
                b.o.weight.copy_(a.o.weight)
                oa = a._attn_out(x, causal=causal)
                ob = b._attn_out(x, causal=causal)
            d_attn = (ca - cb).abs().max().item()
            d_out = (oa - ob).abs().max().item()
            tag = "causal" if causal else "非causal"
            if r == 1:
                good = d_attn < 1e-6 and d_out < 1e-6
                print(f"r=1 {tag}: _attn 差={d_attn:.3e}  _attn_out 差={d_out:.3e}"
                      f"  -> {'OK 严格相等' if good else 'FAIL 不相等'}")
            else:
                good = d_attn > 1e-4 and d_out > 1e-4
                print(f"r={r} {tag}: _attn 差={d_attn:.3e}  _attn_out 差={d_out:.3e}"
                      f"  -> {'OK 跨行生效' if good else 'FAIL 跨行无效'}")
            ok &= good

    print()
    torch.manual_seed(0)
    ma = MixTransformerV2(100, d=d, r=1, n_blocks=2, n_heads=H, attn="row").eval()
    mb = MixTransformerV2(100, d=d, r=1, n_blocks=2, n_heads=H, attn="cross").eval()
    copy_(ma, mb)
    with torch.no_grad():
        for ba, bb in zip(ma.blocks, mb.blocks):
            ba.o.weight.normal_(std=d ** -0.5)
            bb.o.weight.copy_(ba.o.weight)
    ids = torch.randint(0, 100, (B, T))
    with torch.no_grad():
        oa, ob = ma(ids), mb(ids)
    dl = (oa - ob).abs().max().item()
    print(f"整个模型 r=1（输出投影非零）：logits 最大差 = {dl:.3e} -> "
          f"{'OK 两版同构' if dl < 1e-5 else 'FAIL 仍有差异'}")
    ok &= dl < 1e-5
    print()
    print("总判定：", "通过 OK" if ok else "未通过 FAIL")


if __name__ == "__main__":
    main()
