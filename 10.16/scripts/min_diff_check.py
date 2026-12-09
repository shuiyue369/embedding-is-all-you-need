# -*- coding: utf-8 -*-
"""最小化：把 r=1 / r=4 两个分支的 _attn 与 _attn_out 差异全部打印出来。"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rowmodel_v2 import BlockV2  # noqa

DEV = "cpu"          # 用 CPU，排除 GPU 非确定性
d, T, B, H = 256, 8, 2, 4


def cp(src, dst):
    sd, dd = src.state_dict(), dst.state_dict()
    for k in sd:
        dd[k] = sd[k].clone()
    dst.load_state_dict(dd)


for r in (1, 4):
    for causal in (False, True):
        torch.manual_seed(0)
        a = BlockV2(d=d, r=r, n_heads=H, attn="row").eval()
        b = BlockV2(d=d, r=r, n_heads=H, attn="cross").eval()
        cp(a, b)
        # 确认参数真的一样
        sa = torch.cat([p.reshape(-1) for p in a.parameters()])
        sb = torch.cat([p.reshape(-1) for p in b.parameters()])
        same_params = bool(torch.equal(sa, sb))
        x = torch.randn(B, T, r, d)
        with torch.no_grad():
            ca = a._attn(x, causal)
            cb = b._attn(x, causal)
            oa = a._attn_out(x, causal)
            ob = b._attn_out(x, causal)
            za = a(x, causal)
            zb = b(x, causal)
        print(f"r={r} causal={causal}")
        print(f"   参数完全一致? {same_params}")
        print(f"   _attn     差={float((ca-cb).abs().max()):.6e}  "
              f"|ca|={float(ca.abs().mean()):.6f} |cb|={float(cb.abs().mean()):.6f}")
        print(f"   _attn_out 差={float((oa-ob).abs().max()):.6e}  "
              f"|oa|={float(oa.abs().mean()):.6f} |ob|={float(ob.abs().mean()):.6f}")
        print(f"   block     差={float((za-zb).abs().max()):.6e}")
        if r == 1:
            print(f"   -> r=1 必须全为 0: "
                  f"{'通过' if max(float((ca-cb).abs().max()), float((oa-ob).abs().max())) < 1e-6 else '失败'}")
        else:
            print(f"   -> r>1 应当 >0: "
                  f"{'跨行生效' if float((oa-ob).abs().max()) > 1e-5 else '**跨行无效**'}")
        print()
