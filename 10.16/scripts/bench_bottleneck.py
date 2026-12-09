# -*- coding: utf-8 -*-
"""定位 r 变大时变慢的原因：QK-norm / softmax float 转换 / 注意力 matmul。"""
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rowmodel  # noqa
from rowmodel import RowBlock, RowTransformer  # noqa

DEV = "cuda"
V = 1000
torch.backends.cuda.matmul.allow_tf32 = True


def timed(fn, iters=8, warmup=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / iters * 1000


def make(r, B=32, T=128, d=256, H=4, qk_norm=True):
    m = RowTransformer(V, d=d, r=r, n_blocks=2, n_heads=H, qk_norm=qk_norm).to(DEV)
    ids = torch.randint(0, V, (B, T), device=DEV)
    return m, ids


for qk in (True, False):
    for r in (4, 16):
        for B in (16, 32):
            m, ids = make(r, B=B, qk_norm=qk)
            opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
            def step():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = m(ids)
                    loss = F.cross_entropy(out.reshape(-1, V), ids.reshape(-1))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            fwd = timed(lambda: m(ids))
            full = timed(step)
            print(f"qk_norm={str(qk):>5} r={r:>2} B={B:>2} T=128 | fwd {fwd:7.1f} ms | "
                  f"train {full:7.1f} ms | bwd~{full-fwd:6.1f} ms", flush=True)
            del m, opt
            torch.cuda.empty_cache()

# 单独测 QK-norm 本身的代价
print("\n--- 微基准：QK-norm 相关算子 (B*r,H,T,nh) 张量 ---")
for r in (4, 16):
    for B in (16, 32):
        x = torch.randn(B * r, 4, 128, 64, device=DEV)
        t1 = timed(lambda: x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6))
        t2 = timed(lambda: F.layer_norm(x, (64,)))
        print(f"r={r:>2} B={B:>2} shape={tuple(x.shape)} | norm除法 {t1:6.2f} ms | "
              f"layer_norm {t2:6.2f} ms", flush=True)
        del x
        torch.cuda.empty_cache()
