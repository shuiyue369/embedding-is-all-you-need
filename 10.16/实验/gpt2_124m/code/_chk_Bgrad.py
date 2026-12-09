# -*- coding: utf-8 -*-
"""验证：B 的"行选择性"方向（λ）对损失是否零梯度。

做法：保持行和 = 1 的前提下，沿 λ 方向扰动 B：
    B[i,i] += eps;  B[i,j≠i] -= eps/(r-1)   （行和不变）
若 loss 随 eps 几乎不变 → 该方向是零梯度（自锁成立）。
"""
import os
import sys

import torch

sys.path.insert(0, "/root/exp/code")
from gpt2_matrix import build                    # noqa: E402
from train_gpt2 import Shards, val_batches       # noqa: E402


@torch.no_grad()
def eval_loss(model, batches, dev="cuda", chunk=256):
    model.eval()
    tot = cnt = 0.0
    for x, y in batches:
        x, y = x.to(dev), y.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s, c = model.loss(x, y, chunk=chunk, reduction="sum")
        tot += float(s)
        cnt += c
    return tot / cnt


ck = torch.load("/root/exp/ckpt/r4_full.pt", map_location="cpu", weights_only=False)
r = ck["r"]
m = build(r=r).to("cuda")
m.load_state_dict(ck["model"])
sh = Shards(["/root/data/fineweb10B/fineweb_val_000000.bin"])
vb = val_batches(1337, sh, n_batch=6, bs=8)

base = eval_loss(m, vb)
print(f"  r=4 step {ck.get('step')}  基准 loss {base:.4f}")
print()
print("  沿 λ 方向扰动（行和保持 1）")
print("   eps      loss       Δloss")
eye = torch.eye(r, dtype=torch.bool)
for eps in (-0.20, -0.10, -0.05, 0.0, 0.05, 0.10, 0.20):
    m2 = build(r=r).to("cuda")
    m2.load_state_dict(ck["model"])
    with torch.no_grad():
        for L in range(12):
            B = m2.blocks[L].Bp
            B[eye] += eps
            B[~eye] -= eps / (r - 1)
    l = eval_loss(m2, vb)
    print(f"  {eps:+.2f}   {l:.4f}   {l-base:+.4f}")
    del m2
    torch.cuda.empty_cache()

# 对照：扰动"行和"方向（应当有明显梯度）
print()
print("  对照：扰动行和（每行所有 j 都加 eps）")
for eps in (-0.10, 0.0, 0.10):
    m3 = build(r=r).to("cuda")
    m3.load_state_dict(ck["model"])
    with torch.no_grad():
        for L in range(12):
            m3.blocks[L].Bp += eps
    l = eval_loss(m3, vb)
    print(f"  {eps:+.2f}   {l:.4f}   {l-base:+.4f}")
    del m3
    torch.cuda.empty_cache()
