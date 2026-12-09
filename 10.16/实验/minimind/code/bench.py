# -*- coding: utf-8 -*-
"""r=4 加速基准：把能用的加速手段全开，测真实吞吐与显存。

加速项：
  · bf16 autocast（矩阵乘走 bf16 tensor core）
  · TF32（fp32 matmul 走 tensor core）
  · SDPA（融合注意力，不落地 L×L）
  · fused AdamW（CUDA 单核融合更新）
  · GQA 的 kv 复制只做一次、数据 non_blocking
不用的：
  · torch.compile —— 本机无 triton，Windows 上不可用
只跑很少的迭代，避免占用用户机器。
"""
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
from smallmodel import SmallLM

dev = "cuda"
V = 6400

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")


def accel():
    print("  bf16 autocast + TF32 + SDPA + fused AdamW")


def bench(r, B, L, iters=5, warm=1):
    torch.manual_seed(0)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    m = SmallLM(V, d=512, r=r, n_blocks=8, readout="res").to(dev)
    try:
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, fused=True)
    except TypeError:
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    tr = np.load("../data/mm_train.npy", mmap_mode="r")
    rng = np.random.default_rng(0)
    st = rng.integers(0, len(tr) - L - 1, size=B)
    xb = torch.from_numpy(np.stack([np.asarray(tr[s:s + L + 1]) for s in st])).long().to(dev)

    for i in range(iters):
        if i == warm:
            torch.cuda.synchronize()
            t0 = time.time()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = m(xb[:, :-1])
            loss = F.cross_entropy(o.reshape(-1, V).float(), xb[:, 1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    torch.cuda.synchronize()
    dt = time.time() - t0
    return B * L * (iters - warm) / dt / 1000, torch.cuda.max_memory_allocated() / 1e9


if __name__ == "__main__":
    accel()
    print("  r   B    L   ktok/s   VRAM(G)   注")
    for r, B, L, note in ((4, 4, 128, "轻"), (4, 8, 128, "中"),
                          (1, 8, 128, "参照")):
        try:
            sp, gb = bench(r, B, L)
            print("  {:<3} {:<4} {:<4} {:>7.2f}   {:.2f}    {}".format(r, B, L, sp, gb, note))
        except RuntimeError as e:
            print("  {:<3} {:<4} {:<4}   OOM ({})".format(r, B, L, str(e)[:40]))
            torch.cuda.empty_cache()
