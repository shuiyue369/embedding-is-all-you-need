# -*- coding: utf-8 -*-
"""在本机 GPU 上实测训练速度与显存上限，找出最佳配置。

用法: python bench_local.py
"""
import os
import sys
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "models"))

import torch
import torch.nn.functional as F

from rowmodel_spec import SpecTransformer

V, D, NB, L = 4002, 256, 5, 128
dev = "cuda"


def make(r=2, ckpt=False):
    torch.manual_seed(0)
    m = SpecTransformer(vocab=V, d=D, r=r, n_blocks=NB, mlp_ratio=4, dropout=0.0,
                        norm="row", mlp="3d", j_mode="sqrt", rope=True, causal=True,
                        readout="mean", row_init="orth", mlp_init="identity").to(dev)
    return m


def bench(bs, dtype, steps=6, warm=2, ckpt=False):
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        m = make(ckpt=ckpt)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        x = torch.randint(0, V, (bs, L), device=dev)
        y = torch.randint(0, V, (bs, L), device=dev)

        def one():
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=dtype):
                o, _ = m(x, return_states=True)
                loss = F.cross_entropy(o.reshape(-1, o.shape[-1]), y.reshape(-1))
            loss.backward()
            opt.step()

        for _ in range(warm):
            one()
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(steps):
            one()
        torch.cuda.synchronize()
        dt = (time.time() - t0) / steps
        peak = torch.cuda.max_memory_allocated() / 2**20
        del m, opt, x, y
        torch.cuda.empty_cache()
        return dt, peak, bs * L / dt / 1000.0
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return None


def main():
    print(f"配置: 5 block, d={D}, L={L}, vocab={V}")
    print(f"{'dtype':>7}{'bs':>5}{'ms/step':>10}{'峰值MiB':>10}{'ktok/s':>10}")
    print("-" * 44)
    for name, dt in (("bf16", torch.bfloat16), ("fp16", torch.float16)):
        for bs in (16, 32, 48, 64, 96, 128):
            res = bench(bs, dt)
            if res is None:
                print(f"{name:>7}{bs:>5}{'OOM':>10}")
            else:
                sec, peak, tps = res
                print(f"{name:>7}{bs:>5}{sec*1000:>10.1f}{peak:>10.0f}{tps:>10.1f}")
        print()


if __name__ == "__main__":
    main()
