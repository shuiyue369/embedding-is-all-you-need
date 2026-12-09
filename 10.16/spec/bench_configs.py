# -*- coding: utf-8 -*-
"""在最佳设置（fp16, bs=16, accum=8）下测各候选配置的吞吐，给出训练时间估算。"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "models"))

import torch
import torch.nn.functional as F

from rowmodel_spec import SpecTransformer

V, L = 4002, 128
dev = "cuda"
BS, ACCUM = 16, 8


def bench(d, r, nb, steps=5, warm=2):
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(0)
        m = SpecTransformer(vocab=V, d=d, r=r, n_blocks=nb, mlp_ratio=4, dropout=0.0,
                            norm="row", mlp="3d", j_mode="sqrt", rope=True, causal=True,
                            readout="mean", row_init="orth",
                            mlp_init="identity").to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        xs = [torch.randint(0, V, (BS, L), device=dev) for _ in range(ACCUM)]
        ys = [torch.randint(0, V, (BS, L), device=dev) for _ in range(ACCUM)]

        def one():
            opt.zero_grad(set_to_none=True)
            for k in range(ACCUM):
                with torch.autocast("cuda", dtype=torch.float16):
                    o, _ = m(xs[k], return_states=True)
                    loss = F.cross_entropy(o.reshape(-1, o.shape[-1]), ys[k].reshape(-1)) / ACCUM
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
        params = sum(p.numel() for p in m.parameters())
        del m, opt, xs, ys
        torch.cuda.empty_cache()
        return dt, peak, BS * ACCUM * L / dt / 1000.0, params
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return None


def main():
    print(f"设置: fp16, bs={BS}, accum={ACCUM} (等效批次 {BS*ACCUM}), L={L}")
    print(f"{'配置':<26}{'参数':>10}{'峰值MiB':>9}{'ktok/s':>9}{'1.2B耗时':>10}{'300M耗时':>10}")
    print("-" * 78)
    cfgs = [
        ("r=1  d=256 b=5（基线）", 256, 1, 5),
        ("r=2  d=256 b=5（本轮）", 256, 2, 5),
        ("r=4  d=128 b=5（成本最优）", 128, 4, 5),
        ("r=2  d=256 b=1（浅而宽）", 256, 2, 1),
        ("r=2  d=256 b=12（深）", 256, 2, 12),
    ]
    for name, d, r, nb in cfgs:
        res = bench(d, r, nb)
        if res is None:
            print(f"{name:<26}{'OOM':>10}")
            continue
        dt, peak, tps, params = res
        h12 = 1200e6 / (tps * 1000) / 3600
        h03 = 300e6 / (tps * 1000) / 3600
        print(f"{name:<26}{params:>10,}{peak:>9.0f}{tps:>9.1f}{h12:>9.1f}h{h03:>9.1f}h")


if __name__ == "__main__":
    main()
