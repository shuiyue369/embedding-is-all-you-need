# -*- coding: utf-8 -*-
"""测用户指定的 4 个配置：参数量、显存、吞吐、耗时估算。"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "models"))

import torch
import torch.nn.functional as F

from rowmodel_spec import SpecTransformer

V, L = 4002, 128
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

CFGS = [
    ("1) r=4 d=256 b=5", 256, 4, 5),
    ("2) r=1 d=512 b=2", 512, 1, 2),
    ("3) r=2 d=512 b=2", 512, 2, 2),
    ("4) r=4 d=512 b=4", 512, 4, 4),
]


def bench(d, r, nb, bs, accum, steps=4, warm=2):
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(0)
        m = SpecTransformer(vocab=V, d=d, r=r, n_blocks=nb, mlp_ratio=4, dropout=0.0,
                            norm="row", mlp="3d", j_mode="sqrt", rope=True, causal=True,
                            readout="mean", row_init="orth",
                            mlp_init="identity").to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        xs = [torch.randint(0, V, (bs, L), device=dev) for _ in range(accum)]
        ys = [torch.randint(0, V, (bs, L), device=dev) for _ in range(accum)]

        def one():
            opt.zero_grad(set_to_none=True)
            for k in range(accum):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o, _ = m(xs[k], return_states=True)
                    loss = F.cross_entropy(o.reshape(-1, o.shape[-1]), ys[k].reshape(-1)) / accum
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
        par = sum(p.numel() for p in m.parameters())
        del m, opt, xs, ys
        torch.cuda.empty_cache()
        return par, peak, bs * accum * L / dt / 1000.0
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return None
    except Exception as e:
        torch.cuda.empty_cache()
        print(f"      [错误] {type(e).__name__}: {str(e)[:100]}")
        return None


def main():
    print(f"设 bs=16, accum=8（等效 128）, bf16, TF32 开, L={L}")
    print(f"{'配置':<20}{'参数':>12}{'峰值MiB':>9}{'ktok/s':>9}"
          f"{'300M':>8}{'1.2B':>9}")
    print("-" * 72)
    for name, d, r, nb in CFGS:
        res = bench(d, r, nb, 16, 8)
        if res is None:
            print(f"{name:<20}{'OOM（需减小批次）':>12}")
            continue
        par, peak, tps = res
        print(f"{name:<20}{par:>12,}{peak:>9.0f}{tps:>9.1f}"
              f"{300e6/(tps*1000)/3600:>7.1f}h{1200e6/(tps*1000)/3600:>8.1f}h")


if __name__ == "__main__":
    main()
