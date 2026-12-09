# -*- coding: utf-8 -*-
"""进一步压榨本机 GPU：更小批次、torch.compile、TF32、梯度累积。"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "models"))

import torch
import torch.nn.functional as F

from rowmodel_spec import SpecTransformer

V, D, NB, L, R = 4002, 256, 5, 128, 2
dev = "cuda"


def make():
    torch.manual_seed(0)
    return SpecTransformer(vocab=V, d=D, r=R, n_blocks=NB, mlp_ratio=4, dropout=0.0,
                           norm="row", mlp="3d", j_mode="sqrt", rope=True, causal=True,
                           readout="mean", row_init="orth",
                           mlp_init="identity").to(dev)


def run(bs, dtype, steps=6, warm=2, compile_=False, accum=1):
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        m = make()
        if compile_:
            m = torch.compile(m)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        xs = [torch.randint(0, V, (bs, L), device=dev) for _ in range(accum)]
        ys = [torch.randint(0, V, (bs, L), device=dev) for _ in range(accum)]

        def one():
            opt.zero_grad(set_to_none=True)
            for k in range(accum):
                with torch.autocast("cuda", dtype=dtype):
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
        del m, opt, xs, ys
        torch.cuda.empty_cache()
        return dt, peak, bs * accum * L / dt / 1000.0
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return None
    except Exception as e:
        torch.cuda.empty_cache()
        print(f"    [失败] {type(e).__name__}: {str(e)[:120]}")
        return None


def main():
    fp16 = torch.float16
    print("=== 1. 小批次扫描（fp16, 5 block, r=2）===")
    print(f"{'bs':>5}{'ms/step':>10}{'峰值MiB':>10}{'ktok/s':>10}")
    best = None
    for bs in (4, 8, 12, 16, 24, 32):
        r = run(bs, fp16)
        if r:
            sec, peak, tps = r
            print(f"{bs:>5}{sec*1000:>10.1f}{peak:>10.0f}{tps:>10.1f}")
            if best is None or tps > best[1]:
                best = (bs, tps)
    print(f"  -> 最佳 bs={best[0]}, {best[1]:.1f} ktok/s")

    print("\n=== 2. TF32（影响 fp32 运算，如 softmax/norm）===")
    for flag in (False, True):
        torch.backends.cuda.matmul.allow_tf32 = flag
        torch.backends.cudnn.allow_tf32 = flag
        r = run(16, fp16)
        if r:
            print(f"  TF32={'开' if flag else '关'}: {r[2]:.1f} ktok/s")
    torch.backends.cuda.matmul.allow_tf32 = False

    print("\n=== 3. 梯度累积（用小批次模拟大批次）===")
    for bs, acc in ((16, 1), (16, 4), (16, 8), (8, 16)):
        r = run(bs, fp16, accum=acc)
        if r:
            print(f"  bs={bs} x accum={acc} (等效 bs={bs*acc}): "
                  f"{r[2]:.1f} ktok/s, 峰值 {r[1]:.0f} MiB")

    print("\n=== 4. torch.compile ===")
    r = run(16, fp16, compile_=True)
    if r:
        print(f"  编译后: {r[2]:.1f} ktok/s, 峰值 {r[1]:.0f} MiB")
    else:
        print("  编译失败或不支持（Windows 上 inductor 常缺 triton）")


if __name__ == "__main__":
    main()
