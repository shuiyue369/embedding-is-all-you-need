# -*- coding: utf-8 -*-
"""显存与吞吐基准：给定 r / micro / T，测 fwd+bwd 的峰值显存与 token/s。

用法: python3 bench.py --r 4 --micro 4
"""
import argparse
import time

import torch

from gpt2_matrix import build

T = 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r", type=int, default=1)
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--ctx", type=int, default=T)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=6)
    ap.add_argument("--compile", action="store_true")
    args = ap.parse_args()

    dev = "cuda"
    torch.manual_seed(0)
    m = build(r=args.r).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, betas=(0.9, 0.95), fused=True)
    run = torch.compile(m) if args.compile else m

    x = torch.randint(0, 50257, (args.micro, args.ctx), device=dev)
    y = torch.randint(0, 50257, (args.micro, args.ctx), device=dev)

    for _ in range(args.warmup):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s, _c = run.loss(x, y, chunk=256, reduction="sum")
        s.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    for _ in range(args.iters):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s, _c = run.loss(x, y, chunk=256, reduction="sum")
        s.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    dt = (time.time() - t0) / args.iters

    tok = args.micro * args.ctx
    peak = torch.cuda.max_memory_allocated() / 2 ** 30
    print(f"  r={args.r} micro={args.micro} ctx={args.ctx}  "
          f"{dt*1000:.1f} ms/step  {tok/dt/1e3:.1f}k tok/s  "
          f"峰值显存 {peak:.2f} GiB  参数 {m.n_params():,}")


if __name__ == "__main__":
    main()
