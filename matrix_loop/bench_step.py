# -*- coding: utf-8 -*-
"""单步前向+反向的耗时/显存基准（不含数据加载）。"""
import argparse
import time

import torch

from model_matrix_loop import MatrixLoopConfig, MatrixLoopLM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--r", type=int, default=4)
    ap.add_argument("--K", type=int, default=1)
    ap.add_argument("--T", type=int, default=512)
    ap.add_argument("--B", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--steps", type=int, default=15)
    a = ap.parse_args()

    dev = "cuda"
    cfg = MatrixLoopConfig(vocab_size=6400, block_size=a.T, d=a.d, r=a.r,
                           n_layer=a.layers, n_head=a.heads, n_rounds=a.K)
    m = MatrixLoopLM(cfg).to(dev).train()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
    x = torch.randint(0, 6400, (a.B, a.T), device=dev)
    y = torch.randint(0, 6400, (a.B, a.T), device=dev)

    def step():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = m(x)["logits"]
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return loss.item()

    for _ in range(a.warmup):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for _ in range(a.steps):
        loss = step()
    torch.cuda.synchronize()
    dt = (time.time() - t0) / a.steps
    tok = a.B * a.T / dt
    print(f"d={a.d} L={a.layers} r={a.r} K={a.K} T={a.T} B={a.B} | "
          f"{dt*1000:.0f} ms/step  {tok/1000:.1f}k tok/s  "
          f"peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB  loss={loss:.3f}")


if __name__ == "__main__":
    main()
