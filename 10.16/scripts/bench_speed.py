# -*- coding: utf-8 -*-
"""速度标定：找 d=256 下能接受的 batch / r / block 组合，避免一次性开太大。"""
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rowmodel import RowTransformer  # noqa

DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("device", DEV, torch.cuda.get_device_name(0) if DEV == "cuda" else "")
V = 2000


def bench(r, batch, T, blocks, heads=4, iters=12, warmup=5):
    m = RowTransformer(V, d=256, r=r, n_blocks=blocks, n_heads=heads,
                       dropout=0.1, causal=True).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
    ids = torch.randint(0, V, (batch, T), device=DEV)
    y = torch.randint(0, V, (batch, T), device=DEV)
    m.train()
    peak = 0
    for i in range(warmup + iters):
        if DEV == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda")):
            out = m(ids)
            loss = torch.nn.functional.cross_entropy(
                out.reshape(-1, out.shape[-1]), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if DEV == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        if i >= warmup:
            peak = max(peak, torch.cuda.max_memory_allocated() / 2 ** 20 if DEV == "cuda" else 0)
            yield dt
    del m, opt
    torch.cuda.empty_cache()


for blocks in (2,):
    for r in (1, 4, 8, 16):
        for batch, T in ((16, 128), (32, 128), (64, 128)):
            try:
                ts = list(bench(r, batch, T, blocks))
                s = sum(ts) / len(ts)
                toks = batch * T
                print(f"blocks={blocks} r={r:>2} batch={batch:>3} T={T} "
                      f"-> {s*1000:7.1f} ms/step  {1/s:5.2f} steps/s  "
                      f"{toks/s/1000:7.1f}k tok/s", flush=True)
            except RuntimeError as e:
                print(f"blocks={blocks} r={r} batch={batch} T={T} -> OOM/ERR {str(e)[:90]}", flush=True)
                torch.cuda.empty_cache()
