# -*- coding: utf-8 -*-
"""VRAM/speed of the fixed config (stride=24, s=105) for several batch sizes."""
import time

import torch
import torch.nn.functional as F

from model import build_model

DEV = "cuda"
CFG = dict(vocab_size=50257, block_size=1024, n=24, m=2520, stride=24,
           n_layer=12, n_head=12, latent_mult=4, d_attn=672)

model, cfg = build_model("memory", model_seed=0, **CFG)
model = model.to(DEV)
model.use_checkpoint = False
opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
T = 1024
print("params", sum(p.numel() for p in model.parameters()), "s", cfg.s, "r", cfg.r, flush=True)

for mb in (8, 4, 2, 1):
    x = torch.randint(0, 50257, (mb, T), device=DEV)
    y = torch.randint(0, 50257, (mb, T), device=DEV)
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
                loss = F.cross_entropy(logits.float().reshape(-1, 50257), y.reshape(-1))
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        t0 = time.time()
        n = 3
        for _ in range(n):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
                loss = F.cross_entropy(logits.float().reshape(-1, 50257), y.reshape(-1))
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        dt = (time.time() - t0) / n
        print("batch %d: %.2f s/step | %.0f MB peak | %.0f tok/s"
              % (mb, dt, torch.cuda.max_memory_allocated() / 2**20, mb * T / dt), flush=True)
    except torch.cuda.OutOfMemoryError:
        print("batch %d: OOM" % mb, flush=True)
    del x, y
    torch.cuda.empty_cache()
