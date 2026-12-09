# -*- coding: utf-8 -*-
"""VRAM/speed of the 124M config at T=1024 for several micro-batch sizes."""
import time

import torch
import torch.nn.functional as F

from model import build_model

DEV = "cuda"
CFG = dict(vocab_size=50257, block_size=1024, n=24, m=2520, stride=39,
           n_layer=12, n_head=12, latent_mult=4, d_attn=672)

model, cfg = build_model("memory", model_seed=0, **CFG)
model = model.to(DEV)
model.use_checkpoint = False
opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
scaler = torch.amp.GradScaler("cuda")
T = 1024

for mb in (1, 2, 4):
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
        print("micro_batch %d: %.2f s/step | %.0f MB peak | %.0f tok/s"
              % (mb, dt, torch.cuda.max_memory_allocated() / 2**20, mb * T / dt), flush=True)
    except torch.cuda.OutOfMemoryError:
        print("micro_batch %d: OOM" % mb, flush=True)
        break
    del x, y
    torch.cuda.empty_cache()
