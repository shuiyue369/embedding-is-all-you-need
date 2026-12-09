# -*- coding: utf-8 -*-
"""Speed/VRAM of the 4-channel 124.35M config."""
import time

import torch
import torch.nn.functional as F

from model import build_model

CFG = dict(vocab_size=50257, block_size=1024, n=24, m=1008, stride=24,
           n_layer=12, n_head=26, d_attn=1664, n_channel=4, latent_mult=4)
model, cfg = build_model("memory", model_seed=0, **CFG)
model = model.cuda()
model.use_checkpoint = False
opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
print("params", sum(p.numel() for p in model.parameters()), "s", cfg.s, "r", cfg.r,
      "coverage %.4f" % cfg.coverage, flush=True)
T = 1024
for mb in (6, 4):
    x = torch.randint(0, 50257, (mb, T), device="cuda")
    y = torch.randint(0, 50257, (mb, T), device="cuda")
    try:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
                loss = F.cross_entropy(logits.float().reshape(-1, 50257), y.reshape(-1))
            loss.backward(); opt.step()
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
                loss = F.cross_entropy(logits.float().reshape(-1, 50257), y.reshape(-1))
            loss.backward(); opt.step()
        torch.cuda.synchronize()
        dt = (time.time() - t0) / 3
        print("batch %d: %.2f s/step | %.0f MB | %.0f tok/s"
              % (mb, dt, torch.cuda.max_memory_allocated() / 2**20, mb * T / dt), flush=True)
    except torch.cuda.OutOfMemoryError:
        print("batch %d: OOM" % mb, flush=True)
    del x, y; torch.cuda.empty_cache()
