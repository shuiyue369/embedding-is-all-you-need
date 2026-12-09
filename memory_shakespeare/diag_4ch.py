# -*- coding: utf-8 -*-
import torch
import torch.nn.functional as F
from model import build_model

CFG = dict(vocab_size=50257, block_size=1024, n=24, m=1008, stride=24,
           n_layer=12, n_head=26, d_attn=1664, n_channel=4, latent_mult=4)
model, cfg = build_model("memory", model_seed=0, **CFG)
model = model.cuda(); model.use_checkpoint = False
print("after build: %.0f MB" % (torch.cuda.max_memory_allocated() / 2**20))
opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
T = 1024
for mb in (1, 2):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    x = torch.randint(0, 50257, (mb, T), device="cuda")
    y = torch.randint(0, 50257, (mb, T), device="cuda")
    try:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        print("mb %d forward peak: %.0f MB" % (mb, torch.cuda.max_memory_allocated() / 2**20), flush=True)
        loss = F.cross_entropy(logits.float().reshape(-1, 50257), y.reshape(-1))
        loss.backward()
        print("mb %d fwd+bwd peak: %.0f MB" % (mb, torch.cuda.max_memory_allocated() / 2**20), flush=True)
        opt.zero_grad(set_to_none=True)
    except torch.cuda.OutOfMemoryError as e:
        print("mb %d OOM: %s" % (mb, str(e)[:120]), flush=True)
    del x, y
    torch.cuda.empty_cache()
