# -*- coding: utf-8 -*-
"""Profile the memory block: where does the time go?"""
import time

import torch
import torch.nn.functional as F

from model import build_model

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
dev = "cuda"

model, cfg = build_model("memory", vocab_size=256, n=20, m=200, n_layer=8,
                         n_head=8, latent_mult=4)
model = model.to(dev)
model.use_checkpoint = False
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
scaler = torch.amp.GradScaler("cuda")

B, T = 12, 64
x = torch.randint(0, 256, (B, T), device=dev)
y = torch.randint(0, 256, (B, T), device=dev)


def step():
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        logits = model(x)
        loss = F.cross_entropy(logits.float().reshape(-1, 256), y.reshape(-1))
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()


for _ in range(5):
    step()
torch.cuda.synchronize()

n = 20
t0 = time.time()
for _ in range(n):
    step()
torch.cuda.synchronize()
print("current impl: %.1f ms/step" % ((time.time() - t0) / n * 1000))

# component timing: one block forward/backward
blk = model.blocks[0]
z = torch.randn(B, T, cfg.d_model, device=dev) * 0.1
for _ in range(3):
    r, _, _ = blk.memory_forward(z)
torch.cuda.synchronize()
t0 = time.time()
for _ in range(20):
    r, _, _ = blk.memory_forward(z)
torch.cuda.synchronize()
print("memory_forward (block0): %.2f ms" % ((time.time() - t0) / 20 * 1000))

with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof_ctx:
    for _ in range(10):
        step()
torch.cuda.synchronize()
print(prof_ctx.key_averages().table(sort_by="cuda_time_total", row_limit=12))
