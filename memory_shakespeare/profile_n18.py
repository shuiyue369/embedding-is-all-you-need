# -*- coding: utf-8 -*-
"""Where does the 42 ms/step of the n=18 config go?"""
import time

import torch
import torch.nn.functional as F

from model import build_model

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
dev = "cuda"

model, cfg = build_model("memory", vocab_size=256, n=18, m=700, stride=11,
                         n_layer=6, n_head=9, latent_mult=4)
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
t0 = time.time()
for _ in range(20):
    step()
torch.cuda.synchronize()
print("full step: %.2f ms" % ((time.time() - t0) / 20 * 1000))

blk = model.blocks[0]
z = (torch.randn(B, T, cfg.d_model, device=dev) * 0.1).detach().requires_grad_(True)
feat, BB, TT = blk._scan(z.detach())
hidden = F.gelu(feat).detach()


def timeit(fn, n=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / n * 1000


print("scan   fwd+bwd: %.2f ms" % timeit(lambda: blk._scan(z)[0].sum().backward()))
print("readout fwd   : %.2f ms" % timeit(lambda: blk._readout(hidden, B * T)))
h2 = hidden.clone().requires_grad_(True)
print("readout fwd+bwd: %.2f ms" % timeit(lambda: blk._readout(h2, B * T).sum().backward()))
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof_ctx:
    for _ in range(10):
        step()
torch.cuda.synchronize()
print(prof_ctx.key_averages().table(sort_by="cuda_time_total", row_limit=10))
