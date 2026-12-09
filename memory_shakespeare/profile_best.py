# -*- coding: utf-8 -*-
"""Where does the current best config spend its 20 ms/step?"""
import time

import torch
import torch.nn.functional as F

from model import build_model

torch.backends.cudnn.benchmark = True
dev = "cuda"
model, cfg = build_model("memory", vocab_size=256, n=14, m=794, stride=12,
                         n_layer=7, n_head=7, latent_mult=4)
model = model.to(dev)
model.use_checkpoint = False
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
scaler = torch.amp.GradScaler("cuda")

B, T = 12, 64
x = torch.randint(0, 256, (B, T), device=dev)
y = torch.randint(0, 256, (B, T), device=dev)


def step(dtype=torch.float16):
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=dtype):
        logits = model(x)
        loss = F.cross_entropy(logits.float().reshape(-1, 256), y.reshape(-1))
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()


for _ in range(5):
    step()
torch.cuda.synchronize()


def timeit(fn, n=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / n * 1000


print("fp16 autocast: %.2f ms/step" % timeit(lambda: step(torch.float16)))
print("bf16 autocast: %.2f ms/step" % timeit(lambda: step(torch.bfloat16)))

with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof_ctx:
    for _ in range(10):
        step(torch.float16)
torch.cuda.synchronize()
print(prof_ctx.key_averages().table(sort_by="cuda_time_total", row_limit=10))
