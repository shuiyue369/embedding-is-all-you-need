# -*- coding: utf-8 -*-
"""Cut the CPU overhead: fused AdamW, torch.compile, both."""
import time

import torch
import torch.nn.functional as F

from model import build_model

torch.backends.cudnn.benchmark = True
dev = "cuda"
B, T = 12, 64
x = torch.randint(0, 256, (B, T), device=dev)
y = torch.randint(0, 256, (B, T), device=dev)


def make(fused=False, compile_model=False):
    model, cfg = build_model("memory", vocab_size=256, n=14, m=794, stride=12,
                             n_layer=7, n_head=7, latent_mult=4)
    model = model.to(dev)
    model.use_checkpoint = False
    if compile_model:
        model = torch.compile(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=fused)
    scaler = torch.amp.GradScaler("cuda")

    def step():
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(x)
            loss = F.cross_entropy(logits.float().reshape(-1, 256), y.reshape(-1))
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

    return step


def timeit(fn, n=20, warm=5):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / n * 1000


print("baseline        : %.2f ms" % timeit(make()))
print("fused AdamW     : %.2f ms" % timeit(make(fused=True)))
try:
    t0 = time.time()
    s = make(compile_model=True)
    timeit(s, n=3, warm=2)
    print("torch.compile   : %.2f ms (compile took %.0f s)" % (timeit(s, n=20, warm=3), time.time() - t0))
except Exception as exc:
    print("torch.compile failed:", str(exc)[:200])
