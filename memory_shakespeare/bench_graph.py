# -*- coding: utf-8 -*-
"""CUDA graph capture of the whole training step (bf16, no grad scaler)."""
import time

import torch
import torch.nn.functional as F

from model import build_model

torch.backends.cudnn.benchmark = True
dev = "cuda"
B, T = 12, 64
model, cfg = build_model("memory", vocab_size=256, n=14, m=794, stride=12,
                         n_layer=7, n_head=7, latent_mult=4)
model = model.to(dev)
model.use_checkpoint = False
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, capturable=True)
x = torch.randint(0, 256, (B, T), device=dev)
y = torch.randint(0, 256, (B, T), device=dev)


def raw_step():
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits = model(x)
        loss = F.cross_entropy(logits.float().reshape(-1, 256), y.reshape(-1))
    loss.backward()
    opt.step()
    return loss


for _ in range(10):
    raw_step()
torch.cuda.synchronize()


def timeit(fn, n=30):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / n * 1000


print("eager bf16 + fused AdamW: %.2f ms/step" % timeit(raw_step))

# capture
g = torch.cuda.CUDAGraph()
torch.cuda.synchronize()
try:
    with torch.cuda.graph(g):
        static_loss = raw_step()
    def graph_step():
        g.replay()
    print("cuda graph             : %.2f ms/step" % timeit(graph_step))
    print("loss value:", float(static_loss))
except Exception as exc:
    print("cuda graph failed:", str(exc)[:300])
