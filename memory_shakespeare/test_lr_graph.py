# -*- coding: utf-8 -*-
"""Can a tensor lr be changed after CUDA graph capture?"""
import torch

dev = "cuda"
p = torch.nn.Parameter(torch.zeros(4, device=dev))
lr = torch.tensor(1e-1, device=dev)
opt = torch.optim.AdamW([p], lr=lr, capturable=True)

p.grad = torch.ones(4, device=dev)
for _ in range(3):
    opt.step()


def one():
    p.grad = torch.ones(4, device=dev)
    opt.step()


one()
g = torch.cuda.CUDAGraph()
try:
    with torch.cuda.graph(g):
        one()
    torch.cuda.synchronize()
    before = p.clone()
    g.replay()
    torch.cuda.synchronize()
    step_with_01 = (p - before).abs().mean().item()
    lr.fill_(1e-3)
    before = p.clone()
    g.replay()
    torch.cuda.synchronize()
    step_with_0001 = (p - before).abs().mean().item()
    print("delta with lr=0.1 :", step_with_01)
    print("delta with lr=0.001:", step_with_0001)
    print("tensor lr works in graph:", abs(step_with_01 / max(step_with_0001, 1e-12) - 100) < 5)
except Exception as exc:
    print("capture failed:", str(exc)[:300])
