# -*- coding: utf-8 -*-
"""用 autograd profiler 定位显存热点：哪一步最吃显存。

用法: python mem_profile.py [r] [batch] [blocks]
"""
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "models"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "models"))

import torch
import torch.nn.functional as F

from rowmodel_spec import SpecTransformer

r = int(sys.argv[1]) if len(sys.argv) > 1 else 4
B = int(sys.argv[2]) if len(sys.argv) > 2 else 8
NB = int(sys.argv[3]) if len(sys.argv) > 3 else 2
L, D, V = 128, 256, 4002

dev = "cuda"
torch.manual_seed(0)
m = SpecTransformer(vocab=V, d=D, r=r, n_blocks=NB, mlp_ratio=4, dropout=0.0,
                    norm="row", mlp="3d", j_mode="sqrt", rope=True, causal=True,
                    readout="mean", row_init="orth", mlp_init="identity").to(dev)
opt = torch.optim.AdamW(m.parameters(), lr=1e-3)

x = torch.randint(0, V, (B, L), device=dev)
y = torch.randint(0, V, (B, L), device=dev)


def step():
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        o, _ = m(x, return_states=True)
        loss = F.cross_entropy(o.reshape(-1, o.shape[-1]), y.reshape(-1))
    loss.backward()
    opt.step()


# 预热
step()
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()

with torch.autograd.profiler.profile(use_cuda=True, profile_memory=True) as prof:
    step()
torch.cuda.synchronize()

peak = torch.cuda.max_memory_allocated()
print(f"配置: r={r}, batch={B}, blocks={NB}, L={L}, d={D}")
print(f"单步峰值显存 (max_memory_allocated): {peak/2**20:.1f} MiB")
print()

rows = []
for evt in prof.key_averages():
    mem = getattr(evt, "self_cuda_memory_usage", 0) or 0
    if mem != 0:
        rows.append((abs(mem), mem, evt.key, evt.count))
rows.sort(reverse=True)

print(f"{'op':<52}{'self峰值MiB':>12}{'次数':>6}")
print("-" * 72)
for _, mem, key, cnt in rows[:18]:
    k = key if len(key) <= 50 else key[:47] + "..."
    print(f"{k:<52}{mem/2**20:>12.1f}{cnt:>6}")
print()
tot = sum(m for _, m, _, _ in rows if m > 0)
print(f"正内存 op 合计（self）: {tot/2**20:.1f} MiB")
