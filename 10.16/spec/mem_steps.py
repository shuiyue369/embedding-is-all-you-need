# -*- coding: utf-8 -*-
"""逐步测量前向显存增量，定位最吃显存的算子。

思路：手动复现 SpecBlock.attn 的每一步，每步后读 torch.cuda.max_memory_allocated()，
其增量即为该步"新分配且被 backward 保留"的显存。

用法: python mem_steps.py [r] [batch]
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "models"))

import torch

from rowmodel_spec import SpecBlock, apply_rope, rope_tables

r = int(sys.argv[1]) if len(sys.argv) > 1 else 4
B = int(sys.argv[2]) if len(sys.argv) > 2 else 8
L, D = 128, 256
dev = "cuda"

torch.manual_seed(0)
blk = SpecBlock(d=D, r=r, mlp_ratio=4, dropout=0.0, norm="row", mlp="3d",
                j_mode="sqrt", rope=True).to(dev)

x = torch.randn(B, L, r, D, device=dev, requires_grad=True)
marks = []
prev = 0


def mark(name):
    global prev
    torch.cuda.synchronize()
    cur = torch.cuda.max_memory_allocated()
    marks.append((name, cur, cur - prev))
    prev = cur


torch.cuda.reset_peak_memory_stats()
with torch.autocast("cuda", dtype=torch.bfloat16):
    mark("起点(输入 x)")
    h = blk.n1(x)
    mark("n1 逐行 RMSNorm")
    q = blk.q(h) + blk.q_bias
    k = blk.k(h) + blk.k_bias
    v = blk.v(h) + blk.v_bias
    mark("Q/K/V 投影 (d x d, r 行各一遍)")
    cos, sin = rope_tables(L, D, x.device, q.dtype)
    q = apply_rope(q, cos, sin, T=L, n_row_dims=1)
    k = apply_rope(k, cos, sin, T=L, n_row_dims=1)
    mark("RoPE 旋转")
    score = torch.einsum("bsim,btjm->bstij", q, k) * D ** -0.5
    mark(f"score = Q.K^T  einsum  -> (B,L,L,r,r) = {B*L*L*r*r/1e6:.1f}M 元素")
    mask = torch.triu(torch.ones(L, L, dtype=torch.bool, device=dev), 1)
    score = score.masked_fill(mask[None, :, :, None, None], float("-inf"))
    mark("causal masked_fill")
    att = score.float().softmax(2)
    mark("score.float() + softmax(dim=2)  [fp32 副本]")
    att = att.masked_fill(mask[None, :, :, None, None], 0.0)
    mark("softmax 后再 masked_fill")
    out = torch.einsum("bstij,btjm->bsim", att.to(v.dtype), v)
    mark("out = att.V  einsum + 转回 bf16")
    if r > 1:
        out = out / math.sqrt(r)
    out = blk.o(out)
    mark("O 投影")
    y = x + out
    mark("残差 #1")
    h2 = blk.n2(y)
    mark("n2 逐行 RMSNorm")
    # MLP（3d）：先做行混合 B，再 fc1 -> gelu -> fc2
    mix = torch.einsum("btjd,ijd->btid", h2, blk.B)
    mark("MLP 行混合 einsum B[i,j,:] -> (B,L,r,d)")
    hh = torch.nn.functional.gelu(mix)
    mark("GELU")
    hh1 = blk.fc1(hh)
    mark("fc1 -> (B,L,r,4d)")
    hh2 = torch.nn.functional.gelu(hh1)
    mark("GELU")
    hh3 = blk.fc2(hh2)
    mark("fc2 -> (B,L,r,d)")
    y2 = y + hh3
    mark("残差 #2")
    loss = y2.float().pow(2).mean()

torch.cuda.synchronize()
peak = torch.cuda.max_memory_allocated()

print(f"配置: r={r}, batch={B}, L={L}, d={D}, 单 block")
print(f"前向峰值显存: {peak/2**20:.1f} MiB")
print()
print(f"{'步骤':<46}{'累计MiB':>10}{'本步增量MiB':>13}")
print("-" * 70)
for name, cum, delta in marks:
    print(f"{name:<46}{cum/2**20:>10.1f}{delta/2**20:>13.1f}")
print()
big = sorted(marks, key=lambda z: -z[2])[:4]
print("最吃显存的 4 步:")
for name, cum, delta in big:
    print(f"  {delta/2**20:>7.1f} MiB  ({delta/peak*100:>4.1f}%)  {name}")
