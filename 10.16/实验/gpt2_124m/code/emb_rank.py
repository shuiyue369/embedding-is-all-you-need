# -*- coding: utf-8 -*-
"""严格按本地 dump_weight_analysis.py 的口径：
   row_emb_effrank = effrank(row_emb)        ← 嵌入层行秩（上限 r）
   emb_effrank     = effrank(wte)            ← 词嵌入矩阵有效秩（上限 d）
"""
import sys
sys.path.insert(0, "/root/exp/code_old")
import torch
from gpt2_matrix import build

def effrank(M):
    sv = torch.linalg.svdvals(M.float())
    return float((sv.sum() ** 2) / (sv.pow(2).sum()))

CKPTS = [
    ("cycle7",  "/root/exp/ckpt/r4rn_cycle7.pt"),
    ("cycle8",  "/root/exp/ckpt/r4rn_cycle8.pt"),
    ("cycle10", "/root/exp/ckpt/r4rn_cycle10.pt"),
]

print("  检查点       步数    token    row_emb秩(≤4)   词嵌入秩(≤768)   gate→行权重 w")
for name, p in CKPTS:
    ck = torch.load(p, map_location="cpu", weights_only=False)
    sd = ck["model"] if "model" in ck else ck
    step = ck.get("step", 0)
    re_ = sd["row_emb"]
    wte = sd["wte.weight"]
    g = sd.get("gate")
    if g is not None:
        t = g.flatten().tolist()
        tt = [0.0] + t + [0.0]
        r = re_.shape[0]
        w = [1.0 / r + tt[i] - tt[i + 1] for i in range(r)]
        ws = "[" + ", ".join(f"{x:+.3f}" for x in w) + "]"
    else:
        ws = "-"
    print(f"  {name:<10} {step:>6}  {step*524288/1e9:6.3f}B   {effrank(re_):11.4f}   {effrank(wte):14.2f}   {ws}")

m0 = build(r=4, row_std=0.02, extra=True, row_gamma=0.3)
print(f"  {'随机初始化':<9} {'-':>7}  {'-':>7}   {effrank(m0.row_emb.detach()):11.4f}   {effrank(m0.wte.weight.detach()):14.2f}   [均匀 1/4]")
