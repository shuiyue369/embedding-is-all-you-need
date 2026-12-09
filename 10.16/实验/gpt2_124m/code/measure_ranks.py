# -*- coding: utf-8 -*-
"""测量：嵌入层行秩、1000 随机 token 的语义矩阵秩、进入每一层 block 的秩。"""
import sys
sys.path.insert(0, "/root/exp/code_v3")
import numpy as np
import torch
from gpt2_matrix import build

torch.manual_seed(0)
np.random.seed(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"

def effrank(M):
    sv = torch.linalg.svdvals(M.float().reshape(M.shape[0], -1))
    return float((sv.sum() ** 2) / (sv.pow(2).sum()))

m = build(r=4, row_std=0.02, extra=True, mlp_row_bias=True, row_lora_q=16).to(dev).eval()
print(f"  参数量 {m.n_params():,}   q={m.row_q}")

# ---------- 1. 嵌入层行秩 ----------
print(f"\n  1) 嵌入层 row_emb 行秩 : {effrank(m.row_emb.detach()):.4f} / 4")

# ---------- 2. 1000 随机 token 的语义矩阵秩 ----------
N = 1000
tok = torch.randint(0, 50257, (N,), device=dev)
pos = torch.randint(0, 1024, (N,), device=dev)
with torch.no_grad():
    h = m.wte(tok) + m.wpe(pos)                              # (N, d)
    M_expand = h[:, None, :] + m.row_emb[None]               # 展开后（共享嵌入 + 行偏置）
    if m.row_q:
        hq = torch.einsum("nd,rqd->nrq", h, m.rV)
        delta = torch.einsum("nrq,rdq->nrd", hq, m.rU)       # 低秩逐行增量
        M_mix = M_expand + delta
    else:
        M_mix = M_expand
    def batch_effrank(Ms):
        s = torch.linalg.svdvals(Ms.float())                  # (N, 4)
        s = s.clamp_min(1e-12)
        return float(((s.sum(-1) ** 2) / (s ** 2).sum(-1)).mean())
    print(f"\n  2) 1000 个随机 token（{N} 个）")
    print(f"     展开之后（h + row_emb）      : {batch_effrank(M_expand):.4f} / 4")
    print(f"     嵌入层混合之后（+ U_i V_i h）: {batch_effrank(M_mix):.4f} / 4")
    print(f"     低秩增量绝对最大值           : {float(delta.abs().max()):.6f}")

# ---------- 3. 进入每一层的秩 ----------
caps = []
hooks = []
def mk(i):
    def f(mod, inp, out):
        caps.append((i, inp[0].detach()))
    return f
for i, blk in enumerate(m.blocks):
    hooks.append(blk.register_forward_hook(mk(i)))

x = torch.randint(0, 50257, (8, 128), device=dev)
with torch.no_grad():
    _ = m.forward_state(x)
for hk in hooks:
    hk.remove()

print(f"\n  3) 语义矩阵进入每一层 block 的秩（batch 8×128 token 平均）")
for i, st in caps:
    B, T, r, d = st.shape
    flat = st.reshape(B * T, r, d)
    s = torch.linalg.svdvals(flat.float())
    s = s.clamp_min(1e-12)
    er = float(((s.sum(-1) ** 2) / (s ** 2).sum(-1)).mean())
    mu = st.mean(dim=2, keepdim=True)
    var = float(((st - mu) ** 2).sum() / (st ** 2).sum())
    print(f"     block {i:>2}: 行秩 {er:.4f}   行变异占比 {var*100:5.2f}%")
