# -*- coding: utf-8 -*-
"""独立审计：参数预算分解 + 矩阵版秩结构检验（只读，不训练）。
用法: python _audit_params.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cls_understanding import CLSModel  # noqa: E402

V = 2980  # 全量 senti 词表量级
NC = 2


def breakdown(model):
    def n(mod):
        return sum(p.numel() for p in mod.parameters())
    d = {}
    d["emb_u"] = model.emb_u.weight.numel()
    d["emb_v"] = model.emb_v.weight.numel()
    d["pos"] = model.pos.weight.numel()
    d["head"] = sum(p.numel() for p in model.head.parameters())
    d["blocks_total"] = sum(n(b) for b in model.blocks)
    if model.model_type == "std":
        b = model.blocks[0]
        d["  blk.qkv"] = n(b.qkv)
        d["  blk.proj"] = n(b.proj)
        d["  blk.mlp"] = n(b.fc1) + n(b.fc2)
        d["  blk.ln"] = n(b.ln1) + n(b.ln2)
    else:
        b = model.blocks[0]
        for name in ("q", "k", "v", "o", "fc1", "fc2"):
            if hasattr(b, name):
                d["  blk." + name] = n(getattr(b, name))
        d["  blk.ln"] = n(b.ln1) + n(b.ln2)
    d["TOTAL"] = sum(p.numel() for p in model.parameters())
    return d


def build(model_type, emb_rank, shape=(16, 64), linear="single", blocks=2):
    return CLSModel(V, NC, model_type, emb_rank=emb_rank, dropout=0.1,
                    max_len=136, heads=8, norm="slot", mlp="bilinear",
                    n_blocks=blocks, shape=shape, maps=1, linear=linear)


print("=" * 78)
print("A. 参数预算分解（全量词表量级 V=2980, 2 classes, max_len=128+8）")
print("=" * 78)
rows = {}
for tag, mt, r, shp, lin in [
    ("std r=64 (baseline)", "std", 64, (32, 32), "single"),
    ("matrix 16x64 r=96 (final)", "matrix", 96, (16, 64), "single"),
    ("matrix 16x64 r=64 (rank-matched)", "matrix", 64, (16, 64), "single"),
    ("matrix 32x32 r=97 (max)", "matrix", 97, (32, 32), "single"),
]:
    m = build(mt, r, shp, lin)
    rows[tag] = breakdown(m)

keys = ["emb_u", "emb_v", "pos", "head", "blocks_total",
        "  blk.qkv", "  blk.proj", "  blk.mlp", "  blk.ln",
        "  blk.q", "  blk.k", "  blk.v", "  blk.o", "  blk.fc1", "  blk.fc2",
        "TOTAL"]
hdr = f"{'component':<26}" + "".join(f"{t.split(' ')[0]+' '+t.split(' ')[1]:>18}"
                                     for t in rows)
print(hdr)
for k in keys:
    vals = [rows[t].get(k) for t in rows]
    if all(v is None for v in vals):
        continue
    print(f"{k:<26}" + "".join(f"{(v if v is not None else 0):>18,}" for v in vals))

print()
print("embedding 侧（emb_u+emb_v+pos）占总参数比例：")
for t, d in rows.items():
    e = d["emb_u"] + d["emb_v"] + d["pos"]
    print(f"  {t:<34} {e:>10,}  {100*e/d['TOTAL']:5.1f}%"
          f"   (head {d['head']:,})")

print()
print("=" * 78)
print("B. 秩结构检验：列变换 X@W 是否改变矩阵的秩（行数 m 是秩上限）")
print("=" * 78)
torch.manual_seed(0)
m, n = 16, 64
X = torch.randn(4, 8, m, n)          # (B,T,m,n)
W = torch.randn(n, n) / n ** 0.5
print(f"X {tuple(X.shape)}  rank(X[0,0]) = "
      f"{torch.linalg.matrix_rank(X[0,0]).item()}  (上限 {m})")
Y = X @ W
print(f"X@W                 rank       = "
      f"{torch.linalg.matrix_rank(Y[0,0]).item()}")
# 全部行的有效秩
sv = torch.linalg.svdvals(X.reshape(-1, m, n).float())
p = sv / sv.sum(-1, keepdim=True)
er = (-(p * p.clamp_min(1e-12).log()).sum(-1)).exp().mean()
print(f"平均 eff_rank(X)   = {er:.2f}")
sv2 = torch.linalg.svdvals(Y.reshape(-1, m, n).float())
p2 = sv2 / sv2.sum(-1, keepdim=True)
er2 = (-(p2 * p2.clamp_min(1e-12).log()).sum(-1)).exp().mean()
print(f"平均 eff_rank(X@W) = {er2:.2f}")
print("=> 列变换不改变行空间秩上限；eff_rank 的变化只来自奇异值谱被重塑。")

print()
print("=" * 78)
print("C. 逐层 token 探针的可读信息上限（embedding 秩 vs 表示秩）")
print("=" * 78)
for tag, mt, r in [("std", "std", 64), ("matrix 16x64", "matrix", 96),
                   ("matrix 16x64", "matrix", 64)]:
    mm = build(mt, r, (16, 64) if mt == "matrix" else (32, 32))
    ids = torch.randint(0, V, (2, 16))
    mask = torch.zeros(2, 16, dtype=torch.bool)
    with torch.no_grad():
        x0 = mm.emb_v(mm.emb_u(ids)) + mm.pos(torch.arange(16))[None]
        out = mm(ids, mask)
    if mt == "matrix":
        rk0 = torch.linalg.matrix_rank(x0.reshape(-1, 16, 64)[0]).item()
    else:
        rk0 = min(x0.shape[-1], 16)
    print(f"{tag:<14} r={r:<3} 表示维度={x0.shape[-1]:<5} "
          f"输入层秩(单位置, ≤16 token)={rk0}")

print()
print("=" * 78)
print("D. 位置嵌入 / 分类头 维度不对称")
print("=" * 78)
for tag, mt, r, shp in [("std", "std", 64, (32, 32)),
                        ("matrix 16x64", "matrix", 96, (16, 64))]:
    mm = build(mt, r, shp)
    feat = mm.pos.weight.shape[1]
    print(f"{tag:<14} feat={feat:<5} pos={mm.pos.weight.numel():>8,}  "
          f"head重量={mm.head.weight.numel():>8,}")
