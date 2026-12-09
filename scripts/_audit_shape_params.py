# -*- coding: utf-8 -*-
"""逐组件参数账：形状扫描里"d 变化后参数去哪了"。

读取 shape_ratio*.json 里的 (r, d, emb_rank)，重建同构模型，
按组件打印参数量：token embedding(=输出头，权重绑定) / emb_v /
位置 embedding / 每个 block / block 内部细分。
"""
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from exp_shape_optimum import build_shape  # noqa

RES = os.path.join(os.path.dirname(HERE), "results")
V, MAXLEN, NB, MLP = 6000, 256, 3, 2.0


def parts(model):
    def n(mod):
        return sum(p.numel() for p in mod.parameters())
    d = {"tok(+tied head)": model.tok.weight.numel(),
         "emb_v": n(model.emb_v),
         "pos": model.pos.weight.numel()}
    d["blocks_total"] = sum(n(b) for b in model.blocks)
    b = model.blocks[0]
    d["  q (X·W_q)"] = n(b.q)
    d["  k"] = n(b.k)
    d["  v"] = n(b.v)
    d["  o (输出投影)"] = n(b.o)
    d["  fc1"] = n(b.fc1)
    d["  fc2"] = n(b.fc2)
    d["  ln1+ln2(gain)"] = n(b.ln1) + n(b.ln2)
    d["  head_down"] = n(model.head_down)
    d["  ln_f"] = n(model.ln_f)
    d["TOTAL"] = sum(p.numel() for p in model.parameters())
    return d


def show(tag, r, n, emb_rank):
    m = build_shape(V, r, n, NB, emb_rank, MLP)
    p = parts(m)
    print("=" * 96)
    print(f"{tag}   shape={r}x{n}  d={n}  r*d={r*n}  emb_rank={emb_rank}  "
          f"blocks={NB}  mlp_ratio={MLP}")
    print("=" * 96)
    for k, v in p.items():
        if k in ("  q (X·W_q)", "  k", "  v", "  o (输出投影)", "  fc1", "  fc2",
                 "  ln1+ln2(gain)", "  head_down", "  ln_f"):
            continue
        print(f"  {k:<18}{v:>12,}   {100*v/p['TOTAL']:>5.1f}%")
    print(f"  {'-- block 内部 --':<18}")
    for k in ("  q (X·W_q)", "  k", "  v", "  o (输出投影)", "  fc1", "  fc2",
              "  ln1+ln2(gain)"):
        print(f"  {k:<18}{p[k]:>12,}")
    print(f"  {'一个 block':<18}{p['blocks_total']//NB:>12,}")
    print(f"  {'三个 block':<18}{p['blocks_total']:>12,}")
    del m


# ---- 等参数实验（shape_ratio_eqparam.json）----
f = os.path.join(RES, "shape_ratio_eqparam.json")
rows = json.load(open(f, encoding="utf-8"))
print(f"\n\n数据源 {os.path.basename(f)}：固定 r*d=1024、目标总参数 3M\n")
for z in sorted(rows, key=lambda z: z["ratio_r_over_d"]):
    show(f"[等参数] r/d={z['ratio_r_over_d']:.3f}", z["r"], z["d"], z["emb_rank"])

# ---- 参数自由实验（shape_ratio.json）----
f2 = os.path.join(RES, "shape_ratio.json")
if os.path.exists(f2):
    rows2 = json.load(open(f2, encoding="utf-8"))
    print(f"\n\n数据源 {os.path.basename(f2)}：固定 r*d=1024、emb_rank 固定 64\n")
    for z in sorted(rows2, key=lambda z: z["ratio_r_over_d"]):
        show(f"[自由] r/d={z['ratio_r_over_d']:.3f}", z["r"], z["d"], z["emb_rank"])
