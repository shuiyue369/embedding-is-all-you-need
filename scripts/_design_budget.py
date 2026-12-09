# -*- coding: utf-8 -*-
"""设计等预算对照：扫描各配置的参数量，找出"总参数相同、block 预算也相同"的可行点。

需要满足：
  - std 与 matrix 的总参数接近（±2%）
  - 两者的 block 参数量也接近（这样"表示形状"才是唯一变量）
  - emb_rank 不能低到 4 这种荒谬值（embedding 要能表达内容）
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from exp_controlled import (StdModel, MatModel, block_params_std,  # noqa
                            block_params_mat, n_params)

V, NC, ML = 2271, 2, 136


def parts(kind, r, d=128, shape=(16, 64), blocks=2, mlp_ratio=4.0):
    if kind == "std":
        m = StdModel(V, NC, d=d, n_heads=4, mlp_ratio=mlp_ratio, emb_rank=r,
                     max_len=ML, n_blocks=blocks)
        bp = block_params_std(d, mlp_ratio) * blocks
    else:
        m = MatModel(V, NC, shape=shape, n_heads=8, emb_rank=r, max_len=ML,
                     n_blocks=blocks, mlp_ratio=mlp_ratio)
        bp = block_params_mat(shape[1], mlp_ratio) * blocks
    tot = n_params(m)
    return {"emb_u": V * r, "emb_v": r * (d if kind == "std" else shape[0] * shape[1]),
            "pos": ML * (d if kind == "std" else shape[0] * shape[1]),
            "head": (d if kind == "std" else shape[0] * shape[1]) * NC + NC,
            "blocks": bp, "total": tot}


print("=" * 92)
print("A. 固定 max_len=136 的开销下限（不含 emb_u/emb_v）")
print("=" * 92)
for kind, d, shape in (("std", 128, None), ("matrix", None, (16, 64))):
    feat = d if kind == "std" else shape[0] * shape[1]
    print(f"  {kind:7} feat={feat:<5} pos={ML*feat:>8,}  head={feat*NC+NC:>7,}  "
          f"小计={ML*feat+feat*NC+NC:>8,}  (单 block std="
          f"{block_params_std(128):,}, matrix={block_params_mat(64):,})")

print()
print("=" * 92)
print("B. 候选方案扫描：目标是让 std 与 matrix 的 total 和 blocks 都接近")
print("=" * 92)
cands = [
    # (kind, d, shape, blocks, mlp_ratio)
    ("std", 128, None, 2, 4.0), ("std", 128, None, 3, 4.0), ("std", 128, None, 4, 4.0),
    ("std", 128, None, 3, 8.0), ("std", 128, None, 2, 8.0), ("std", 128, None, 4, 8.0),
    ("matrix", None, (16, 64), 2, 4.0), ("matrix", None, (16, 64), 3, 4.0),
    ("matrix", None, (16, 64), 4, 4.0), ("matrix", None, (16, 64), 6, 4.0),
    ("matrix", None, (16, 64), 3, 8.0), ("matrix", None, (16, 64), 4, 8.0),
]
print(f"{'kind':<8}{'d/shape':<10}{'blk':>4}{'ratio':>7}{'blocks参数量':>13}"
      f"{'r=24 total':>13}{'r=64 total':>13}{'r=96 total':>13}")
for kind, d, shape, blk, ratio in cands:
    row = []
    for r in (24, 64, 96):
        row.append(parts(kind, r, d or 128, shape or (16, 64), blk, ratio)["total"])
    bp = parts(kind, 24, d or 128, shape or (16, 64), blk, ratio)["blocks"]
    tag = f"d={d}" if kind == "std" else f"{shape[0]}x{shape[1]}"
    print(f"{kind:<8}{tag:<10}{blk:>4}{ratio:>7.1f}{bp:>13,}"
          f"{row[0]:>13,}{row[1]:>13,}{row[2]:>13,}")

print()
print("=" * 92)
print("C. 推荐的等预算配对（总参数 ≈ 1.2M，block 参数量接近）")
print("=" * 92)
pair = [("std", 128, None, 4, 4.0, 66), ("matrix", None, (16, 64), 3, 4.0, 98)]
for kind, d, shape, blk, ratio, r in pair:
    p = parts(kind, r, d or 128, shape or (16, 64), blk, ratio)
    tag = f"d={d}" if kind == "std" else f"{shape[0]}x{shape[1]}"
    print(f"  {kind:<7}{tag:<9} blocks={blk} r={r:<3} "
          f"emb_u={p['emb_u']:>8,} emb_v={p['emb_v']:>8,} pos={p['pos']:>8,} "
          f"head={p['head']:>6,} blocks={p['blocks']:>8,}  TOTAL={p['total']:>9,}")

print()
print("=" * 92)
print("D. 低预算配对（总参数 ≈ 0.61M，与原项目同规模，block 预算对齐）")
print("=" * 92)
for kind, d, shape, blk, ratio, r in [("std", 128, None, 3, 4.0, 24),
                                      ("matrix", None, (16, 64), 2, 4.0, 96)]:
    p = parts(kind, r, d or 128, shape or (16, 64), blk, ratio)
    tag = f"d={d}" if kind == "std" else f"{shape[0]}x{shape[1]}"
    print(f"  {kind:<7}{tag:<9} blocks={blk} r={r:<3} "
          f"blocks={p['blocks']:>8,}  TOTAL={p['total']:>9,}")
print("  注：低预算下 matrix 的 pos+head 固定开销(139K+2K)就吃掉 23%，")
print("      block 预算对齐后留给 embedding 的空间不同，仍不完全干净。")
