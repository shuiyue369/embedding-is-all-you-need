# -*- coding: utf-8 -*-
"""三方对比图：严格 r=1 / 原 r=4 / 词表矩阵 r=4"""
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, "logs")


def parse(path):
    tr, va = [], []
    for ln in open(path, encoding="utf-8", errors="ignore"):
        m = re.search(r"step\s+(\d+)\s+loss\s+([\d.]+)", ln)
        if m:
            tr.append((int(m.group(1)), float(m.group(2))))
        m2 = re.search(r"step\s+(\d+)\s+VAL\s+([\d.]+)\s+ppl\s+([\d.]+)\s+top1\s+([\d.]+)%", ln)
        if m2:
            va.append((int(m2.group(1)), float(m2.group(2)), float(m2.group(3)),
                       float(m2.group(4))))
    return tr, va


arms = [
    ("r=1 strict (25,829,888)", "r1.log", "#1f77b4"),
    ("r=4 orig (26,053,123)", "r4.log", "#d62728"),
    ("vocabmat r=4 (35,881,475)", "vocabmat.log", "#2ca02c"),
]

fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.4))
for name, f, c in arms:
    tr, va = parse(os.path.join(LOG, f))
    axes[0].plot([s for s, _ in tr], [l for _, l in tr], lw=1.0, color=c, label=name)
    axes[1].plot([s for s, _, _, _ in va], [v for _, v, _, _ in va], "o-", ms=5, lw=1.6,
                 color=c, label=name)
    for s, v, p, t in va:
        axes[1].annotate(f"{v:.4f}", (s, v), textcoords="offset points", xytext=(3, 7),
                         fontsize=6.5, color=c, rotation=25)

axes[0].set_xlabel("optimization step")
axes[0].set_ylabel("train loss")
axes[0].set_title("MiniMind 26M pilot · train loss (seed=101, docs_mini)")
axes[0].set_xlim(0, 9908)
axes[1].set_xlabel("optimization step")
axes[1].set_ylabel("val loss (fixed 2000 docs)")
axes[1].set_title("validation loss (every 100M slot token)")
axes[1].set_xlim(0, 9908)
for ax in axes:
    ax.grid(alpha=.3)
    ax.legend(fontsize=8)

plt.tight_layout()
out = os.path.join(HERE, "fig_three_arms.png")
plt.savefig(out, dpi=140)
print(f"  已保存 {out}\n")

# 终值与配对表
res = {}
for name, f, _ in arms:
    _, va = parse(os.path.join(LOG, f))
    res[name] = {s: (v, p, t) for s, v, p, t in va}

keys = sorted(next(iter(res.values())).keys())
print("  step    " + "  ".join(f"{n[:22]:>22}" for n, _, _ in arms))
for k in keys:
    row = []
    for n, _, _ in arms:
        d = res[n].get(k)
        row.append(f"{d[0]:10.4f}/{d[1]:6.2f}" if d else f"{'--':>10}")
    print(f"  {k:<6}  " + "  ".join(f"{x:>22}" for x in row))

base = res[arms[0][0]][9908][0]
orig = res[arms[1][0]][9908][0]
vm = res[arms[2][0]][9908][0]
print(f"\n  终点：r1 {base:.4f}  r4 {orig:.4f}  vocabmat {vm:.4f}")
print(f"  vocabmat − r1 = {vm-base:+.4f}")
print(f"  vocabmat − r4 = {vm-orig:+.4f}")
