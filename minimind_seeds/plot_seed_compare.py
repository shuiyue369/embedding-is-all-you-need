# -*- coding: utf-8 -*-
"""三种子对照图：验证曲线 + 终点对比"""
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, "logs")

RUNS = {
    "512 基线": ("r1.log", "r1_s202.log", "r1_s303.log", "#1f77b4"),
    "1024 稀疏": ("dual_s2.log", "sp2_s202.log", "sp2_s303.log", "#d62728"),
    "1024 稠密": ("dense1024_s101.log", None, None, "#2ca02c"),
}


def parse(path):
    va = []
    for ln in open(os.path.join(LOG, path), encoding="utf-8", errors="ignore"):
        m = re.search(r"step\s+(\d+)\s+VAL\s+([\d.]+)\s+ppl\s+([\d.]+)\s+top1\s+([\d.]+)%", ln)
        if m:
            va.append((int(m.group(1)), float(m.group(2))))
    return va


data = {}
for name, (f1, f2, f3, c) in RUNS.items():
    curves = [parse(f) for f in (f1, f2, f3) if f]
    data[name] = (curves, c)

fig, ax = plt.subplots(figsize=(9.5, 5.8))

for name, (curves, c) in data.items():
    for i, cv in enumerate(curves):
        xs = [s / 9.908 for s, _ in cv]        # 换算成 100M token
        ys = [v for _, v in cv]
        ax.plot(xs, ys, "-o", ms=4, lw=1.4, color=c,
                alpha=1.0 if i == 0 else 0.45,
                label=name if i == 0 else None)
ax.set_xlabel("训练 token（亿）")
ax.set_ylabel("验证 loss（固定 2000 篇）")
ax.set_title("验证 loss 曲线（深色 seed101，浅色 seed202/303）", fontsize=13)
ax.grid(alpha=.3)
ax.legend()

plt.tight_layout()
out = os.path.join(HERE, "fig_seed_compare.png")
plt.savefig(out, dpi=140)
print(f"  已保存 {out}")
for n, (curves, _) in data.items():
    f = [cv[-1][1] for cv in curves]
    print(f"  {n}: " + "  ".join(f"{x:.4f}" for x in f) + f"   均值 {sum(f)/len(f):.4f}")
