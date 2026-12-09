# -*- coding: utf-8 -*-
"""画当前预实验的 loss-step 曲线（r1 已跑完，r4 跑到哪画到哪）"""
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
        m3 = re.search(r"step\s+(\d+)\s+VAL\s+([\d.]+)\s+ppl\s+([\d.]+)\s+top1\s+([\d.]+)", ln)
        if m3 and not m2:
            va.append((int(m3.group(1)), float(m3.group(2)), float(m3.group(3)),
                       float(m3.group(4))))
    return tr, va


tr1, va1 = parse(os.path.join(LOG, "r1.log"))
tr4, va4 = parse(os.path.join(LOG, "r4.log"))

fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))

ax = axes[0]
ax.plot([s for s, _ in tr1], [l for _, l in tr1], lw=1.2, color="#1f77b4",
        label=f"r=1 (25,829,888)")
ax.plot([s for s, _ in tr4], [l for _, l in tr4], lw=1.2, color="#d62728",
        label=f"r=4 (26,053,123)")
ax.plot([s for s, _, _, _ in va1], [l for _, l, _, _ in va1], "o", ms=4, color="#1f77b4")
ax.plot([s for s, _, _, _ in va4], [l for _, l, _, _ in va4], "o", ms=4, color="#d62728")
ax.set_xlabel("optimization step")
ax.set_ylabel("loss (train line / val dot)")
ax.set_title("MiniMind 26M pilot · loss vs step (seed=101, docs_mini)")
ax.grid(alpha=.3)
ax.legend()
ax.set_xlim(0, 9908)

ax = axes[1]
ax.plot([s for s, _, _, _ in va1], [p for _, _, p, _ in va1], "o-", ms=4, lw=1.4,
        color="#1f77b4", label="r=1 val ppl")
ax.plot([s for s, _, _, _ in va4], [p for _, _, p, _ in va4], "o-", ms=4, lw=1.4,
        color="#d62728", label="r=4 val ppl")
for s, v, p, t in va1:
    ax.annotate(f"{p:.2f}", (s, p), textcoords="offset points", xytext=(4, 6),
                fontsize=7, color="#1f77b4")
for s, v, p, t in va4:
    ax.annotate(f"{p:.2f}", (s, p), textcoords="offset points", xytext=(4, 6),
                fontsize=7, color="#d62728")
ax.set_xlabel("optimization step")
ax.set_ylabel("val PPL (fixed 2000 docs)")
ax.set_title("validation PPL (every 100M slot token)")
ax.grid(alpha=.3)
ax.legend()
ax.set_xlim(0, 9908)

plt.tight_layout()
out = os.path.join(HERE, "fig_pilot_loss.png")
plt.savefig(out, dpi=140)
print(f"  已保存 {out}")

print(f"\n  r=1 训练点 {len(tr1)} 个，验证点 {len(va1)} 个（跑到 step {tr1[-1][0]}）")
print(f"  r=4 训练点 {len(tr4)} 个，验证点 {len(va4)} 个（跑到 step {tr4[-1][0]}）")
print("\n  配对验证点：")
for i in range(min(len(va1), len(va4))):
    s1, v1, p1, t1 = va1[i]
    s4, v4, p4, t4 = va4[i]
    print(f"    step {s1:>5}  r1 val {v1:.4f} ppl {p1:6.2f} | "
          f"r4 val {v4:.4f} ppl {p4:6.2f} | Δval {v4-v1:+.4f}  Δppl {p4-p1:+.2f}")
