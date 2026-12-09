# -*- coding: utf-8 -*-
"""画历史第 1 轮（aligned）的 val 曲线 —— 该轮日志只有验证点，没有逐步 train loss"""
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
L = r"C:\Users\34318\Desktop\embedding is all you need\10.16\实验\minimind\logs"


def parse(f):
    pts = {}
    for ln in open(os.path.join(L, f), encoding="utf-8", errors="ignore"):
        m = re.search(r"opt\s+(\d+)\s+([\d.]+)M\s+lr\s+([\d.e-]+)\s+val\s+([\d.]+)\s+ppl\s+([\d.]+)"
                      r".*?top1\s+([\d.]+)%", ln)
        if m:
            opt = int(m.group(1))
            pts[opt] = (float(m.group(2)), float(m.group(4)), float(m.group(5)),
                        float(m.group(6)))
    return pts


r1 = parse("r1_aligned.log")
r4 = parse("r4_aligned.log")
print(f"  r1_aligned 验证点 {len(r1)} 个（opt {min(r1)}~{max(r1)}）")
print(f"  r4_aligned 验证点 {len(r4)} 个（opt {min(r4)}~{max(r4)}）")

fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
for ax, idx, ylab, title in ((axes[0], 2, "val loss", "Round-1 val loss (docs_mini, 9908 steps)"),
                             (axes[1], 3, "val PPL", "Round-1 val PPL")):
    ax.plot(sorted(r1), [r1[k][idx - 1] if idx == 2 else r1[k][idx - 1] for k in sorted(r1)],
            "o-", ms=3, lw=1.3, color="#1f77b4", label="r=1 (25,867,264, extra row params)")
    ax.plot(sorted(r4), [r4[k][idx - 1] if idx == 2 else r4[k][idx - 1] for k in sorted(r4)],
            "o-", ms=3, lw=1.3, color="#d62728", label="r=4 (26,053,123)")
    ax.set_xlabel("optimization step (global opt_step)")
    ax.set_ylabel(ylab)
    ax.set_title(title)
    ax.grid(alpha=.3)
    ax.legend()
    ax.set_xlim(0, 9908)
plt.tight_layout()
out = os.path.join(HERE, "fig_round1_val.png")
plt.savefig(out, dpi=140)
print(f"  已保存 {out}")

print("\n  按 opt 步对齐的配对点：")
ks = sorted(set(r1) & set(r4))
for k in ks[::max(1, len(ks) // 12)]:
    dv = r4[k][1] - r1[k][1]
    dp = r4[k][2] - r1[k][2]
    print(f"    opt {k:>5}  r1 val {r1[k][1]:7.4f} ppl {r1[k][2]:6.2f}  "
          f"r4 val {r4[k][1]:7.4f} ppl {r4[k][2]:6.2f}  Δval {dv:+.4f}  Δppl {dp:+.2f}")
