# -*- coding: utf-8 -*-
"""画 MiniMind 分箱 Δppl 柱状图。"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = True

HERE = os.path.dirname(os.path.abspath(__file__))
bins = ["100-300M", "300-500M", "500-700M", "700-900M", "900-1100M",
        "1100-1300M", "1300-1500M", "1500-1700M", "1700-1900M"]
vals = [-0.103, -0.173, -0.197, -0.209, -0.209, -0.211, -0.209, -0.214, -0.212]

fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=170)
colors = ["#9DB7E0"] * 2 + ["#4A78C4"] * 7
bars = ax.bar(range(len(bins)), vals, color=colors, width=0.66, edgecolor="white")
for i, (b, v) in enumerate(zip(bars, vals)):
    ax.text(b.get_x() + b.get_width() / 2, v - 0.008, f"{v:.3f}",
            ha="center", va="top", fontsize=9.5, color="#12325C")
ax.axhline(0, color="#555", lw=1)
ax.set_xticks(range(len(bins)))
ax.set_xticklabels(bins, rotation=32, ha="right", fontsize=9.5)
ax.set_ylabel("Δppl = r=4 − r=1（负值 = r=4 更好）", fontsize=10.5)
ax.set_ylim(-0.245, 0.02)
ax.grid(axis="y", alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
ax.set_title("新数据量分箱：优势从 −0.10 扩大到 −0.21（每箱 40 个配对点，末箱 6 个）",
             fontsize=10.5, color="#12325C", pad=10)
ax.annotate("", xy=(8.35, -0.2145), xytext=(0.15, -0.1035),
            arrowprops=dict(arrowstyle="->", color="#B83A3A", lw=1.5, ls="--", alpha=0.85))
ax.text(0.3, -0.036, "起点 −0.103", fontsize=9.5, color="#B83A3A", ha="left")


path = os.path.join(HERE, "fig_mm_trend.png")
plt.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
print("  已保存", path)
