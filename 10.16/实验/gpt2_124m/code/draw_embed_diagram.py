# -*- coding: utf-8 -*-
"""画嵌入层 → 语义矩阵的流程图，以及初始化正交性的保证。"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(OUT, "..", "figs")
os.makedirs(FIG, exist_ok=True)

fig = plt.figure(figsize=(15, 10.6))
gs = fig.add_gridspec(2, 1, height_ratios=[1.30, 1.0], hspace=0.46)
ax = fig.add_subplot(gs[0]); ax.axis("off")
ax.set_xlim(0, 100); ax.set_ylim(0, 62)

def box(x, y, w, h, txt, fc="#eef4ff", ec="#4a72b8", fs=10.5, bold=False, tc="#12325c"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.45,rounding_size=1.2",
                                fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color=tc, linespacing=1.55)

def arrow(x1, y1, x2, y2, txt="", color="#4a72b8", ls="-", fs=9, rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=15,
                                 lw=1.6, color=color, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}"))
    if txt:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 1.6, txt, ha="center", va="bottom",
                fontsize=fs, color=color)

ax.text(50, 59.5, "嵌入层：一个 token 如何变成 4×768 语义矩阵", ha="center", fontsize=15,
        fontweight="bold", color="#12325c")

# 第一行：查表
box(2, 44, 14, 9, "token id\n(例如 464)", fc="#f3f3f3", ec="#888", fs=10)
box(22, 42, 20, 13, "词表 wte\n(50257 × 768)\n查表取一行", fc="#dfeaff", ec="#2f5aa8", fs=10, bold=True)
arrow(16.6, 48.5, 21.6, 48.5)
ax.text(19.1, 51.2, "查表", fontsize=9, color="#2f5aa8", ha="center")

box(47, 44, 15, 9, "h_tok\n(768,)", fc="#fff2dd", ec="#c98a1a", fs=10)
arrow(42.6, 48.5, 46.6, 48.5)

box(22, 27, 20, 11, "位置表 wpe\n(1024 × 768)\n查第 pos 行", fc="#dfeaff", ec="#2f5aa8", fs=10)
box(47, 36.5, 15, 6.5, "⊕ 相加", fc="#e8f7e8", ec="#3a8a3a", fs=10.5, bold=True)
arrow(42.6, 32.5, 55.5, 36.2, rad=-0.15)
arrow(54.5, 43.6, 54.5, 36.8)

box(67, 36, 18, 8, "h = h_tok + wpe[pos]\n(768,)", fc="#fff2dd", ec="#c98a1a", fs=10)
arrow(62.6, 39.8, 66.6, 39.8)

# 第二行：三路组合
box(2, 10, 21, 13, "① 广播成 4 行\n1·h^T\n(4 × 768)\n4 行完全相同", fc="#f0f0f0", ec="#777", fs=9.8)
box(2, 24, 0.1, 0.1, "", fc="white", ec="white")   # 占位
box(27, 10, 21, 13, "② 行偏移 row_emb\n(4 × 768)\nQR 正交初始化\n（全局共享，不随 token 变）",
    fc="#ffe6e6", ec="#b83a3a", fs=9.8, bold=False)
box(52, 10, 21, 13, "③ 逐行低秩增量 Δ\n第 i 行 = U_i·(V_i·h)\nq = 16\n（随 token 变）",
    fc="#e6f2e6", ec="#2f7a2f", fs=9.8)

arrow(70, 35.6, 22, 23.6, "广播", rad=0.12, color="#777")
arrow(73, 35.4, 40, 23.6, "加偏移", rad=-0.10, color="#b83a3a")
arrow(76, 35.2, 62, 23.6, "计算 Δ", rad=-0.22, color="#2f7a2f")

box(80, 12.5, 17, 8, "语义矩阵 X_t\n(4 × 768)", fc="#fff9cc", ec="#b8960b", fs=11.5, bold=True)
arrow(74.5, 16.6, 79.6, 16.6)

ax.text(50, 5.6,
        "X_t = 1·h^T  +  row_emb  +  Δ_t ,   Δ_t 第 i 行 = U_i V_i h   (U 零初始化 → 训练起点 Δ = 0)",
        ha="center", fontsize=11, color="#12325c")
ax.text(50, 2.0,
        "参数量：wte 38,597,376 + wpe 786,432 + row_emb 3,072 + V 49,152 + U 49,152 = 39,485,184（词表没有变成四份）",
        ha="center", fontsize=9.5, color="#555")

# ---------------- 下：正交性 ----------------
ax2 = fig.add_subplot(gs[1])
std = [0.02, 0.04, 0.08, 0.16, 0.32]
cos_v = [0.666, 0.559, 0.112, 0.030, 0.008]
rank_v = [3.0001, 3.7299, 3.9651, 3.9970, 3.9997]

ax2.plot(std, rank_v, "o-", color="#2f5aa8", lw=2, ms=7, label="语义矩阵行秩（上限 4）")
ax2.set_xlabel("row_emb 初始化幅度 row_std", fontsize=11)
ax2.set_ylabel("行有效秩", color="#2f5aa8", fontsize=11)
ax2.tick_params(axis="y", labelcolor="#2f5aa8")
ax2.set_ylim(2.75, 4.28)
ax2.grid(alpha=0.3)

for x, y, c in zip(std, rank_v, cos_v):
    ax2.annotate(f"{y:.4f}\ncos={c:.3f}", (x, y), textcoords="offset points",
                 xytext=(0, 14), ha="center", fontsize=8.5, color="#2f5aa8")

ax2.axvline(0.08, color="#b83a3a", ls="--", lw=1.6)
ax2.text(0.086, 2.86, "当前设置 row_std=0.08\n→ 秩 3.9651，cos 0.112", fontsize=9.5, color="#b83a3a")

ax2.set_title("初始化正交性的来源：row_emb 用 QR 初始化（4 行严格正交，秩恒为 4.0000）；"
              "语义矩阵 X=h+row_emb 的近似正交程度由 R/H 决定，cos ≈ 1/(1+(R/H)²)",
              fontsize=10.5, color="#12325c", pad=10)
ax2.legend(fontsize=9, loc="lower right")

path = os.path.join(FIG, "fig_embedding_pipeline.png")
plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
print("  已保存", path)
