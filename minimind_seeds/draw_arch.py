# -*- coding: utf-8 -*-
"""稀疏宽度模型（S=2）架构示意图"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
C_IN, C_BLK, C_ATT, C_OUT = "#e8f0fe", "#fff4e5", "#e6f7ea", "#fde8e8"


def box(ax, x, y, w, h, text, color, fs=10, bold=False, ec="#666", ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=color, ec=ec, lw=1.2, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", linespacing=1.5)


def arrow(ax, p1, p2, color="#555", ls="-"):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=13,
                                 color=color, lw=1.3, ls=ls,
                                 shrinkA=2, shrinkB=2))


fig, ax = plt.subplots(figsize=(13.5, 9.2))
ax.set_xlim(0, 13.5)
ax.set_ylim(0, 9.2)
ax.axis("off")

# 标题
ax.text(6.75, 8.85, "稀疏宽度模型（S=2）：一个 token 的宽度 1024，每次计算只碰 512",
        ha="center", fontsize=15, fontweight="bold")
ax.text(6.75, 8.5, "参数量 44.9M　·　每层 MAC 7.65M　·　对照：512 基线 25.8M / 6.4M　稠密 1024 96.7M / 11.97M",
        ha="center", fontsize=10, color="#444")

# ---- 输入 ----
box(ax, 5.2, 7.55, 3.1, 0.62, "输入 token ids　(B, 340)", C_IN, 10.5)
arrow(ax, (6.75, 7.55), (6.75, 7.22))

box(ax, 4.5, 6.5, 4.5, 0.7, "词表嵌入　(V=6400) × 1024", C_IN, 11, bold=True)
arrow(ax, (6.75, 6.5), (6.75, 6.2))

# ---- 切分 ----
box(ax, 4.5, 5.62, 4.5, 0.55, "切成 2 段 × 512　→　(B, S=2, 340, 512)", "#fff9e6", 10.5)
# 两条流
arrow(ax, (5.4, 5.62), (3.6, 5.28))
arrow(ax, (8.1, 5.62), (9.9, 5.28))

# ---- 每段自己的投影 ----
box(ax, 2.0, 4.72, 3.2, 0.52, "段 1 自己的 Wq / Wk / Wv / Wo", C_BLK, 10)
box(ax, 8.3, 4.72, 3.2, 0.52, "段 2 自己的 Wq / Wk / Wv / Wo", C_BLK, 10)

# ---- 子层 1：token 内注意力 ----
box(ax, 1.3, 3.72, 10.9, 0.78,
    "① token 内注意力：同一 token 的 2 段互相看（长度 S=2，无因果掩码）\n"
    "　　目的：先把同一位置的语义混合好", C_ATT, 10.5, bold=True, ec="#2e7d32")
arrow(ax, (3.6, 4.72), (3.6, 4.5))
arrow(ax, (9.9, 4.72), (9.9, 4.5))
# 段间双向箭头
ax.annotate("", xy=(8.6, 4.11), xytext=(4.9, 4.11),
            arrowprops=dict(arrowstyle="<|-|>", color="#2e7d32", lw=1.6))
arrow(ax, (6.75, 3.72), (6.75, 3.45))

# ---- 子层 2：上下文注意力 ----
box(ax, 1.3, 2.68, 10.9, 0.72,
    "② 上下文注意力：每段只看自己那一段的历史（因果，带 RoPE）\n"
    "　　段与段之间在这一步不通信", C_ATT, 10.5, bold=True, ec="#2e7d32")
arrow(ax, (6.75, 2.68), (6.75, 2.4))

# ---- 子层 3：MLP ----
box(ax, 1.3, 1.62, 10.9, 0.72,
    "③ MLP（两段共享同一套权重）：512 → 1408 → 512，逐段应用\n"
    "　　SwiGLU，pre-LN，残差相加，无门控", C_BLK, 10.5, bold=True, ec="#e65100")
arrow(ax, (6.75, 1.62), (6.75, 1.34))

# ---- 拼接 + 输出 ----
box(ax, 4.2, 0.72, 5.1, 0.56, "两段拼回 1024 → 整 1024 维 RMSNorm", C_IN, 10.5)
arrow(ax, (6.75, 0.72), (6.75, 0.44))
box(ax, 4.2, 0.06, 5.1, 0.36, "与同一张 1024 维词表内积 → logits ×(1/S)", C_OUT, 10)
arrow(ax, (9.35, 1.0), (11.2, 1.0))
box(ax, 11.25, 0.55, 1.95, 1.5,
    "整个 block\n重复 8 层\n\n每层：\n① token 内\n② 上下文\n③ MLP",
    "#f5f5f5", 9.5, ec="#999", ls="--")

# ---- 右侧说明 ----
notes = [
    ("宽度分解", "1024 宽 = 2 × 512，每次只算 512"),
    ("参数节省", "MLP 共享 → MLP 参数只有稠密的一半"),
    ("跨段混合", "只发生在 ① 这一步（长度 2 的注意力）"),
    ("与稠密差别", "投影块对角、MLP 共享；投影不再跨段混合"),
]
y = 6.9
for k, v in notes:
    ax.text(0.35, y, f"▍{k}", fontsize=10.5, fontweight="bold", color="#333")
    ax.text(0.75, y - 0.26, v, fontsize=9.5, color="#555")
    y -= 0.62

plt.tight_layout()
out = os.path.join(HERE, "fig_sparse_arch.png")
plt.savefig(out, dpi=150, bbox_inches="tight")
print(f"  已保存 {out}")
