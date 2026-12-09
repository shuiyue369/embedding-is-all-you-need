# -*- coding: utf-8 -*-
"""归一化方案直观对比图：分组示意图 + 真实语义矩阵前后对照。"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch

font_path = r"D:\KimiData\daimon-share\daimon\runtime\python\fonts\NotoSansSC-Regular.ttf"
font_manager.fontManager.addfont(font_path)
plt.rcParams["font.family"] = font_manager.FontProperties(fname=font_path).get_name()
plt.rcParams["axes.unicode_minus"] = False

M = 32  # 矩阵边长

# ---------------- 图 1：四种分组方案的示意 ----------------
fig, axes = plt.subplots(1, 4, figsize=(17, 4.8), dpi=150)


def draw_grid(ax, group_of_cell, title, desc, arrow=None):
    img = np.zeros((M, M, 3))
    palette = plt.cm.tab20(np.linspace(0, 1, 20))[:, :3]
    palette = np.vstack([palette, palette])  # 32 组够用
    for i in range(M):
        for j in range(M):
            img[i, j] = palette[group_of_cell(i, j) % 32]
    ax.imshow(img, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True); spine.set_linewidth(1.5)
    ax.set_title(title, fontsize=13)
    ax.text(0.5, -0.13, desc, transform=ax.transAxes, ha="center",
            fontsize=10.5)
    if arrow == "down":  # 沿行方向（列内）
        for j in (7, 23):
            ax.add_patch(FancyArrowPatch((j, 1.5), (j, M - 2.5),
                        arrowstyle="->", color="white", lw=2.2,
                        mutation_scale=18))
    if arrow == "right":  # 沿列方向（行内）
        for i in (7, 23):
            ax.add_patch(FancyArrowPatch((1.5, i), (M - 2.5, i),
                        arrowstyle="->", color="white", lw=2.2,
                        mutation_scale=18))


draw_grid(axes[0], lambda i, j: 0, "整体 LayerNorm（旧）",
          "1 组：全部 1024 个元素一起算均值/方差")
draw_grid(axes[1], lambda i, j: j, "按槽 RMSNorm（当前）",
          "32 组：每一列沿 32 行求 RMS，每列 1 个增益 γ（每列一个）", arrow="down")
draw_grid(axes[2], lambda i, j: i, "按行 RMSNorm（备选）",
          "32 组：每一行沿 32 列求 RMS，每行 1 个增益", arrow="right")
draw_grid(axes[3], lambda i, j: j // 8, "按头分块（备选）",
          "4 组：每个注意力头一块 32×8，块内整体归一")
fig.suptitle("归一化 = 把 32×32 语义矩阵切成若干组，每组内部独立压缩尺度——切法决定丢什么信息",
             fontsize=14)
fig.tight_layout(rect=[0, 0.02, 1, 0.92])
fig.savefig("norm_schematic.png")

# ---------------- 图 2：真实矩阵归一化前后 ----------------
d = np.load("norm_demo.npz")
mat, gain = d["mat"], d["gain"]
slot_n, flat_n = d["slot_norm"], d["flat_norm"]
vlim = np.abs(mat).max()

fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.5), dpi=150)
for ax, m, title in ((axes[0, 0], mat, "原始语义矩阵（block2 输入，某 token）"),
                     (axes[0, 1], slot_n, "按槽 RMSNorm 之后（当前方案）"),
                     (axes[1, 0], flat_n, "整体 LayerNorm 之后（旧方案）")):
    im = ax.imshow(m, cmap="RdBu_r", vmin=-vlim, vmax=vlim, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=12)
    fig.colorbar(im, ax=ax, fraction=0.046)

ax = axes[1, 1]
col_rms_before = np.sqrt((mat ** 2).mean(axis=0))
col_rms_after = np.sqrt((slot_n ** 2).mean(axis=0))
x = np.arange(M)
ax.bar(x - 0.35, col_rms_before, width=0.7, color="#4C7FB8", label="归一化前：每列 RMS")
ax.bar(x + 0.35, col_rms_after, width=0.7, color="#D98841", label="按槽归一化后：每列 RMS")
ax.plot(x, gain, "k--", lw=1.5, label="可学增益 γ（每列一个）")
ax.set_xlabel("列号（槽位）", fontsize=11)
ax.set_ylabel("RMS", fontsize=11)
ax.set_title("按槽归一化擦除的信息 = 每列的高度差", fontsize=12)
ax.legend(fontsize=10)
ax.grid(alpha=0.3, axis="y")
fig.suptitle("归一化对真实语义矩阵做了什么（同一 token，色标一致）", fontsize=14)
fig.tight_layout(rect=[0, 0.01, 1, 0.95])
fig.savefig("norm_real.png")
print("saved norm_schematic.png / norm_real.png")
