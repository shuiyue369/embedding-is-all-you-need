# -*- coding: utf-8 -*-
"""画模型结构图（横向紧凑版，依据 code/smallmodel.py 的实际实现）。

设计目标：放进 A4 摘要正文（宽 16.8 cm），缩小后字仍可读 → 原生 11×6.2 英寸、字号大、文字短。

对应代码：
  forward: x = tok(ids)[:,:,None,:] + row_emb        # (B,L,r,d)
           for b in blocks: x = b(x)
           s = nf(x); lg = einsum("blrd,vd->blrv", s, tok.weight)   # 复用 E
           out = mean_r(lg) + Σ gate_k·(lg_{k+1} − lg_k)
  attn:    每 head、每对行 (i,j) 一张 L×L 图；softmax 沿 token 轴；对 j 求和 ÷ r
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
OUT = os.path.join(ROOT, "results", "fig_arch.png")

for f in ("msyh.ttc", "simhei.ttf"):
    p = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", f)
    if os.path.exists(p):
        try:
            font_manager.fontManager.addfont(p)
        except Exception:
            pass
plt.rcParams["font.family"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BLUE, BLUE2, WARM, CREAM = "#E6EFF9", "#D3E3F5", "#F8E6D0", "#FBF3D9"
EDGE, EDGE2, EDGE3 = "#2C5C8A", "#B07A4A", "#9A8A3A"


def box(ax, x, y, w, h, text, fs=10.5, fc=BLUE, ec=EDGE, bold=False, lw=1.1):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.22,rounding_size=0.6",
                                linewidth=lw, edgecolor=ec, facecolor=fc, zorder=3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            zorder=4, linespacing=1.4,
            fontweight=("bold" if bold else "normal"), color="#12293F")


def arrow(ax, p1, p2, color="#3C6E9E"):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=13,
                                 linewidth=1.3, color=color, zorder=2,
                                 shrinkA=1, shrinkB=1))


def main():
    fig, ax = plt.subplots(figsize=(11.0, 6.3))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # ---------------- 第一行：输入 → 嵌入 → 扩行
    y1, h1 = 82.0, 11.0
    box(ax, 1.5, y1, 15.0, h1, "输入 token ids\n(B, L)", fs=10.2)
    arrow(ax, (16.5, y1 + h1 / 2), (19.5, y1 + h1 / 2))
    box(ax, 19.5, y1, 21.0, h1, "词嵌入 E\n6400 × 512（与输出层共享）", fs=10.2, fc=BLUE2)
    arrow(ax, (40.5, y1 + h1 / 2), (43.5, y1 + h1 / 2))
    box(ax, 43.5, y1, 24.0, h1, "扩成 r 行 ＋ 行身份嵌入 row_emb\nr × 512，正交初始化", fs=10.2,
        fc=BLUE2)
    arrow(ax, (67.5, y1 + h1 / 2), (70.5, y1 + h1 / 2))
    ax.text(71.2, y1 + h1 / 2, "状态\n(B, L, r, 512)\nr = 4", fontsize=9.6,
            va="center", ha="left", color="#8A4B1E", fontweight="bold", linespacing=1.4)

    # ---------------- 第二行：Block × 8 横向链
    BX, BY, BW, BH = 1.5, 40.0, 66.0, 34.0
    ax.add_patch(FancyBboxPatch((BX, BY), BW, BH,
                                boxstyle="round,pad=0.3,rounding_size=1.0",
                                linewidth=1.6, edgecolor="#8FA8BF",
                                facecolor="#FBFCFE", linestyle="--", zorder=1))
    ax.text(BX + 1.2, BY + BH - 2.6, "Block × 8（结构相同）", fontsize=11.5,
            fontweight="bold", color="#1F3A5F", va="center")
    arrow(ax, (55.5, y1), (55.5, BY + BH + 0.4))

    # 链：两行 4+3
    xs = [3.2, 19.2, 19.2, 35.2, 35.2, 51.2, 51.2]
    # 上排：RMSNorm → 注意力 → ⊕
    uy, uh, uw = 62.0, 8.0, 14.4
    box(ax, 3.2, uy, uw, uh, "RMSNorm\nn1.g（每行）", fs=9.8)
    arrow(ax, (17.6, uy + uh / 2), (20.4, uy + uh / 2))
    box(ax, 20.4, uy, 19.6, uh, "多维注意力（见右）\nr² 张 L×L 图 ÷ r", fs=9.8, fc=WARM,
        ec=EDGE2)
    arrow(ax, (40.0, uy + uh / 2), (42.8, uy + uh / 2))
    box(ax, 42.8, uy, 9.0, uh, "＋ 残差", fs=9.8, fc="#FFFFFF")
    arrow(ax, (51.8, uy + uh / 2), (54.6, uy + uh / 2))
    box(ax, 54.6, uy, 11.0, uh, "RMSNorm\nn2.g", fs=9.8)

    # 下排：跨行混合 → SwiGLU → ⊕
    dy = 45.0
    box(ax, 3.2, dy, 15.6, uh, "token 内跨行混合 B\nr × r × 512", fs=9.8, fc=BLUE2)
    arrow(ax, (18.8, dy + uh / 2), (21.6, dy + uh / 2))
    box(ax, 21.6, dy, 24.0, uh, "SwiGLU 前馈\n行间共享 ＋ 逐行偏置", fs=9.8)
    arrow(ax, (45.6, dy + uh / 2), (48.4, dy + uh / 2))
    box(ax, 48.4, dy, 9.0, uh, "＋ 残差", fs=9.8, fc="#FFFFFF")
    # 上排末端 → 下排起点
    ax.add_patch(FancyArrowPatch((60.1, uy), (60.1, dy + uh / 2), arrowstyle="-",
                                 linewidth=1.3, color="#3C6E9E", zorder=2))
    arrow(ax, (60.1, dy + uh / 2), (57.6, dy + uh / 2))

    # ---------------- 第三行：nf → 投影 → 读出 → 输出
    y3, h3 = 14.0, 12.0
    arrow(ax, (12.0, dy), (12.0, y3 + h3))
    box(ax, 1.5, y3, 13.0, h3, "RMSNorm nf\n（行间共享）", fs=10.0)
    arrow(ax, (14.5, y3 + h3 / 2), (17.3, y3 + h3 / 2))
    box(ax, 17.3, y3, 19.6, h3, "逐行词表投影（复用 E）\n(B, L, r, 6400)", fs=10.0, fc=BLUE2)
    arrow(ax, (36.9, y3 + h3 / 2), (39.7, y3 + h3 / 2))
    box(ax, 39.7, y3, 41.0, h3,
        "残差读出\n得分 = 得分₁ + α(得分₂−得分₁) + β(得分₃−得分₂) + γ(得分₄−得分₃)",
        fs=9.6, fc=CREAM, ec=EDGE3)
    arrow(ax, (80.7, y3 + h3 / 2), (83.5, y3 + h3 / 2))
    box(ax, 83.5, y3, 15.0, h3, "输出 logits\n(B, L, 6400)", fs=10.0)

    # ---------------- 右侧：注意力细节 + 参数量
    PX, PY, PW, PH = 69.0, 36.0, 29.6, 38.4
    ax.add_patch(FancyBboxPatch((PX, PY), PW, PH,
                                boxstyle="round,pad=0.3,rounding_size=1.0",
                                linewidth=1.3, edgecolor=EDGE2,
                                facecolor="#FDF8F1", zorder=1))
    ax.text(PX + PW / 2, PY + PH - 2.8, "注意力：每个 head、每对行 (i, j) 一张图",
            fontsize=9.8, fontweight="bold", ha="center", va="center", color="#8A4B1E")
    gx0, gy0, cell, gap = PX + 3.6, PY + 10.9, 4.8, 0.9
    for i in range(4):
        for j in range(4):
            x = gx0 + j * (cell + gap)
            yy = gy0 + (3 - i) * (cell + gap)
            ax.add_patch(FancyBboxPatch((x, yy), cell, cell,
                                        boxstyle="round,pad=0.10,rounding_size=0.4",
                                        linewidth=0.9, edgecolor="#C08A55",
                                        facecolor="#F7E3CC", zorder=3))
            ax.text(x + cell / 2, yy + cell / 2, "{},{}".format(i + 1, j + 1),
                    ha="center", va="center", fontsize=6.6, color="#6B3B12")
    ax.text(PX + PW / 2, PY + 8.2, "共 r² = 16 张（8 个 head 各一套）",
            fontsize=7.8, ha="center", va="center", color="#8A4B1E")
    ax.text(PX + 2.6, PY + 5.4, "softmax 沿 token 轴 t，对每个 (h, i, j) 独立",
            fontsize=8.2, va="center", color="#12293F")
    ax.text(PX + 2.6, PY + 2.7, "对 j 求和后 ÷ r", fontsize=8.2, va="center",
            color="#12293F")

    # 左下：随 r 扩展的参数
    QX, QY, QW, QH = 23.0, 0.6, 75.5, 11.0
    ax.add_patch(FancyBboxPatch((QX, QY), QW, QH,
                                boxstyle="round,pad=0.28,rounding_size=0.9",
                                linewidth=1.1, edgecolor=EDGE, facecolor="#F4F8FC",
                                zorder=1))
    ax.text(QX + 2.2, QY + QH - 2.6, "随 r 扩展的参数（其余全部与 r=1 相同）：",
            fontsize=9.0, fontweight="bold", va="center", color="#1F3A5F")
    ax.text(QX + 2.2, QY + 4.6,
            "row_emb  r×512      bq/bk/bv  r×512/128/128      B  r×r×512      "
            "n1.g/n2.g  r×512      bg/bu/bd  r×1408      gate  r−1",
            fontsize=8.2, va="center", family="Consolas", color="#12293F")

    fig.subplots_adjust(left=0.006, right=0.994, top=0.99, bottom=0.005)
    fig.savefig(OUT, dpi=200, facecolor="white")
    plt.close(fig)
    print("  已保存 ->", OUT)


if __name__ == "__main__":
    main()
