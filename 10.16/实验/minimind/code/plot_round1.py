# -*- coding: utf-8 -*-
"""第 1 轮训练：r=1 与 r=4 的验证集 ppl 原始曲线。

严格规则：
  · 只用 jsonl 里真实记录的点，**不做插值、平滑、外推**
  · x 轴 = 优化步数（绝对 step），两模型都从 0 起训，故可直接对齐
  · ppl 跨越 1349 → 8.7，用对数纵轴才能同时看清早期与后期

输出:
  results/fig_ppl_round1.png        （对数纵轴，全景）
  results/fig_ppl_round1_zoom.png   （线性纵轴，只画 step>=1500 的后期）
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.abspath(os.path.join(HERE, ".."))
RES = os.path.join(B, "results")

for f in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"):
    if any(f == x.name for x in matplotlib.font_manager.fontManager.ttflist):
        rcParams["font.sans-serif"] = [f]
        break
rcParams["axes.unicode_minus"] = False


def load(name):
    rows = []
    for line in open(os.path.join(RES, name), encoding="utf-8-sig"):
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    rows.sort(key=lambda z: z["step"])
    return rows


r1 = load("r1_aligned.jsonl")
r4 = load("r4_aligned.jsonl")
print("  r=1: {} 点 step {}..{}  ppl {:.1f}→{:.3f}".format(
    len(r1), r1[0]["step"], r1[-1]["step"], r1[0]["ppl"], r1[-1]["ppl"]))
print("  r=4: {} 点 step {}..{}  ppl {:.1f}→{:.3f}".format(
    len(r4), r4[0]["step"], r4[-1]["step"], r4[0]["ppl"], r4[-1]["ppl"]))


def finish(ax, title, logy):
    ax.axvline(9908, color="gray", ls=":", lw=1.2, alpha=0.7)
    ax.text(9908, ax.get_ylim()[0], " 官方步数 9,908", fontsize=8, color="gray",
            va="bottom", ha="left", rotation=90)
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel("优化步数（step）")
    ax.set_ylabel("验证集 ppl（混合留出 960 篇）{}".format("（对数轴）" if logy else ""))
    ax.set_title(title, fontsize=13)
    ax.grid(alpha=0.25, which="both" if logy else "major")
    ax.legend(loc="upper right")


# ---------- 全景（对数纵轴）----------
fig, ax = plt.subplots(figsize=(12, 6.2), dpi=150)
ax.plot([z["step"] for z in r1], [z["ppl"] for z in r1], color="#1f77b4", lw=1.6,
        label="r=1（单行）")
ax.plot([z["step"] for z in r4], [z["ppl"] for z in r4], color="#d62728", lw=1.6,
        label="r=4（四行）")
for seq, col, tag in ((r1, "#1f77b4", "r=1"), (r4, "#d62728", "r=4")):
    ax.scatter([seq[-1]["step"]], [seq[-1]["ppl"]], s=40, color=col, zorder=5)
    ax.annotate("{} 末点 {:.2f}".format(tag, seq[-1]["ppl"]),
                (seq[-1]["step"], seq[-1]["ppl"]), textcoords="offset points",
                xytext=(10, 6), fontsize=9, color=col)
finish(ax, "第 1 轮训练（官方配方对齐）：验证集 ppl 原始曲线（对数纵轴，无插值）", True)
ax.set_xlim(-200, 10600)
plt.tight_layout()
p = os.path.join(RES, "fig_ppl_round1.png")
plt.savefig(p)
plt.close()
print("  已保存", p)

# ---------- 后期放大（线性纵轴）----------
lo = 1500
a1 = [z for z in r1 if z["step"] >= lo]
a4 = [z for z in r4 if z["step"] >= lo]
fig, ax = plt.subplots(figsize=(12, 6.2), dpi=150)
ax.plot([z["step"] for z in a1], [z["ppl"] for z in a1], color="#1f77b4", lw=1.6,
        label="r=1（单行，最优 8.727）")
ax.plot([z["step"] for z in a4], [z["ppl"] for z in a4], color="#d62728", lw=1.6,
        label="r=4（四行，最优 8.726）")
for seq, col, tag in ((a1, "#1f77b4", "r=1"), (a4, "#d62728", "r=4")):
    ax.scatter([seq[-1]["step"]], [seq[-1]["ppl"]], s=40, color=col, zorder=5)
    off = (-150, 10) if tag == "r=1" else (12, -18)
    ax.annotate("{} {:.2f} @ step {}".format(tag, seq[-1]["ppl"], seq[-1]["step"]),
                (seq[-1]["step"], seq[-1]["ppl"]), textcoords="offset points",
                xytext=off, fontsize=9, color=col)
finish(ax, "第 1 轮训练：后期放大（step ≥ 1,500，线性纵轴，无插值）", False)
ax.set_xlim(lo - 200, 10600)
plt.tight_layout()
p2 = os.path.join(RES, "fig_ppl_round1_zoom.png")
plt.savefig(p2)
plt.close()
print("  已保存", p2)

# 数值核对
print("\n  核对（图上首末点）:")
for seq, tag in ((r1, "r=1"), (r4, "r=4")):
    print("    {} 首点 step {:>5} ppl {:>7.1f} | 末点 step {:>5} ppl {:.3f}".format(
        tag, seq[0]["step"], seq[0]["ppl"], seq[-1]["step"], seq[-1]["ppl"]))
    best = min(seq, key=lambda z: z["val_loss"] if "val_loss" in z else z["ppl"])
    print("       最优 ppl {:.3f} @ step {}".format(best["ppl"], best["step"]))
