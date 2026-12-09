# -*- coding: utf-8 -*-
"""两张原始数据图：ppl 与 top-1/top-5 随 step 的变化。

严格规则：
  · 只用 jsonl 里真实记录的点，**不做任何插值、平滑、外推**
  · 某个模型没跑到的 step 就没有点（曲线自然断在那里）
  · x 轴 = 优化步数（绝对 step）

输出:
  results/fig_ppl_raw.png
  results/fig_topk_raw.png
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
    p = os.path.join(RES, name)
    rows = []
    for line in open(p, encoding="utf-8-sig"):
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    rows.sort(key=lambda z: z["step"])
    return rows


r1 = load("r1_round2.jsonl")
r4 = load("r4_round2.jsonl")
# 只保留第 2 轮（各自续训起点之后），去掉第 1 轮残留（若有）
r1 = [z for z in r1 if z["step"] >= 10134]
r4 = [z for z in r4 if z["step"] >= 9884]

print("  r=1: {} 点, step {}..{}".format(len(r1), r1[0]["step"], r1[-1]["step"]))
print("  r=4: {} 点, step {}..{}".format(len(r4), r4[0]["step"], r4[-1]["step"]))

x1 = [z["step"] for z in r1]
x4 = [z["step"] for z in r4]

# ---------------- 图 1：ppl 原始值 ----------------
fig, ax = plt.subplots(figsize=(12, 6.2), dpi=150)
ax.plot(x1, [z["ppl"] for z in r1], color="#1f77b4", lw=1.6, label="r=1（单行，26M 参数）")
ax.plot(x4, [z["ppl"] for z in r4], color="#d62728", lw=1.6, label="r=4（四行，26M 参数）")
# 标注最终/最新一点
ax.scatter([x1[-1]], [r1[-1]["ppl"]], s=42, color="#1f77b4", zorder=5)
ax.annotate("r=1 最终 {:.2f}".format(r1[-1]["ppl"]),
            (x1[-1], r1[-1]["ppl"]), textcoords="offset points",
            xytext=(8, 8), fontsize=9, color="#1f77b4")
ax.scatter([x4[-1]], [r4[-1]["ppl"]], s=42, color="#d62728", zorder=5)
ax.annotate("r=4 当前 {:.2f}（训练中 {:.0f}%）".format(
    r4[-1]["ppl"], (r4[-1]["step"] - 9884) / 19830 * 100),
    (x4[-1], r4[-1]["ppl"]), textcoords="offset points",
    xytext=(-140, 14), fontsize=9, color="#d62728")
ax.axvline(10134, color="#1f77b4", ls=":", lw=1, alpha=0.6)
ax.axvline(9884, color="#d62728", ls=":", lw=1, alpha=0.6)
ax.set_xlabel("优化步数（step）")
ax.set_ylabel("验证集 ppl（混合留出 960 篇）")
ax.set_title("第 2 轮训练：验证集 ppl 原始曲线（无插值、无平滑）", fontsize=13)
ax.grid(alpha=0.25)
ax.legend(loc="upper right")
ax.set_xlim(min(x4[0], x1[0]) - 300, max(x1[-1], x4[-1]) + 600)
plt.tight_layout()
p1 = os.path.join(RES, "fig_ppl_raw.png")
plt.savefig(p1)
plt.close()
print("  已保存", p1)

# ---------------- 图 2：top-1 / top-5 ----------------
fig, ax = plt.subplots(figsize=(12, 6.2), dpi=150)
ax.plot(x1, [z["top1"] * 100 for z in r1], color="#1f77b4", lw=1.6, label="r=1  top-1")
ax.plot(x1, [z["top5"] * 100 for z in r1], color="#1f77b4", lw=1.4, ls="--", alpha=0.75,
        label="r=1  top-5")
ax.plot(x4, [z["top1"] * 100 for z in r4], color="#d62728", lw=1.6, label="r=4  top-1")
ax.plot(x4, [z["top5"] * 100 for z in r4], color="#d62728", lw=1.4, ls="--", alpha=0.75,
        label="r=4  top-5")
for seq, col, tag in ((r1, "#1f77b4", "r=1"), (r4, "#d62728", "r=4")):
    ax.scatter([seq[-1]["step"]], [seq[-1]["top1"] * 100], s=38, color=col, zorder=5)
    ax.scatter([seq[-1]["step"]], [seq[-1]["top5"] * 100], s=38, color=col, zorder=5)
ax.annotate("r=1 top-1 {:.2f}% / top-5 {:.2f}%".format(r1[-1]["top1"] * 100, r1[-1]["top5"] * 100),
            (r1[-1]["step"], r1[-1]["top5"] * 100), textcoords="offset points",
            xytext=(-190, 10), fontsize=9, color="#1f77b4")
ax.annotate("r=4 top-1 {:.2f}% / top-5 {:.2f}%".format(r4[-1]["top1"] * 100, r4[-1]["top5"] * 100),
            (r4[-1]["step"], r4[-1]["top1"] * 100), textcoords="offset points",
            xytext=(-175, -22), fontsize=9, color="#d62728")
ax.axvline(10134, color="#1f77b4", ls=":", lw=1, alpha=0.6)
ax.axvline(9884, color="#d62728", ls=":", lw=1, alpha=0.6)
ax.set_xlabel("优化步数（step）")
ax.set_ylabel("验证集正确率（%）")
ax.set_title("第 2 轮训练：top-1 / top-5 原始曲线（同一批 960 篇留出文档）", fontsize=13)
ax.grid(alpha=0.25)
ax.legend(loc="lower right", ncol=2, fontsize=9)
ax.set_xlim(min(x4[0], x1[0]) - 300, max(x1[-1], x4[-1]) + 600)
plt.tight_layout()
p2 = os.path.join(RES, "fig_topk_raw.png")
plt.savefig(p2)
plt.close()
print("  已保存", p2)

# 数值核对（打印首末点，便于人工验证图上内容）
print("\n  核对：")
print("    r=1 首点 step {} ppl {:.2f} top1 {:.2f}% top5 {:.2f}%".format(
    r1[0]["step"], r1[0]["ppl"], r1[0]["top1"] * 100, r1[0]["top5"] * 100))
print("    r=1 末点 step {} ppl {:.2f} top1 {:.2f}% top5 {:.2f}%".format(
    r1[-1]["step"], r1[-1]["ppl"], r1[-1]["top1"] * 100, r1[-1]["top5"] * 100))
print("    r=4 首点 step {} ppl {:.2f} top1 {:.2f}% top5 {:.2f}%".format(
    r4[0]["step"], r4[0]["ppl"], r4[0]["top1"] * 100, r4[0]["top5"] * 100))
print("    r=4 末点 step {} ppl {:.2f} top1 {:.2f}% top5 {:.2f}%".format(
    r4[-1]["step"], r4[-1]["ppl"], r4[-1]["top1"] * 100, r4[-1]["top5"] * 100))
