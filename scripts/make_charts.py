# -*- coding: utf-8 -*-
"""features_analysis.json -> 两张图：探针曲线 + 奇异值谱"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

font_path = r"D:\KimiData\daimon-share\daimon\runtime\python\fonts\NotoSansSC-Regular.ttf"
font_manager.fontManager.addfont(font_path)
plt.rcParams["font.family"] = font_manager.FontProperties(fname=font_path).get_name()
plt.rcParams["axes.unicode_minus"] = False

d = json.load(open("features_analysis.json", encoding="utf-8"))
NAMES = {"ckpt_senti_std": "标准版（128 维）·全量",
         "ckpt_senti_matv2": "矩阵 v2（8 头·按槽LN）·全量",
         "ckpt_s2k_std": "标准版（128 维）·2k",
         "ckpt_s2k_matrix": "矩阵 v1（4 头·整体LN）·2k",
         "ckpt_s2k_matv2": "矩阵 v2（8 头·按槽LN）·2k"}
COLORS = {"ckpt_senti_std": "#4C7FB8",
          "ckpt_senti_matv2": "#D98841",
          "ckpt_s2k_std": "#4C7FB8",
          "ckpt_s2k_matrix": "#8B7BB4",
          "ckpt_s2k_matv2": "#D98841"}
import sys
GROUP = sys.argv[1] if len(sys.argv) > 1 else "full"
if GROUP == "full":
    order = ["ckpt_senti_std", "ckpt_senti_matv2"]
    title = "保留 vs 提取：全量数据训练（senti 6.2k，最优轮权重，冻结探针）"
    out_png = "probes_chart_full.png"
else:
    order = ["ckpt_s2k_std", "ckpt_s2k_matrix", "ckpt_s2k_matv2"]
    title = "保留 vs 提取：2k 子集训练（senti，冻结权重探针）"
    out_png = "probes_chart.png"
linestyle = {"ckpt_senti_std": "-", "ckpt_senti_matv2": "-",
             "ckpt_s2k_std": "--", "ckpt_s2k_matrix": "--", "ckpt_s2k_matv2": "--"}
layers = [0, 1, 2, 3]  # 最多支持 3 个 block（4 层含输入）

fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=150)
panels = [("token_probe_acc", "保留特征：token 身份线性可读率", "probe 准确率"),
          ("cloud_pr", "表示多样性：token 云有效维度", "participation ratio"),
          ("label_probe_acc", "提取特征：标签线性探针准确率", "probe 准确率")]
for ax, (key, title, ylabel) in zip(axes, panels):
    for name in order:
        label = NAMES[name]
        e = d["models"].get(name)
        if not e:
            continue
        xs = list(range(len(e["layers"])))
        ys = [e["layers"][L][key] for L in xs]
        ax.plot(xs, ys, "o-", color=COLORS[name], ls=linestyle[name],
                label=label, lw=2)
    ax.set_xticks(layers)
    ax.set_xticklabels(["输入", "block 1", "block 2", "block 3"][:len(layers)])
    ax.set_title(title, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(alpha=0.3)
axes[0].legend(fontsize=9)
axes[2].axhline(0.5, color="gray", ls="--", lw=0.8)
fig.suptitle(title, fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(out_png)

fig, ax = plt.subplots(figsize=(7, 4.6), dpi=150)
for name in order:
    label = NAMES[name]
    e = d["models"].get(name)
    if not e:
        continue
    for L in (1, 2, 3):
        sv = e["layers"][L].get("sv_mean")
        if sv:
            s = [v / sv[0] for v in sv]
            ax.plot(range(1, len(s) + 1), s, "-", lw=1.6,
                    color=COLORS[name], ls=linestyle[name],
                    alpha=0.9 if L == 2 else 0.45,
                    label=f"{label} · block{L}" if L == 2 else None)
ax.set_xlabel("奇异值序号", fontsize=11)
ax.set_ylabel("σi / σ1", fontsize=11)
ax.set_title("语义矩阵 32×32 的平均奇异值谱（矩阵版）", fontsize=12)
ax.set_yscale("log")
ax.grid(alpha=0.3, which="both")
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig("rank_spectrum.png")
print("saved probes_chart.png / rank_spectrum.png")
