# -*- coding: utf-8 -*-
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

font_path = r"D:\KimiData\daimon-share\daimon\runtime\python\fonts\NotoSansSC-Regular.ttf"
font_manager.fontManager.addfont(font_path)
plt.rcParams["font.family"] = font_manager.FontProperties(fname=font_path).get_name()
plt.rcParams["axes.unicode_minus"] = False

results = {}
for task in ("senti", "lcqmc", "ocnli"):
    for model in ("std", "matrix"):
        last = None
        with open(f"cls_{task}_{model}.txt", encoding="utf-8") as f:
            for line in f:
                if line.startswith("RESULT"):
                    last = json.loads(line[7:])
        results[(task, model)] = last

tasks = ["senti", "lcqmc", "ocnli"]
task_names = {"senti": "ChnSentiCorp 情感分类", "lcqmc": "LCQMC 语义相似", "ocnli": "OCNLI 推理（3类）"}
std_acc = [results[(t, "std")]["test_acc"] * 100 for t in tasks]
mat_acc = [results[(t, "matrix")]["test_acc"] * 100 for t in tasks]
std_par = [results[(t, "std")]["params_M"] for t in tasks]
mat_par = [results[(t, "matrix")]["params_M"] for t in tasks]

fig, ax = plt.subplots(figsize=(9, 5.2), dpi=150)
x = range(len(tasks))
w = 0.36
b1 = ax.bar([i - w/2 for i in x], std_acc, w, label="标准 transformer（128 维语义）", color="#4C7FB8")
b2 = ax.bar([i + w/2 for i in x], mat_acc, w, label="矩阵语义 transformer（32×32=1024 维）", color="#D98841")
for bars, accs, pars in ((b1, std_acc, std_par), (b2, mat_acc, mat_par)):
    for rect, a, p in zip(bars, accs, pars):
        ax.text(rect.get_x() + rect.get_width()/2, a + 0.8, f"{a:.1f}%\n{p:.2f}M",
                ha="center", va="bottom", fontsize=9)
ax.set_xticks(list(x))
ax.set_xticklabels([task_names[t] for t in tasks], fontsize=11)
ax.set_ylabel("测试集准确率（%）", fontsize=11)
ax.set_ylim(0, 100)
ax.set_title("文本理解任务：标准 vs 矩阵语义（参数对齐、最优验证轮权重）", fontsize=13)
ax.legend(fontsize=10, loc="upper right")
ax.grid(axis="y", alpha=0.3)
ax.axhline(33.3, color="gray", ls="--", lw=0.8, alpha=0.6)
ax.text(2.42, 35, "OCNLI 随机基线 33.3%", fontsize=8, color="gray", ha="right")
fig.tight_layout()
fig.savefig("cls_comparison.png")
print("saved cls_comparison.png")
for t in tasks:
    for m in ("std", "matrix"):
        r = results[(t, m)]
        print(f"{t:7s} {m:6s} params={r['params_M']:.3f}M test={r['test_acc']*100:.2f}% best_val={r['best_val_acc']*100:.2f}% (ep{r['best_epoch']})")
