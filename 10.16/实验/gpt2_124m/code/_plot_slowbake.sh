#!/bin/bash
set -u
cd /root/exp/code
python3 - <<'EOF'
import json, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["axes.unicode_minus"] = False
import matplotlib.font_manager as fm
try:
    fm.fontManager.addfont("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc")
except Exception as e:
    print("  字体注册失败:", e)
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "DejaVu Sans"]

CYC = 1908
rows = []
for l in open("/root/exp/results/r4rn_full.jsonl", encoding="utf-8"):
    l = l.strip()
    if not l:
        continue
    z = json.loads(l)
    if z.get("final"):
        continue
    rk = z.get("row_effrank")
    if rk is None or (isinstance(rk, float) and math.isnan(rk)):
        continue
    rows.append(z)
rows.sort(key=lambda z: z["step"])

tok = np.array([z["tokens"] / 1e9 for z in rows])
rank = np.array([z["row_effrank"] for z in rows])
loss = np.array([z["val_loss"] for z in rows])
lr = np.array([max(z["lr"], 1e-12) for z in rows])
cyc = np.array([(z["step"] - 1) // CYC + 1 for z in rows])

fig, axes = plt.subplots(2, 2, figsize=(13, 9))

# (a) 秩 vs token，颜色=LR
ax = axes[0, 0]
sc = ax.scatter(tok, rank, c=np.log10(lr), cmap="viridis", s=14)
ax.set_xlabel("训练 token (B)")
ax.set_ylabel("行有效秩（ln_f 后）")
ax.set_title("(a) 行秩随训练量的变化（颜色 = log10 学习率）")
cb = fig.colorbar(sc, ax=ax)
cb.set_label("log10(LR)")
ax.grid(alpha=0.3)

# (b) 秩 vs LR
ax = axes[0, 1]
for c in sorted(set(cyc)):
    m = cyc == c
    ax.plot(lr[m], rank[m], "o-", ms=3, lw=0.8, alpha=0.85, label=f"周期{c}")
ax.set_xscale("log")
ax.invert_xaxis()
ax.set_xlabel("学习率（从高到低 →）")
ax.set_ylabel("行有效秩")
ax.set_title("(b) 同一周期内：LR 越低，秩越高")
ax.grid(alpha=0.3)
ax.legend(fontsize=7, ncol=2)

# (c) 周期内 Δrank（相对本周期首点）vs 周期进度
ax = axes[1, 0]
for c in sorted(set(cyc)):
    m = cyc == c
    if m.sum() < 5:
        continue
    prog = (tok[m] - tok[m][0]) / (tok[m][-1] - tok[m][0] + 1e-9)
    ax.plot(prog, rank[m] - rank[m][0], "o-", ms=3, lw=1.0, label=f"周期{c}")
ax.axhline(0, color="k", lw=0.6, ls="--")
ax.set_xlabel("周期内进度（0=重启，1=退火结束）")
ax.set_ylabel("Δ 行秩（相对本周期起点）")
ax.set_title("(c) 每个周期内部：先被高 LR 压低，退火中回升")
ax.grid(alpha=0.3)
ax.legend(fontsize=7, ncol=2)

# (d) 累计低 LR 步数 vs 周期末秩
ax = axes[1, 1]
cum, xs, ys = 0, [], []
for c in sorted(set(cyc)):
    m = cyc == c
    n_low = int((lr[m] < 1e-4).sum())
    cum += n_low
    xs.append(cum)
    ys.append(rank[m][-1])
ax.plot(xs, ys, "s-", ms=6, lw=1.4, color="crimson")
for x, y, c in zip(xs, ys, sorted(set(cyc))):
    ax.annotate(f"周期{c}", (x, y), textcoords="offset points", xytext=(4, -10), fontsize=7)
ax.set_xlabel("累计低 LR（<1e-4）评估步数")
ax.set_ylabel("该周期末的行有效秩")
ax.set_title("(d) 「低温慢烤」曲线：低 LR 暴露越多，秩越高")
ax.grid(alpha=0.3)

fig.suptitle("r=4 + 行归一化：行有效秩 vs 学习率 / 训练量（200 个评估点）", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig("/root/exp/results/fig_slowbake.png", dpi=150, bbox_inches="tight")
print("  已保存 /root/exp/results/fig_slowbake.png")
EOF
