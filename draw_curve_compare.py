# -*- coding: utf-8 -*-
"""画出三种训练方式的 loss 趋势对比（含当前进行中的顺序切片跑）。"""
import json
import os
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = True

ROOT = r"C:\Users\34318\Desktop\embedding is all you need"
RES = os.path.join(ROOT, "gpt2", "results")
LOGS = os.path.join(ROOT, "gpt2", "logs")
OUT = os.path.join(ROOT, "gpt2", "汇报", "fig_curve_compare.png")


def load_jsonl(name, key_tok="tokens", key_loss="val_loss"):
    p = os.path.join(RES, name)
    out = []
    if not os.path.exists(p):
        return out
    for line in open(p, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)
        if key_tok in d and key_loss in d:
            out.append((d[key_tok] / 1e9, d[key_loss]))
    return out


def load_log(name):
    """从训练日志里解析 step/loss（训练损失），换算成 token。"""
    p = os.path.join(LOGS, name)
    out = []
    if not os.path.exists(p):
        return out
    for line in open(p, encoding="utf-8", errors="ignore"):
        m = re.search(r"step\s+(\d+)/\d+\s+loss ([\d.]+)", line)
        if m:
            out.append((int(m.group(1)) * 524288 / 1e9, float(m.group(2))))
    return out


r2rand = load_jsonl("r2cos.jsonl")
r2seq = load_jsonl("r2seq.jsonl")
r4 = load_jsonl("r4rn_full.jsonl")
tr_seq = load_log("r2seq.log")

fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.0), dpi=170)

ax = axes[0]
if r4:
    ax.plot([t for t, _ in r4], [v for _, v in r4], color="#C9A227", lw=1.6, alpha=0.9,
            label=f"r=4 · 随机抽窗（10B，终值 {r4[-1][1]:.4f}）")
if r2rand:
    ax.plot([t for t, _ in r2rand], [v for _, v in r2rand], color="#7A8FA6", lw=1.7,
            label=f"r=2 · 随机抽窗（10B，终值 {r2rand[-1][1]:.4f}）")
if r2seq:
    ax.plot([t for t, _ in r2seq], [v for _, v in r2seq], color="#2F5AA8", lw=2.2,
            label=f"r=2 · 顺序切片（进行中，{r2seq[-1][0]:.1f}B，{r2seq[-1][1]:.4f}）")
ax.set_xlabel("token（十亿）")
ax.set_ylabel("验证损失")
ax.set_title("验证损失 · 三种训练方式", fontsize=12, color="#12325C")
ax.grid(alpha=0.3)
ax.legend(fontsize=9, loc="center right")
ax.spines[["top", "right"]].set_visible(False)
ax.set_ylim(3.2, 7.2)

ax = axes[1]
if r2rand:
    ax.plot([t for t, _ in r2rand], [v for _, v in r2rand], color="#7A8FA6", lw=1.7, label="r=2 · 随机抽窗")
if r2seq:
    ax.plot([t for t, _ in r2seq], [v for _, v in r2seq], color="#2F5AA8", lw=2.2, label="r=2 · 顺序切片")
if tr_seq:
    step_tr = [(t, v) for t, v in tr_seq if t <= (r2seq[-1][0] if r2seq else 99)]
    # 训练损失按 0.2B 分箱取中位数，避免单 batch 噪声
    import collections
    bins = collections.defaultdict(list)
    for t, v in tr_seq:
        bins[round(t * 5) / 5].append(v)
    xs = sorted(bins)
    ys = [sum(bins[x]) / len(bins[x]) for x in xs]
    ax.plot(xs, ys, color="#C0392B", lw=2.4, ls=(0, (1, 1.6)), alpha=0.95, label="顺序切片 · 训练损失（0.2B 均值）")
ax.set_xlabel("token（十亿）")
ax.set_ylabel("损失")
ax.set_title("放大：两种采样方式的验证损失 + 训练损失", fontsize=12, color="#12325C")
ax.grid(alpha=0.3)
ax.legend(fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
ax.set_xlim(0, (r2seq[-1][0] * 1.08) if r2seq else 10)
ax.set_ylim(3.45, 5.2)

fig.suptitle("r=2 / r=4 的验证损失趋势对照", fontsize=14, color="#12325C", y=1.02)
plt.tight_layout()
plt.savefig(OUT, dpi=170, bbox_inches="tight", facecolor="white")
print("  已保存", OUT)
print(f"  随机抽窗 r=2: {r2rand[-1] if r2rand else None}")
print(f"  顺序切片 r=2: {r2seq[-1] if r2seq else None}")
print(f"  r=4: {r4[-1] if r4 else None}")
