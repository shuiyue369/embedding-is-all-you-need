# -*- coding: utf-8 -*-
"""终局报告数据生成器：训练结束后一键跑出所有表格与图。

设计原则（针对本项目踩过的坑）：
  · 所有数字都由脚本从 jsonl 直接算出，**禁止手工插值/手算**
  · 配对比较一律"同 step 最近邻"，并报告 win-rate 与 t 值
  · 趋势检验**先剔除 lr 重置后的冷启动段**（前 100M 新数据）

输出（全部写入 results/）:
  report_tables.md     所有表格（markdown，供 Word 转换）
  fig_final_ppl.png    第 2 轮 ppl 终局曲线
  fig_final_topk.png   第 2 轮 top-1/top-5 终局曲线
  fig_final_r1.png     第 1 轮曲线（对照）
"""
import json
import math
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.abspath(os.path.join(HERE, ".."))
RES = os.path.join(B, "results")
OUT = []

for f in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"):
    if any(f == x.name for x in matplotlib.font_manager.fontManager.ttflist):
        rcParams["font.sans-serif"] = [f]
        break
rcParams["axes.unicode_minus"] = False


def say(s=""):
    print(s)
    OUT.append(s)


def load(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        return []
    rows = []
    for line in open(p, encoding="utf-8-sig"):
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return sorted(rows, key=lambda z: z["step"])


def fit(xs, ys):
    n = len(xs)
    mx, my = st.mean(xs), st.mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sl = sxy / sxx
    resid = [y - (my + sl * (x - mx)) for x, y in zip(xs, ys)]
    s2 = sum(r * r for r in resid) / (n - 2)
    se = math.sqrt(s2 / sxx)
    return sl, se, n


def main():
    r1n = [z for z in load("r1_round2.jsonl") if z["step"] >= 10134]
    r4n = [z for z in load("r4_round2.jsonl") if z["step"] >= 9884]
    r1o = load("r1_aligned.jsonl")
    r4o = load("r4_aligned.jsonl")

    say("# 小模型对照 · 终局数据（脚本生成，未经手工处理）")
    say()
    say("生成时间：{}".format(__import__("datetime").datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    say()

    # ---------- 1. 终值 ----------
    say("## 1. 终值")
    say()
    say("| 轮次 | 模型 | 步数 | 新数据 | val_ppl | top-1 | top-5 | best_ppl |")
    say("|---|---|---|---|---|---|---|---|")
    for tag, seq, off in (("第 2 轮", "r1", 10134), ("第 2 轮", "r4", 9884)):
        rows = r1n if seq == "r1" else r4n
        if not rows:
            continue
        z = rows[-1]
        best = min(rows, key=lambda q: q["val_loss"] if "val_loss" in q else q["ppl"])
        say("| {} | {} | {:,} | {:.0f}M | **{:.3f}** | {:.2f}% | {:.2f}% | {:.3f} |".format(
            tag, seq, z["step"], (z["step"] - off) * 87040 / 1e6,
            z["ppl"], z["top1"] * 100, z["top5"] * 100, best["ppl"]))
    say()

    # ---------- 2. 按【相同新数据量】配对（不是按 step）----------
    # 为什么不能用 step：r=4 第 2 轮起点比 r=1 早 250 步，按 step 对齐会白送 r=4 约 22M 数据，
    # 把 Δppl 从 -0.19 夸大到 -0.23。
    O1, O4 = 10134, 9884
    def _mm(z, off):
        return (z["step"] - off) * 87040 / 1e6

    pairs = []
    for z in r4n:
        t = _mm(z, O4)
        if not r1n:
            continue
        a = min(r1n, key=lambda q: abs(_mm(q, O1) - t))
        if abs(_mm(a, O1) - t) <= 4:
            pairs.append((t, a, z))
    warm = [p for p in pairs if p[0] >= 100]      # 剔除热重启冷启动段
    if warm:
        dp = [z["ppl"] - a["ppl"] for _, a, z in warm]
        d1 = [(z["top1"] - a["top1"]) * 100 for _, a, z in warm]
        d5 = [(z["top5"] - a["top5"]) * 100 for _, a, z in warm]
        say("## 2. 配对比较（按相同新数据量，r=4 − r=1，负值=r4 更好）")
        say()
        say("全部可配对 {} 点；剔除热重启冷启动段（前 100M）后 {} 点。"
            "下表为**剔除冷启动**后的结果。".format(len(pairs), len(warm)))
        say()
        say("| 指标 | 均值 | 中位 | 最小 | 最大 | r=4 占优 |")
        say("|---|---|---|---|---|---|")
        for nm, d, better_low in (("Δppl", dp, True), ("Δtop-1 (pp)", d1, False),
                                  ("Δtop-5 (pp)", d5, False)):
            wins = sum(1 for x in d if (x < 0 if better_low else x > 0))
            say("| {} | {:+.3f} | {:+.3f} | {:+.3f} | {:+.3f} | {}/{} |".format(
                nm, st.mean(d), st.median(d), min(d), max(d), wins, len(d)))
        say()
        # 分箱
        say("### 2.1 按新数据量分箱")
        say()
        say("| 区间 | 点数 | Δppl | Δtop-1 | Δtop-5 |")
        say("|---|---|---|---|---|")
        for lo in range(100, 2100, 200):
            s = [p for p in warm if lo <= p[0] < lo + 200]
            if not s:
                continue
            say("| {}-{}M | {} | {:+.3f} | {:+.2f} | {:+.2f} |".format(
                lo, lo + 200, len(s),
                st.mean([z["ppl"] - a["ppl"] for _, a, z in s]),
                st.mean([(z["top1"] - a["top1"]) * 100 for _, a, z in s]),
                st.mean([(z["top5"] - a["top5"]) * 100 for _, a, z in s])))
        say()
        # 趋势（剔除冷启动）
        say("### 2.2 趋势检验（剔除 lr 重置后前 100M 冷启动）")
        say()
        say("| 指标 | 斜率 /100M | SE | t | 结论 |")
        say("|---|---|---|---|---|")
        for nm, idx in (("Δppl", 0), ("Δtop-1", 1)):
            s = [(p[0], (p[2]["ppl"] - p[1]["ppl"]) if idx == 0
                  else (p[2]["top1"] - p[1]["top1"]) * 100) for p in pairs if p[0] >= 100]
            if len(s) < 10:
                continue
            sl, se, n = fit([x for x, _ in s], [y for _, y in s])
            concl = "扩大" if abs(sl) > 2 * se else "不显著"
            say("| {} | {:+.5f} | {:.5f} | {:.2f} | {} |".format(nm, sl * 100, se * 100, sl / se, concl))
        say()

    # ---------- 3. 图 ----------
    def plot(seqs, key, ylab, title, fname, pct=False):
        fig, ax = plt.subplots(figsize=(12, 6), dpi=150)
        for rows, col, lab in seqs:
            ax.plot([z["step"] for z in rows],
                    [(z[key] * 100 if pct else z[key]) for z in rows],
                    color=col, lw=1.5, label=lab)
            ax.scatter([rows[-1]["step"]],
                       [(rows[-1][key] * 100 if pct else rows[-1][key])],
                       s=36, color=col, zorder=5)
        ax.set_xlabel("优化步数（step）")
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=12)
        ax.grid(alpha=0.25)
        ax.legend()
        plt.tight_layout()
        p = os.path.join(RES, fname)
        plt.savefig(p)
        plt.close()
        return p

    seqs = []
    if r1n:
        seqs.append((r1n, "#1f77b4", "r=1"))
    if r4n:
        seqs.append((r4n, "#d62728", "r=4"))
    if seqs:
        plot(seqs, "ppl", "val ppl", "第 2 轮验证集 ppl（原始点，不插值）", "fig_final_ppl.png")
        plot(seqs, "top1", "top-1（%）", "第 2 轮 top-1（原始点）", "fig_final_top1.png", pct=True)
        plot(seqs, "top5", "top-5（%）", "第 2 轮 top-5（原始点）", "fig_final_top5.png", pct=True)
        say("## 3. 图")
        say()
        for f in ("fig_final_ppl.png", "fig_final_top1.png", "fig_final_top5.png"):
            say("- `{}`".format(f))
        say()

    with open(os.path.join(RES, "report_tables.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(OUT))
    print("\n  已写入 results/report_tables.md")


if __name__ == "__main__":
    main()
