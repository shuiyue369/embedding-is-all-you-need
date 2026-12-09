# -*- coding: utf-8 -*-
"""汇总"多种子 + 加长训练"实验（results/cls_seeds.jsonl）。

报均值、标准差、跨度，并算测试集二项标准误，判断 r 之间的差是否超噪声。
"""
import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


def main():
    rows = []
    p = os.path.join(RES, "cls_seeds.jsonl")
    for line in open(p, encoding="utf-8"):
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    tasks = sorted(set(z["task"] for z in rows))
    for task in tasks:
        g = [z for z in rows if z["task"] == task]
        n_test = g[0]["n_test"]
        se = math.sqrt(0.25 / n_test) * 100
        print(f"\n=== {task}：步骤 {g[0]['steps']}，训练 token "
              f"{g[0]['tokens_seen']/1e6:.2f}M，测试集 {n_test} 条"
              f"（二项标准误 ±{se:.2f}pp）===")
        print(f"{'r':>3}{'种子数':>7}{'测试(末轮) 均值':>16}{'标准差':>9}{'跨度':>8}"
              f"{'各种子':>28}{'测试(选优) 均值':>16}")
        for r in sorted(set(z["r"] for z in g)):
            gg = sorted([z for z in g if z["r"] == r], key=lambda z: z["seed"])
            v = [z["test_acc_last"] * 100 for z in gg]
            vb = [z["test_acc_best"] * 100 for z in gg]
            mean = sum(v) / len(v)
            sd = (sum((x - mean) ** 2 for x in v) / max(1, len(v) - 1)) ** 0.5
            print(f"{r:>3}{len(v):>7}{mean:>15.2f}%{sd:>9.2f}"
                  f"{max(v)-min(v):>7.2f}{str([round(x,2) for x in v]):>28}"
                  f"{sum(vb)/len(vb):>15.2f}%")
        # 与 r=1 的差
        base = [z["test_acc_last"] * 100 for z in g if z["r"] == 1]
        bm = sum(base) / len(base)
        print(f"\n  相对 r=1（均值 {bm:.2f}%）的差：")
        for r in sorted(set(z["r"] for z in g)):
            if r == 1:
                continue
            v = [z["test_acc_last"] * 100 for z in g if z["r"] == r]
            m = sum(v) / len(v)
            print(f"    r={r}: {m - bm:+.2f}pp  （该 r 自身标准差 "
                  f"{(sum((x-sum(v)/len(v))**2 for x in v)/max(1,len(v)-1))**0.5:.2f}pp，"
                  f"测试二项标准误 ±{se:.2f}pp）")


if __name__ == "__main__":
    main()
