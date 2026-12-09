"""把 results/sweep.csv 汇总成 REPORT.md。随时可跑，CSV 不完整也能出表。"""

from __future__ import annotations

import csv
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(HERE, "results", "sweep.csv")
OUT = os.path.join(HERE, "results", "REPORT.md")


def load() -> list:
    if not os.path.exists(CSV_PATH):
        return []
    with open(CSV_PATH, encoding="utf-8") as f:
        rows = []
        for r in csv.DictReader(f):
            r["lr"] = float(r["lr"])
            r["best_val"] = float(r["best_val"])
            r["diverged"] = int(r["diverged"])
            r["seed"] = int(r["seed"])
            r["steps"] = int(r["steps"])
            rows.append(r)
    return rows


def stats(vals):
    a = np.array(vals, dtype=float)
    return float(a.mean()), float(a.std()), len(a)


def main() -> None:
    rows = load()
    if not rows:
        print("no data")
        return

    L = []
    w = L.append
    # 600 步探针（phase A）量纲完全不同，不能和 3000 步混在一起统计
    ok = [r for r in rows if not r["diverged"] and r["steps"] >= 3000]

    w("# 超参搜索结果\n")
    nfail = sum(1 for r in rows if r["diverged"])
    w(f"总运行 {len(rows)} 次（含 11 次 600 步探针），发散/失败 {nfail} 次。\n")

    # ---- LR ladder
    lad = sorted([r for r in rows if r["phase"] == "A"], key=lambda r: r["lr"])
    if lad:
        w("\n## 1. LR 阶梯（600 步探针，tanh 基底）\n")
        w("| lr | best val @600 | 发散 |")
        w("|---|---|---|")
        for r in lad:
            val = "—" if r["diverged"] else "{:.4f}".format(r["best_val"])
            w("| {:.2e} | {} | {} |".format(r["lr"], val, r["diverged"]))

    # ---- by (act, lr)
    w("\n## 2. 按 (基底, lr) 汇总\n")
    w("| act | lr | n | best val (mean ± std) | 最好一次 |")
    w("|---|---|---|---|---|")
    grp = defaultdict(list)
    for r in ok:
        grp[(r["act"], r["lr"])].append(r["best_val"])
    for (act, lr), vals in sorted(grp.items(), key=lambda kv: np.mean(kv[1])):
        m, s, n = stats(vals)
        w(f"| {act} | {lr:.2e} | {n} | **{m:.4f} ± {s:.4f}** | {min(vals):.4f} |")

    # ---- 3000-step LR scan
    scan = sorted([r for r in ok if r["phase"] == "B"], key=lambda r: r["lr"])
    if scan:
        w("\n## 2b. 3000 步的 LR 扫描（tanh 基底）\n")
        w("| lr | best val |")
        w("|---|---|")
        for r in scan:
            w("| {:.2e} | {:.4f} |".format(r["lr"], r["best_val"]))

    # ---- by act
    w("\n## 3. 按基底汇总（所有 lr 混合，仅供粗看）\n")
    w("| act | n | mean ± std | 最好 |")
    w("|---|---|---|---|")
    byact = defaultdict(list)
    for r in ok:
        byact[r["act"]].append(r["best_val"])
    for act, vals in sorted(byact.items(), key=lambda kv: np.mean(kv[1])):
        m, s, n = stats(vals)
        w(f"| {act} | {n} | {m:.4f} ± {s:.4f} | {min(vals):.4f} |")

    # ---- 最优组
    if grp:
        best_key = min(grp, key=lambda k: np.mean(grp[k]))
        vals = grp[best_key]
        m, s, n = stats(vals)
        w(f"\n## 4. 推荐配置\n")
        w(f"- 基底：**{best_key[0]}**")
        w(f"- 学习率：**{best_key[1]:.2e}**")
        w(f"- 平均 best val：**{m:.4f} ± {s:.4f}**（n={n}）")
        w(f"- 相对默认基线（tanh, 1e-3, 1.5448）：**{m - 1.5448:+.4f}**")

    # ---- 最高稳定 lr
    tab = defaultdict(list)
    for r in rows:
        tab[(r["act"], r["lr"])].append(r)
    hi = []
    for (act, lr), rs in tab.items():
        if all(not x["diverged"] for x in rs):
            hi.append((lr, act))
    if hi:
        w(f"\n- 未发散的 lr 上限（本批次中）：**{max(hi)[0]:.2e}**")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"wrote {OUT} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
