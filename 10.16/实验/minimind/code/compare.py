# -*- coding: utf-8 -*-
"""汇总所有结果，生成对比表（Markdown + JSON）。

读 data/ 下的：
    baseline_full.json     官方 MiniMind2-Small pretrain_512 全量评测
    ours_r1_full.json      我们 r=1 全量评测（有则纳入）
    ours_r2_full.json      我们 r=2
    ours_r4_full.json      我们 r=4
另外读 results/*.jsonl 拿训练曲线与 w 轨迹。

用法: python compare.py            # 打印
      python compare.py --save     # 同时写 data/compare.md
"""
import argparse
import glob
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")

ORDER = [
    ("baseline_full.json", "官方 MiniMind2-Small pretrain"),
    ("ours_r1_full.json", "我们 r=1"),
    ("ours_r2_full.json", "我们 r=2"),
    ("ours_r4_full.json", "我们 r=4"),
]


def load(name):
    p = os.path.join(DATA, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def bits(d):
    return d["val_loss"] / math.log(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()

    rows = []
    for fn, label in ORDER:
        d = load(fn)
        if d is None:
            continue
        rows.append((label, d))

    if not rows:
        print("  没有任何评测结果")
        return

    base = rows[0][1]
    lines = []
    lines.append("| 模型 | 参数量 | ppl | bits/token | top-1 | top-5 | Δppl vs 官方 |")
    lines.append("|---|---|---|---|---|---|---|")
    for label, d in rows:
        dp = ""
        if label != rows[0][0]:
            dp = "{:+.2f}（{:+.1f}%）".format(
                d["ppl"] - base["ppl"], (d["ppl"] - base["ppl"]) / base["ppl"] * 100)
        lines.append("| {} | {:,} | **{:.2f}** | {:.3f} | {:.2f}% | {:.2f}% | {} |".format(
            label, d["params"], d["ppl"], bits(d), d["top1"] * 100,
            d["top5"] * 100, dp))

    txt = "\n".join(lines)
    print(txt)
    print()

    # 训练曲线概要
    print("训练曲线（各 run 的评估点数与最优）")
    for p in sorted(glob.glob(os.path.join(RES, "*.jsonl"))):
        try:
            rs = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        except Exception:
            continue
        if not rs:
            continue
        b = min(rs, key=lambda z: z["val_loss"])
        name = os.path.basename(p).replace(".jsonl", "")
        w = b.get("weights")
        wstr = ""
        if w and len(w) > 1:
            alpha = 1 - w[0]
            gamma = w[-1]
            beta = w[-2] + gamma
            wstr = "  α={:.4f} β={:.4f} γ={:.4f}".format(alpha, beta, gamma)
        print("  {:<14} {:>3} 点  最优 step {:>6}  ppl {:>7.2f}  top1 {:>6.2f}%{}".format(
            name, len(rs), b["step"], b["ppl"], b["top1"] * 100, wstr))

    if args.save:
        out = os.path.join(DATA, "compare.md")
        with open(out, "w", encoding="utf-8") as f:
            f.write("# 与 MiniMind2-Small 的对比（全量验证集，同一协议）\n\n")
            f.write(txt + "\n")
        print("\n  已保存 ->", out)


if __name__ == "__main__":
    main()
