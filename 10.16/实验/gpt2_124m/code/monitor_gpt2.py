# -*- coding: utf-8 -*-
"""看护脚本：把所有已存在的尝试（含消融变体）与 r=1 按相同 step 配对。

用法: python3 monitor_gpt2.py [--jsonl-dir /root/exp/results] [--n 6]
"""
import argparse
import json
import os

# 标签 -> 文件名（顺序即显示顺序）
RUNS = [
    ("r=1", "r1_full.jsonl"),
    ("r=2", "r2_full.jsonl"),
    ("r=3", "r3_full.jsonl"),
    ("r=4", "r4_full.jsonl"),
    ("r4x5", "r4x5_full.jsonl"),
    ("r4core", "r4core_full.jsonl"),
    ("r4jmix", "r4jmix_full.jsonl"),
]


def load(path):
    if not os.path.exists(path):
        return []
    rows = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if not r.get("final"):
            rows.append(r)
    return sorted(rows, key=lambda z: z["step"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl-dir", default="/root/exp/results")
    ap.add_argument("--n", type=int, default=6)
    args = ap.parse_args()

    runs = {}
    for label, fn in RUNS:
        rows = load(os.path.join(args.jsonl_dir, fn))
        if rows:
            runs[label] = rows
    if not runs:
        print("  还没有评估点")
        return

    print("  ── 最新状态 ──")
    for label, _ in RUNS:
        if label not in runs:
            continue
        z = runs[label][-1]
        print(f"  {label:8s} step {z['step']:>3}  loss {z['train_loss']:.4f}  "
              f"val {z['val_loss']:.4f}  ppl {z['ppl']:>8.2f}  lr {z['lr']:.2e}  "
              f"行秩 {z.get('row_effrank', 0):.2f}  {z['tokens']/1e9:.3f}B")

    if "r=1" not in runs:
        return
    base = {z["step"]: z for z in runs["r=1"]}
    others = [k for k, _ in RUNS if k != "r=1" and k in runs]
    if not others:
        return

    have = set()
    for k in others:
        have |= {z["step"] for z in runs[k]}
    steps = sorted(s for s in base if s in have)

    print("\n  ── 与 r=1 配对（Δ = 该模型 − r=1，负值 = 更好）──")
    print("  step  tokens   r=1    " + "".join(f"  {k:>7s}   Δ" for k in others))
    for sp in steps[-args.n:]:
        line = f"  {sp:>4}  {base[sp]['tokens']/1e9:.3f}B  {base[sp]['val_loss']:7.4f}"
        for k in others:
            m = {z["step"]: z for z in runs[k]}
            if sp in m:
                line += f"  {m[sp]['val_loss']:7.4f} {m[sp]['val_loss']-base[sp]['val_loss']:+7.4f}"
            else:
                line += f"  {'—':>7s} {'—':>7s}"
        print(line)

    for k in others:
        m = {z["step"]: z for z in runs[k]}
        d = [m[s]["val_loss"] - base[s]["val_loss"] for s in steps if s in m]
        if d:
            print(f"  {k:8s} 配对 {len(d):>2} 点，Δloss 均值 {sum(d)/len(d):+.4f}，"
                  f"更优 {sum(1 for x in d if x < 0)}/{len(d)}")


if __name__ == "__main__":
    main()
