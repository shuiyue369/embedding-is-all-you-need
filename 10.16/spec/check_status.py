# -*- coding: utf-8 -*-
"""检查 c2/c3/c1 的训练状态，用与 train_spec.py 完全一致的 patience 判据。

train_spec.py 的逻辑：
    if vl < best - 1e-4: best, bad = vl, 0
    else:                bad += 1
即"与历史最优比较"，不是"与上一点比较"。
"""
import json
import os
import sys
import time

RES = os.path.join("10.16", "spec", "results")
BUDGET = 3_000_000_000
# 与 run_all.py 保持一致：patience 已从 3 改为 10（见 run_all.py 的注释）
PATIENCE = 10
CFGS = [
    ("c2_r1_d512_b2", "r=1 d=512 b=2", 183105),
    ("c3_r2_d512_b2", "r=2 d=512 b=2", None),
    ("c1_r4_d256_b5", "r=4 d=256 b=5", None),
]


def load(name):
    p = os.path.join(RES, "long_{}.jsonl".format(name))
    if not os.path.exists(p):
        return None
    rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    rows = [z for z in rows if "val_loss" in z]
    rows.sort(key=lambda z: z["tokens"])
    return rows or None


def patience(rows):
    """复现 train_spec.py 的 best/bad 计算"""
    best, bad = float("inf"), 0
    for z in rows:
        vl = z["val_loss"]
        if vl < best - 1e-4:
            best, bad = vl, 0
        else:
            bad += 1
    return best, bad


def main():
    for name, label, steps in CFGS:
        rows = load(name)
        if not rows:
            print("{:<20} 无数据".format(label))
            continue
        best, bad = patience(rows)
        z = rows[-1]
        # 吞吐：续训会让 secs 重置，所以只用"正常区间"（secs 递增且速率合理）的中位数
        rates = []
        for i in range(1, len(rows)):
            dt = rows[i]["secs"] - rows[i - 1]["secs"]
            dk = (rows[i]["tokens"] - rows[i - 1]["tokens"]) / 1e3
            if dt > 0 and dk > 0:
                r0 = dk / dt
                if 1.0 < r0 < 500.0:     # ktok/s 的合理范围，剔除续训断点
                    rates.append(r0)
        rates.sort()
        kt = rates[len(rates) // 2] if rates else 0.0
        rem = (BUDGET - z["tokens"]) / (kt * 1e3) if kt > 0 else 0
        print("{:<20} step {:<7} {:>6.0f}M/{:.0f}M ({:4.1f}%)  "
              "val {:.4f} (best {:.4f})  top5 {:5.2f}%  未改善 {}/{}  "
              "{:.1f} ktok/s  剩余 {:.1f}h".format(
                  label, z["step"], z["tokens"] / 1e6, BUDGET / 1e6,
                  z["tokens"] / BUDGET * 100, z["val_loss"], best,
                  z["top5"] * 100, bad, PATIENCE, kt, rem / 3600))
        if bad >= PATIENCE:
            print("    !! 应已早停（bad={}）".format(bad))


if __name__ == "__main__":
    main()
