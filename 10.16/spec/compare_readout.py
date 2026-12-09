# -*- coding: utf-8 -*-
"""残差读出网格对照表（配合 10.16/spec/残差读出/resread.py）。

用法: python compare_readout.py
"""
import glob
import json
import os

BASE = os.path.join("10.16", "spec", "残差读出")
RES = os.path.join(BASE, "results")
MARKS = [50e6, 100e6, 150e6, 200e6, 250e6, 300e6]
ORDER = ["r2_mean", "r2_res", "r3_mean", "r3_res", "r4_mean", "r4_res"]


def load(name):
    p = os.path.join(RES, name + ".jsonl")
    if not os.path.exists(p):
        return None
    rows = []
    for line in open(p, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            z = json.loads(line)
        except Exception:
            continue
        if "val_loss" in z and "tokens" in z:
            rows.append(z)
    rows.sort(key=lambda z: z["tokens"])
    return rows or None


def at_token(rows, target):
    c = [z for z in rows if abs(z["tokens"] - target) <= target * 0.06]
    return min(c, key=lambda z: abs(z["tokens"] - target)) if c else None


def main():
    data = {n: r for n in ORDER if (r := load(n))}

    print("=" * 96)
    print("一、总览")
    print("=" * 96)
    print("{:<10}{:>11}{:>6}{:>9}{:>10}{:>9}{:>9}{:>22}".format(
        "配置", "参数", "点数", "已训", "最优val", "@token", "最优top5", "最终有效行权重 w"))
    print("-" * 96)
    for n, rows in data.items():
        b = min(rows, key=lambda z: z["val_loss"])
        b5 = max(rows, key=lambda z: z["top5"])
        w = rows[-1].get("weights")
        ws = "-" if not w else "[" + ", ".join("{:.3f}".format(v) for v in w) + "]"
        print("{:<10}{:>11,}{:>6}{:>8.0f}M{:>10.4f}{:>8.0f}M{:>8.2f}%{:>22}".format(
            n, rows[-1].get("params", 0), len(rows), rows[-1]["tokens"] / 1e6,
            b["val_loss"], b["tokens"] / 1e6, b5["top5"] * 100, ws))

    print()
    print("=" * 96)
    print("二、同 token 位置对照（val / top5%）")
    print("=" * 96)
    hdr = "{:>8}".format("token")
    for n in data:
        hdr += "{:>15}".format(n)
    print(hdr)
    print("-" * 96)
    for m in MARKS:
        line = "{:>7.0f}M".format(m / 1e6)
        any_ = False
        for n, rows in data.items():
            z = at_token(rows, m)
            if z is None:
                line += "{:>15}".format("-")
            else:
                line += "{:>15}".format("{:.4f}/{:.2f}".format(
                    z["val_loss"], z["top5"] * 100))
                any_ = True
        if any_:
            print(line)

    print()
    print("=" * 96)
    print("三、核心对照：同 r 下 mean vs res（Δ = res − mean，负值表示 res 更好）")
    print("=" * 96)
    for r in (2, 3, 4):
        a, b = "r{}_mean".format(r), "r{}_res".format(r)
        if a not in data or b not in data:
            miss = [x for x in (a, b) if x not in data]
            print("  r={}: 数据未齐（缺 {}）".format(r, ", ".join(miss)))
            continue
        print("  r={}:".format(r))
        for m in MARKS:
            za, zb = at_token(data[a], m), at_token(data[b], m)
            if za and zb:
                d = zb["val_loss"] - za["val_loss"]
                flag = "  <<< 超过 2 个标准误" if abs(d) > 0.011 else ""
                print("    {:>6.0f}M  mean {:.4f}  res {:.4f}  Δ {:+0.4f}{}".format(
                    m / 1e6, za["val_loss"], zb["val_loss"], d, flag))

    print()
    print("=" * 96)
    print("四、gate 演化（有效行权重 w 随时间）")
    print("=" * 96)
    for n in data:
        rows = data[n]
        if "mean" in n:
            print("  {:<9} mean 读出，无 gate".format(n))
            continue
        print("  {}:".format(n))
        for z in rows:
            if (z["step"] // 1000) % 5 == 0 or z is rows[-1]:
                w = z.get("weights")
                if w:
                    print("    step {:>6}  {:.0f}M  w = [{}]".format(
                        z["step"], z["tokens"] / 1e6,
                        ", ".join("{:+.3f}".format(v) for v in w)))

    print()
    print("  判读：")
    print("   - w 全为 1/r（t≈0）=> 残差读出退化成 mean，说明行差无可用信息")
    print("   - w 明显偏离 1/r、或出现负值 => 机制真的接上了（负值=进入外推区）")
    print("   - 同 r 的 Δ 需 |Δ| > 0.011 才算超过 2 个标准误；否则写「无法判定」")


if __name__ == "__main__":
    main()
