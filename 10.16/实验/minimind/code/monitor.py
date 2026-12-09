# -*- coding: utf-8 -*-
"""巡查用：打印 r=4 最新两点 + r=1 在【相同新数据量】处的配对值。

纪律：r=1 的对比数字一律由本脚本配对算出，不允许人工估计。

用法: python monitor.py [--n 2]
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.abspath(os.path.join(HERE, "..", "results"))
OFF1, OFF4 = 10134, 9884
TOK = 87040


def load(name, off):
    rows = []
    p = os.path.join(RES, name)
    for line in open(p, encoding="utf-8-sig"):
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    rows = sorted([z for z in rows if z["step"] >= off], key=lambda z: z["step"])
    return rows


def mm(z, off):
    return (z["step"] - off) * TOK / 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2)
    args = ap.parse_args()
    r1 = load("r1_round2.jsonl", OFF1)
    r4 = load("r4_round2.jsonl", OFF4)
    total_steps, start4, start1 = 19830, OFF4, OFF1
    for z in r4[-args.n:]:
        t = mm(z, OFF4)
        a = min(r1, key=lambda q: abs(mm(q, OFF1) - t))
        da = abs(mm(a, OFF1) - t)
        prog = (z["step"] - start4) / total_steps * 100
        print("  step {:>6} {:>6.0f}M ({:>4.1f}%) | r4 ppl {:.3f} top1 {:.2f}% top5 {:.2f}% | "
              "r1@同数据 ppl {:.3f} top1 {:.2f}% | Δ ppl {:+.3f} top1 {:+.2f}pp (配误差{:.0f}M)".format(
                  z["step"], t, prog, z["ppl"], z["top1"] * 100, z["top5"] * 100,
                  a["ppl"], a["top1"] * 100, z["ppl"] - a["ppl"],
                  (z["top1"] - a["top1"]) * 100, da))
        if "train_ppl" in z and z["train_ppl"] is not None:
            print("        train_ppl {:.3f}  gap {:+.3f}  lr {:.2e}".format(
                z["train_ppl"], z["train_ppl"] - z["ppl"], z["lr"]))


if __name__ == "__main__":
    main()
