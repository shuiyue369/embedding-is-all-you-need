# -*- coding: utf-8 -*-
"""训练进度快照（供反复调用）。"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(HERE, "results", "r4_res_ext.jsonl")


def main():
    rows = [json.loads(l) for l in open(P, encoding="utf-8") if l.strip()]
    rows.sort(key=lambda z: z["step"])
    ph2 = [z for z in rows if z["step"] > 61035]
    z = rows[-1]
    wn = math.sqrt(sum(v * v for v in z["weights"]))
    b = min(ph2, key=lambda q: q["val_loss"])
    print("  step {}/122070   {:.3f}B/2B ({:.1f}%)".format(
        z["step"], z["tokens"] / 1e9, z["tokens"] / 2e9 * 100))
    print("  val {:.4f}   段最优 {:.4f} @{:.3f}B   top5 {:.2f}%   |w| {:.3f}".format(
        z["val_loss"], b["val_loss"], b["tokens"] / 1e9,
        z["top5"] * 100, wn))
    print("  距 phase1 最优 3.4772 : {:+.4f}".format(z["val_loss"] - 3.4772))
    print("  剩余 {:.0f}M token，约 {:.1f} 小时（按 15.6 ktok/s）".format(
        (2e9 - z["tokens"]) / 1e6, (2e9 - z["tokens"]) / 15600 / 3600))
    print()
    print("  最近 4 点：")
    for q in rows[-4:]:
        wq = math.sqrt(sum(v * v for v in q["weights"]))
        print("    {:>6}  {:.3f}B  val {:.4f}  top5 {:5.2f}%  |w| {:.3f}".format(
            q["step"], q["tokens"] / 1e9, q["val_loss"], q["top5"] * 100, wq))


if __name__ == "__main__":
    main()
