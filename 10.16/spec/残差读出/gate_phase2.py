# -*- coding: utf-8 -*-
"""gate 方向收敛性（修正判据：角速度），按 phase 分段统计。

判据说明：
  旧判据「每千步 |dw|」混了学习率影响，会把标度漂移误读成方向漂移。
  正确判据是 u = w/‖w‖ 的角速度：< 1°/千步 视为方向已收敛。
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(HERE, "results", "r4_res_ext.jsonl")


def u(w):
    n = math.sqrt(sum(v * v for v in w))
    return [v / n for v in w], n


def ang(a, b):
    c = max(-1.0, min(1.0, sum(x * y for x, y in zip(a, b))))
    return math.degrees(math.acos(c))


def main():
    rows = [json.loads(l) for l in open(P, encoding="utf-8") if l.strip()]
    rows.sort(key=lambda z: z["step"])
    print("gate 方向收敛性（角速度判据）· {} 个点".format(len(rows)))

    segs = [("phase1 全程", 18310, 61035),
            ("phase1 后1/4", 50000, 61035),
            ("phase2 全程", 61035, 122070),
            ("phase2 近10点", rows[-11]["step"], rows[-1]["step"])]
    for lab, a, b in segs:
        s = [z for z in rows if a < z["step"] <= b]
        if len(s) < 3:
            continue
        angs = [ang(u(s[i - 1]["weights"])[0], u(s[i]["weights"])[0])
                for i in range(1, len(s))]
        U, N = u(s[-1]["weights"])
        print("  {:<14} 点数{:>3}  平均角速度 {:6.3f}°/千步   ‖w‖ {:5.3f}".format(
            lab, len(s), sum(angs) / len(angs), N))
        print("                 末方向 u = [{}]".format(
            " ".join("{:+.3f}".format(v) for v in U)))

    print("\n  phase2 内走向（每 3000 步）:")
    for z in rows:
        if z["step"] > 61035 and z["step"] % 3000 == 0:
            U, N = u(z["weights"])
            print("    {:>6}  w={}  ‖w‖ {:.3f}  u3 {:+.3f}".format(
                z["step"], [round(v, 3) for v in z["weights"]], N, U[2]))

    w = rows[-1]["weights"]
    g = w[3]
    b = w[2] + g
    a = w[1] + b
    print("\n  最新（step {}）换成用户记法: α={:.3f}  β={:.3f}  γ={:.3f}".format(
        rows[-1]["step"], a, b, g))


if __name__ == "__main__":
    main()
