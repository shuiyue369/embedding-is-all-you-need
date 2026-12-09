# -*- coding: utf-8 -*-
"""gate 的"方向 vs 模长"分解。

判据修正（重要）：
  之前用「每千步 |dw|」判收敛，这个量混了学习率的影响，会把**标度漂移**
  误读成方向漂移。正确判据是：
    u = w / ‖w‖      （方向 = 语义：哪几行加、哪几行减、比例多少）
    ‖w‖              （模长 = 纯增益/标度）
  方向角速度 dθ/dstep → 0 才叫"行间关系收敛"；模长可以一直涨而不影响语义。

用法: python gate_analysis.py [配置名 ...]
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")


def load(name):
    p = os.path.join(RES, name + ".jsonl")
    if not os.path.exists(p):
        return None
    rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    rows.sort(key=lambda z: z["step"])
    return rows or None


def u_of(w):
    n = math.sqrt(sum(v * v for v in w))
    return [v / n for v in w], n


def analyse(name):
    rows = load(name)
    if not rows:
        print("跳过（无数据）:", name)
        return
    print("=" * 88)
    print(name)
    print("=" * 88)
    print("  step   tokens   ‖w‖     u = w/‖w‖                              dθ(°)   val")
    prev_u = None
    for z in rows:
        w = z["weights"]
        u, n = u_of(w)
        d = ""
        if prev_u is not None:
            c = max(-1.0, min(1.0, sum(u[i] * prev_u[i] for i in range(len(u)))))
            d = "{:.3f}".format(math.degrees(math.acos(c)))
        if z["step"] % max(1, (rows[-1]["step"] // 20)) < 1000 or z is rows[-1]:
            print("  {:>5} {:>5.0f}M  {:6.3f}  [{}]  {:>6}  {:.4f}".format(
                z["step"], z["tokens"] / 1e6, n,
                " ".join("{:+.3f}".format(v) for v in u), d, z["val_loss"]))
        prev_u = u

    # 角速度：后 20% 的平均每步转角
    n0 = max(1, int(len(rows) * 0.8))
    angs = []
    for i in range(n0, len(rows)):
        u1, _ = u_of(rows[i - 1]["weights"])
        u2, _ = u_of(rows[i]["weights"])
        c = max(-1.0, min(1.0, sum(u1[k] * u2[k] for k in range(len(u1)))))
        angs.append(math.degrees(math.acos(c)))
    if angs:
        print("\n  后 20% 段的角速度：均值 {:.4f}° / 千步   最大 {:.4f}°".format(
            sum(angs) / len(angs), max(angs)))
        print("  判读：< 1° => 方向已收敛（剩的只是模长漂移）；> 5° => 方向仍在变")
    wn = [u_of(z["weights"])[1] for z in rows]
    print("  ‖w‖ 从 {:.3f} → {:.3f}（{:.2f} 倍）".format(
        wn[0], wn[-1], wn[-1] / max(1e-9, wn[0])))


if __name__ == "__main__":
    names = sys.argv[1:] or ["r2_res", "r4_res", "r4_res_ext"]
    for n in names:
        analyse(n)
        print()
