# -*- coding: utf-8 -*-
"""分析 r=1 / r=2 长训是否过拟合，并做学习曲线外推。"""
import json
import math
import os
import statistics

D = os.path.join("10.16", "spec", "results", "server")


def load(name):
    p = os.path.join(D, name + ".jsonl")
    rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    return sorted(rows, key=lambda z: z["tokens"])


def main():
    r1 = load("r1_long")
    r2 = load("r2_long")

    print("=" * 66)
    print("一、最后 6 点的逐点变化")
    print("=" * 66)
    for nm, rows in (("r1", r1), ("r2", r2)):
        print(f"  {nm}:")
        for i in range(len(rows) - 6, len(rows)):
            z, p = rows[i], rows[i - 1]
            d = z["val_loss"] - p["val_loss"]
            tag = "降" if d < 0 else "升"
            print(f"    {z['tokens']/1e6:>7.1f}M  val {z['val_loss']:.4f}"
                  f"  d={d:+.4f}  {tag}")

    print()
    print("=" * 66)
    print("二、整个训练里 val 恶化的次数（过拟合的信号）")
    print("=" * 66)
    for nm, rows in (("r1", r1), ("r2", r2)):
        ups = [i + 1 for i in range(1, len(rows))
               if rows[i]["val_loss"] > rows[i - 1]["val_loss"]]
        print(f"  {nm}: {len(ups)} 次恶化 / {len(rows)-1} 个间隔，出现在第 {ups} 点")

    print()
    print("=" * 66)
    print("三、学习曲线外推：L(t) = L_inf + A * t^(-alpha)")
    print("=" * 66)
    print("  （只取 t >= 100M 的点，避开 warmup 与早期陡降）")
    for nm, rows in (("r1", r1), ("r2", r2)):
        pts = [(z["tokens"] / 1e6, z["val_loss"]) for z in rows if z["tokens"] >= 100e6]
        best = None
        # 网格搜索 L_inf, alpha；A 用线性最小二乘解
        for linf_i in range(1500, 2300):
            lin_inf = linf_i / 1000.0
            for alpha_i in range(20, 400):
                alpha = alpha_i / 100.0
                xs = [t ** (-alpha) for t, _ in pts]
                ys = [v - lin_inf for _, v in pts]
                sxx = sum(x * x for x in xs)
                if sxx <= 0:
                    continue
                A = sum(x * y for x, y in zip(xs, ys)) / sxx
                err = sum((lin_inf + A * x - y) ** 2 for x, (_, y) in zip(xs, pts))
                if A <= 0:
                    continue
                if best is None or err < best[0]:
                    best = (err, lin_inf, A, alpha)
        err, lin_inf, A, alpha = best
        n = len(pts)
        rmse = math.sqrt(err / n)
        cur_t, cur_v = pts[-1]
        pred_2b = lin_inf + A * (2000.0 ** (-alpha))
        pred_4b = lin_inf + A * (4000.0 ** (-alpha))
        print(f"\n  {nm}: 拟合点 {n} 个, RMSE {rmse:.4f}")
        print(f"    L_inf = {lin_inf:.4f}   A = {A:.3f}   alpha = {alpha:.2f}")
        print(f"    当前 {cur_t:.0f}M: 实测 {cur_v:.4f}")
        print(f"    外推 2000M: {pred_2b:.4f}   (再降 {cur_v-pred_2b:+.4f})")
        print(f"    外推 4000M: {pred_4b:.4f}   (再降 {cur_v-pred_4b:+.4f})")
        print(f"    距渐近线 L_inf 还有 {cur_v-lin_inf:.4f}")

    print()
    print("=" * 66)
    print("四、收敛速度对比：val 每 100M token 的下降量")
    print("=" * 66)
    for nm, rows in (("r1", r1), ("r2", r2)):
        print(f"  {nm}:")
        for lo in (200, 400, 600, 800, 1000, 1100):
            seg = [z for z in rows if lo * 1e6 <= z["tokens"] < (lo + 200) * 1e6]
            if len(seg) >= 2:
                d = (seg[-1]["val_loss"] - seg[0]["val_loss"]) / \
                    ((seg[-1]["tokens"] - seg[0]["tokens"]) / 1e8)
                print(f"    {lo}-{lo+200}M: 每 100M 下降 {-d:.4f}")


if __name__ == "__main__":
    main()
