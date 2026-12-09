# -*- coding: utf-8 -*-
"""阶段分析：给一组 jsonl 出完整结论（只读，不碰训练）。

用法：
    python phase_report.py                      # 默认分析 r4_res_ext
    python phase_report.py r4_res_ext r4_res     # 指定多个

输出：
  1. 分阶段（按 step 段切）最优 val / top5 / tokens
  2. 完整轨迹（压缩显示）
  3. gate 方向 u / 模长 ‖w‖ / 角速度（正确判据）
  4. 与 r=1 基线和其它配置在等 token 位置的对照
  5. 收敛 / 过拟合判定
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
BASE = os.path.join(HERE, "..", "results")

SEGS = [(0, 61035, "phase1 (1B)"), (61035, 122070, "phase2 (2B)"),
        (122070, 183105, "phase3 (3B)"), (183105, 244140, "phase4 (4B)")]


def load(name):
    for d, suf in ((RES, ""), (BASE, "")):
        p = os.path.join(d, name + ".jsonl")
        if os.path.exists(p):
            rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
            rows.sort(key=lambda z: z["step"])
            return rows
    return None


def u_of(w):
    n = math.sqrt(sum(v * v for v in w))
    return [v / n for v in w], n


def ang(u1, u2):
    c = max(-1.0, min(1.0, sum(a * b for a, b in zip(u1, u2))))
    return math.degrees(math.acos(c))


def at(rows, t, tol=0.04):
    c = [z for z in rows if abs(z["tokens"] - t) <= t * tol]
    return min(c, key=lambda z: abs(z["tokens"] - t)) if c else None


def analyse(name):
    rows = load(name)
    if not rows:
        print("跳过（无数据）:", name)
        return
    print("=" * 92)
    print("{}   共 {} 个评估点".format(name, len(rows)))
    print("=" * 92)

    # 1. 分段
    print("\n[1] 分段最优")
    print("  {:<16}{:>8}{:>10}{:>9}{:>7}{:>9}".format(
        "段", "点数", "最优val", "@tokens", "ppl", "最优top5"))
    for a, b, lab in SEGS:
        seg = [z for z in rows if a < z["step"] <= b] if a else \
              [z for z in rows if z["step"] <= b]
        if not seg:
            continue
        bb = min(seg, key=lambda z: z["val_loss"])
        b5 = max(seg, key=lambda z: z["top5"])
        print("  {:<16}{:>8}{:>10.4f}{:>8.0f}M{:>7.2f}{:>8.2f}%".format(
            lab, len(seg), bb["val_loss"], bb["tokens"] / 1e6,
            math.exp(min(bb["val_loss"], 20)), b5["top5"] * 100))

    # 2. 轨迹（每 ~5% 取一点）
    print("\n[2] 轨迹（抽稀）")
    k = max(1, len(rows) // 24)
    print("  {:>7}{:>9}{:>9}{:>9}{:>8}".format("step", "tokens", "val", "top5", "‖w‖"))
    for i, z in enumerate(rows):
        if i % k and i != len(rows) - 1:
            continue
        _, n = u_of(z["weights"])
        print("  {:>7}{:>8.2f}B{:>9.4f}{:>8.2f}%{:>8.3f}".format(
            z["step"], z["tokens"] / 1e9, z["val_loss"], z["top5"] * 100, n))

    # 3. gate 方向
    print("\n[3] gate 方向 / 模长 / 角速度")
    wn = [u_of(z["weights"])[1] for z in rows]
    print("  ‖w‖: {:.3f} → {:.3f}".format(wn[0], wn[-1]))
    print("  {:<10}{:>9}{:>8}{:>10}{:>9}".format("段", "‖w‖末", "角速度", "末方向 u", ""))
    for a, b, lab in SEGS:
        seg = [z for z in rows if a < z["step"] <= b] if a else \
              [z for z in rows if z["step"] <= b]
        if len(seg) < 3:
            continue
        angs = []
        for i in range(1, len(seg)):
            u1, _ = u_of(seg[i - 1]["weights"])
            u2, _ = u_of(seg[i]["weights"])
            angs.append(ang(u1, u2))
        u, n = u_of(seg[-1]["weights"])
        print("  {:<10}{:>9.3f}{:>7.3f}°  [{}]".format(
            lab, n, sum(angs) / len(angs),
            " ".join("{:+.3f}".format(v) for v in u)))
    print("  判读：角速度 < 1°/千步 ⇒ 方向已收敛；模长增长属标度自由度")

    # 4. 等 token 对照
    print("\n[4] 等 token 对照（vs r=1 基线、其它配置）")
    others = [("r1", load("long_c2_r1_d512_b2")), ("r2_mean", load("r2_mean")),
              ("r2_res", load("r2_res")), ("r4_res", load("r4_res"))]
    print("  {:<10}{:>10}{:>9}{:>8}{:>8}".format("配置", "tokens", "val", "top5", "Δval"))
    for t in (0.3e9, 0.6e9, 1.0e9, 1.5e9, 2.0e9):
        z = at(rows, t)
        if not z:
            continue
        print("  --- {:.2f}B ---".format(t / 1e9))
        for nm, rr in [("**本配置**", rows)] + others:
            if not rr:
                continue
            q = at(rr, t)
            if not q:
                continue
            dv = q["val_loss"] - z["val_loss"]
            print("  {:<10}{:>9.2f}B{:>9.4f}{:>7.2f}%{:>+8.4f}".format(
                nm, q["tokens"] / 1e9, q["val_loss"], q["top5"] * 100,
                0.0 if nm == "**本配置**" else dv))

    # 5. 判定
    print("\n[5] 判定")
    bb = min(rows, key=lambda z: z["val_loss"])
    tail = rows[-1]
    gap = tail["val_loss"] - bb["val_loss"]
    print("  最优 val {:.4f} @{:.2f}B ; 当前 {:.4f} ; 差 {:+.4f}".format(
        bb["val_loss"], bb["tokens"] / 1e9, tail["val_loss"], gap))
    print("  是否过拟合：{}".format(
        "是（当前明显差于最优）" if gap > 0.02 else "否（仍在最优附近）"))


if __name__ == "__main__":
    names = sys.argv[1:] or ["r4_res_ext"]
    for n in names:
        analyse(n)
        print()
