# -*- coding: utf-8 -*-
"""算账：要让语义维度达到 r×256，"加行"和"加宽 d"各要多少参数？

本文件只做解析计算，不训练模型。用来证明用户的核心命题：
  · 加行 r：block 参数 = (12 d² + 2d)·L 与 r 无关；语义容量 = r·d（线性）
  · 加宽 d：block 参数 ∝ d²；语义容量 ∝ d
所以"每单位语义容量的参数代价"在加宽时是 O(d)，在加行时是 O(d/r)。
"""
import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V = 1000
L = 2            # block 数
MLP = 4.0        # mlp 比例


def params(d, r, vocab=V, blocks=L, mlp_ratio=MLP, tied=True):
    qkvo = 4 * d * d
    mlp = 2 * int(round(mlp_ratio * d)) * d
    block = (qkvo + mlp + 2 * d) * blocks
    emb = vocab * d
    row = r * d
    return {"tok_emb": emb, "row_emb": row, "block": block,
            "total": emb + row + block + (0 if tied else vocab * d)}


def solve_d(target, r=1, vocab=V, blocks=L, mlp_ratio=MLP, d_min=64):
    """解出与 target 参数量最接近的整数 d（r=1 的单行基线）

    注意 d 的搜索下限要 ≥ 目标语义容量 r×256，上限放到 4096：
    因为 block 参数 ∝ d²，要让单行模型的语义容量达到 r×256，
    需要的 d 会非常大，词表那点线性开销可以忽略。
    """
    best, bd = None, None
    for d in range(d_min, 4097, 8):
        p = params(d, r, vocab, blocks, mlp_ratio)["total"]
        if best is None or abs(p - target) < best:
            best, bd = abs(p - target), d
    return bd, params(bd, r, vocab, blocks, mlp_ratio)["total"]


def main():
    out = {"note": "只做解析计算；语义容量 = r×d",
           "fixed": {"vocab": V, "blocks": L, "mlp_ratio": MLP, "d_lock": 256},
           "rows": [], "width": []}
    print(f"{'r':>3}{'语义容量':>10}{'参数量':>11}{'block参数':>11}"
          f"{'参数/语义维度':>15}{'同容量需 d':>12}{'该 d 参数量':>13}{'放大倍数':>10}")
    for r in (1, 2, 4, 6, 8, 12, 16):
        p = params(256, r)["total"]
        cap = r * 256
        d_eq, p_eq = solve_d(p, r=1, d_min=max(64, cap))
        rec = {"r": r, "sem_capacity": cap, "d": 256, "params": p,
               "block_params": params(256, r)["block"],
               "params_per_sem_dim": round(p / cap, 2),
               "d_for_same_capacity_single_row": d_eq,
               "params_of_that_d": p_eq,
               "param_blowup_factor": round(p_eq / p, 2)}
        out["rows"].append(rec)
        print(f"{r:>3}{cap:>10}{p:>11,}{rec['block_params']:>11,}"
              f"{rec['params_per_sem_dim']:>15.2f}{d_eq:>12}{p_eq:>13,}"
              f"{rec['param_blowup_factor']:>10.2f}x")
    print()
    print("反过来：把 d 从 256 加宽，语义容量每 +256 需要多少参数")
    print(f"{'d':>5}{'语义容量':>10}{'参数量':>12}{'Δ参数':>11}{'Δ容量':>9}{'每维增量参数':>14}")
    prev = None
    for d in (256, 320, 384, 448, 512, 640, 768):
        p = params(d, 1)["total"]
        cap = d
        rec = {"d": d, "sem_capacity": cap, "params": p}
        if prev:
            rec["delta_params"] = p - prev[1]
            rec["delta_capacity"] = cap - prev[0]
            rec["params_per_added_dim"] = round((p - prev[1]) / (cap - prev[0]), 1)
            print(f"{d:>5}{cap:>10}{p:>12,}{p-prev[1]:>11,}{cap-prev[0]:>9}"
                  f"{rec['params_per_added_dim']:>14.1f}")
        else:
            print(f"{d:>5}{cap:>10}{p:>12,}{'-':>11}{'-':>9}{'-':>14}")
        out["width"].append(rec)
        prev = (cap, p)
    with open(os.path.join(ROOT, "results", "budget_accounting.json"), "w",
              encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("\nsaved results/budget_accounting.json")


if __name__ == "__main__":
    main()
