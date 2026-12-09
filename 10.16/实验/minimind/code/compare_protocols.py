# -*- coding: utf-8 -*-
"""三口径对比：同 token / 同算力 / 最终收敛。

为什么需要：同 token 比较会把算力差距藏起来。
r=4 每 token 的乘加量是 r=1 的 5.32 倍（实测墙钟 8.5 倍），
所以「r=4 在 45M token 时略优」的真实含义是「r=4 烧了 5 倍算力才打平」。

每 token MACs（解析式，L=340, d=512, inter=1408, heads=8, kv=2, hd=64）：
  投影   r × (d² + d·128 + d·128 + d²)      = r × 655,360
  MLP    r × 3·d·inter                       = r × 2,162,688
  注意力 r² × 2·L·d                          = r² × 348,160
  → r=1: 3,166,208    r=4: 16,842,752   比值 5.32×

用法:
    python compare_protocols.py
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
RES = os.path.join(ROOT, "results")
DATA = os.path.join(ROOT, "data")

L, D, INTER = 340, 512, 1408
TOTAL_STEPS = 9908
TOK_PER_STEP = 87040


def macs_per_token(r):
    proj = r * (D * D + D * 128 + D * 128 + D * D)
    mlp = r * 3 * D * INTER
    attn = r * r * 2 * L * D
    return proj + mlp + attn


def load(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        return []
    out = []
    for line in open(p, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        z = json.loads(line)
        # 绝对 token = opt_step × 87040（日志里的 tokens 是会话内计数，续训后会重置）
        st = z.get("step", 0)
        z["abs_tokens"] = st * TOK_PER_STEP
        out.append(z)
    out.sort(key=lambda z: z["abs_tokens"])
    return out


def best_at(rows, tokens):
    """取最接近给定 token 的评估点。"""
    if not rows:
        return None
    return min(rows, key=lambda z: abs(z["abs_tokens"] - tokens))


def main():
    m1, m4 = macs_per_token(1), macs_per_token(4)
    ratio = m4 / m1
    print("  每 token MACs:  r=1 {:,}   r=4 {:,}   比值 {:.2f}×".format(m1, m4, ratio))
    r1 = load("r1_aligned.jsonl")
    r4 = load("r4_aligned.jsonl")
    off = {}
    b = os.path.join(DATA, "official_baseline_official_protocol.json")
    if os.path.exists(b):
        off = json.load(open(b, encoding="utf-8"))

    print("\n  === ① 同 token（同数据量，但 r=4 多花 5.3× 算力）===")
    print("  {:>10}{:>12}{:>12}{:>10}".format("token", "r=1 ppl", "r=4 ppl", "r=4 领先"))
    for t in (5e6, 1e7, 2e7, 3e7, 4.5e7, 6e7, 9e7, 1.4e8):
        a, c = best_at(r1, t), best_at(r4, t)
        if not a or not c:
            continue
        if abs(a["abs_tokens"] - t) > t * 0.35 or abs(c["abs_tokens"] - t) > t * 0.35:
            continue
        d = (a["ppl"] - c["ppl"]) / a["ppl"] * 100
        print("  {:>10.1f}{:>12.2f}{:>12.2f}{:>9.1f}%".format(t / 1e6, a["ppl"], c["ppl"], d))

    print("\n  === ② 同算力（把 r=4 的 token 数乘 5.32 折算成 r=1 等价算力）===")
    print("  {:>16}{:>12}{:>12}".format("等价 r=1 token", "r=1 ppl", "r=4 ppl"))
    for eq in (1e7, 2e7, 5e7, 1e8, 2e8, 3e8):
        a = best_at(r1, eq)
        c = best_at(r4, eq / ratio)
        if not a or not c:
            continue
        if abs(a["abs_tokens"] - eq) > eq * 0.35:
            continue
        if abs(c["abs_tokens"] * ratio - eq) > eq * 0.35:
            continue
        print("  {:>16.0f}{:>12.2f}{:>12.2f}".format(
            eq / 1e6, a["ppl"], c["ppl"]))

    print("\n  === ③ 各自最优（含官方基线）===")
    if r1:
        b1 = min(r1, key=lambda z: z["val_loss"])
        print("  r=1 最优: ppl {:.2f}  @ {:.1f}M token  (top1 {:.2f}%  top5 {:.2f}%)".format(
            b1["ppl"], b1["abs_tokens"] / 1e6, b1["top1"] * 100, b1["top5"] * 100))
    if r4:
        b4 = min(r4, key=lambda z: z["val_loss"])
        print("  r=4 最优: ppl {:.2f}  @ {:.1f}M token  (top1 {:.2f}%  top5 {:.2f}%)".format(
            b4["ppl"], b4["abs_tokens"] / 1e6, b4["top1"] * 100, b4["top5"] * 100))
    if off:
        print("  官方基线: ppl {:.2f}  (top1 {:.2f}%  top5 {:.2f}%)".format(
            off["ppl"], off["top1"] * 100, off["top5"] * 100))

    print("\n  === ④ 进度 ===")
    for name, rows in (("r=1", r1), ("r=4", r4)):
        if rows:
            st = rows[-1]["step"]
            print("  {}: {}/{} 步 = {:.1f}% 预算".format(
                name, st, TOTAL_STEPS, st / TOTAL_STEPS * 100))


if __name__ == "__main__":
    main()
