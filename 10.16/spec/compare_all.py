# -*- coding: utf-8 -*-
"""汇总所有 LM 训练结果，按同 token 位置对照。

用法: python compare_all.py
"""
import glob
import json
import os

RES = os.path.join("10.16", "spec", "results")
RES_SUB = os.path.join(RES, "server")

# 配置元信息（参数数量从 jsonl 里读，这里只放标签）
LABELS = {
    "r1_long": "r=1 d=256 b=5",
    "r2_long": "r=2 d=256 b=5",
    "r2_300M": "r=2 d=256 b=5 (短调度300M)",
    "r1_300M": "r=1 d=256 b=5 (短调度300M)",
    "long_c2_r1_d512_b2": "c2 r=1 d=512 b=2",
    "long_c3_r2_d512_b2": "c3 r=2 d=512 b=2",
    "long_c1_r4_d256_b5": "c1 r=4 d=256 b=5",
}
ORDER = ["r1_300M", "r2_300M", "r1_long", "r2_long",
         "long_c2_r1_d512_b2", "long_c3_r2_d512_b2", "long_c1_r4_d256_b5"]


def load(name):
    for d in (RES, RES_SUB):
        p = os.path.join(d, name + ".jsonl")
        if os.path.exists(p):
            break
    else:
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
    """取最接近 target 的评估点（允许 5% 误差）"""
    cand = [z for z in rows if abs(z["tokens"] - target) <= target * 0.05]
    if not cand:
        return None
    return min(cand, key=lambda z: abs(z["tokens"] - target))


def main():
    data = {}
    for name in ORDER:
        rows = load(name)
        if rows:
            data[name] = rows

    print("=" * 96)
    print("一、各配置总览")
    print("=" * 96)
    print(f"{'配置':<26}{'参数':>11}{'点数':>5}{'已训token':>12}"
          f"{'最优val':>9}{'@token':>9}{'最优top5':>9}{'末尾还在降?':>11}")
    print("-" * 96)
    for name, rows in data.items():
        b = min(rows, key=lambda z: z["val_loss"])
        b5 = max(rows, key=lambda z: z["top5"])
        last2 = rows[-2:]
        still = "是" if len(last2) == 2 and last2[-1]["val_loss"] < last2[0]["val_loss"] else "否"
        print(f"{LABELS.get(name,name):<26}{rows[-1].get('params',0):>11,}"
              f"{len(rows):>5}{rows[-1]['tokens']/1e6:>11.0f}M"
              f"{b['val_loss']:>9.4f}{b['tokens']/1e6:>8.0f}M"
              f"{b5['top5']*100:>8.2f}%{still:>11}")

    print()
    print("=" * 96)
    print("二、同 token 位置对照（val_loss / top5%）")
    marks = [100e6, 200e6, 300e6, 500e6, 800e6, 1200e6]
    hdr = f"{'token':>8}"
    for name in data:
        hdr += f"{LABELS.get(name,name):>22}"
    print(hdr)
    print("-" * 96)
    for m in marks:
        line = f"{m/1e6:>7.0f}M"
        for name, rows in data.items():
            z = at_token(rows, m)
            if z is None:
                line += f"{'-':>22}"
            else:
                line += f"{z['val_loss']:>10.4f}/{z['top5']*100:>6.2f}%   "
        print(line)

    print()
    print("=" * 96)
    print("三、注意")
    print("=" * 96)
    print("  1. 各配置的 cosine 调度按各自总步数展开，总步数不同 =>")
    print("     同 token 位置的学习率不同，绝对数值不可直接横比。")
    print("     严格比较应看「各自最优值」或统一总步数重跑。")
    print("  2. 验证集是最后 800 篇（全部科技类），含 10 篇与训练集重复。")
    print("  3. 语料仅 105.5M 字符，长训会反复多遍（c2 的 3B 预算 = 38.7 遍）。")


if __name__ == "__main__":
    main()
