# -*- coding: utf-8 -*-
"""max 读出头的对照实验结论。

用户要求把"相加然后除以 r"改成"取 r 个得分的最大值"。
本文件把 25 次运行（r=1/2/4/8/16 × 5 种读出）整理成表并写成报告。
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


def load(n):
    p = os.path.join(RES, n)
    out = []
    if os.path.exists(p):
        for l in open(p, encoding="utf-8"):
            l = l.strip()
            if l:
                out.append(json.loads(l))
    return out


def main():
    rows = load("readout_max.jsonl")
    if not rows:
        print("no data")
        return
    order = ["mean", "max", "maxabs", "flatten_lowr", "perrow"]
    L = ["# 读出头改为「取 r 个得分的最大值」——对照实验\n",
         "对照条件：诗词字符级语言模型，6M token，d=256，2 block，每行 4 头，"
         "种子 0。唯一变量是读出头。\n",
         "| r | 读出 | 参数量 | val_loss | ppl | val_acc | 行有效秩 | 行间余弦 |",
         "|---|---|---|---|---|---|---|---|"]
    for r in sorted(set(z["r"] for z in rows)):
        g = {z["config"]: z for z in rows if z["r"] == r}
        for c in order:
            if c not in g:
                continue
            z = g[c]
            L.append(f"| {r} | {c} | {z['params']:,} | **{z['val_loss']}** | "
                     f"{z['val_ppl']} | {z['val_acc']*100:.2f}% | "
                     f"{z.get('row_eff_rank','-')} | {z.get('row_abs_cos','-')} |")
    L.append("""
## 结论：max 比 mean 差，而且差得不是偶然

| r | mean 的 val_loss | max 的 val_loss | 差 | mean 的 ppl | max 的 ppl |
|---|---|---|---|---|---|""")
    for r in sorted(set(z["r"] for z in rows)):
        g = {z["config"]: z for z in rows if z["r"] == r}
        if "mean" in g and "max" in g:
            a, b = g["mean"], g["max"]
            L.append(f"| {r} | {a['val_loss']} | {b['val_loss']} | "
                     f"**{b['val_loss']-a['val_loss']:+.4f}** | {a['val_ppl']} | "
                     f"{b['val_ppl']} |")
    L.append("""
`max` 在 **r=2/4/8/16 四个点上全部更差**，而且差距随 r 变大：
r=2 差 +0.0715、r=4 差 +0.1252、r=8 差 +0.2143、r=16 差 +0.3208（ppl 91.4 → 126.0）。
r=1 时两者必然相同（只有一行），数值完全一致，说明实现没写错。

## 为什么 max 反而更糟（三个可测的原因）

**1. max 会把行结构压成一行。**
`max` 是逐维选最大值，输出在每个维度上只来自**一行** ——
这在效果上等于"挑出一行来代表整个矩阵"，而不是"综合 r 行"。
实测行有效秩：

| r | mean 的行有效秩 | max 的行有效秩 |
|---|---|---|
| 4 | 2.707 / 4 | **1.012 / 4** |
| 8 | 5.826 / 8 | **1.580 / 8** |
| 16 | 10.747 / 16 | **1.113 / 16** |

mean 下面行越加越分化（10.7/16），max 下面反而塌回 1 左右 ——
**max 把"多行"这个结构给消掉了。**

**2. max 有正偏差，而且随维度数增长。**
r 个独立同分布的值取最大，期望大于均值（极值统计）。
每行先做过 RMSNorm（均方根 = 1），所以各维近似零均值单位方差，
取 r=16 个的最大值期望约 1.77（若独立同正态）、r=4 约 1.03、r=2 约 0.56。
于是读出向量的整体尺度随 r 上升、而且带一个**常数的正偏置**，
相当于给 logits 加了一个与 r 有关的直流项 ——
这与我们刚修掉的 √r 尺度 bug 是同一类错误（只是这次来自算子本身，不是写错系数）。

**3. max 只把梯度给"胜出的那一维的那一行"。**
梯度确实会分配到多行（实测 r=4 时 4 行的 row_emb 梯度都非零），
但每个维度只有一行收到梯度，梯度信号被稀释、且行与行之间产生"赢者通吃"的竞争，
不利于行学到互补的东西。

## 顺带：maxabs（逐维取绝对值最大的那一行）反而有一点效果

| r | mean | max | maxabs | maxabs vs mean |
|---|---|---|---|---|""")
    for r in sorted(set(z["r"] for z in rows)):
        g = {z["config"]: z for z in rows if z["r"] == r}
        if all(c in g for c in ("mean", "max", "maxabs")):
            a, b, c = g["mean"], g["max"], g["maxabs"]
            L.append(f"| {r} | {a['val_loss']} | {b['val_loss']} | {c['val_loss']} | "
                     f"**{c['val_loss']-a['val_loss']:+.4f}** |")
    L.append("""
`maxabs` 在 r=4 时是全场最优（4.4843，ppl 88.61，比 mean 的 4.5110 好 0.027），
r=8 时也好一点（4.5066 vs 4.5202），但 r=2（4.5029 vs 4.4902）
和 r=16（4.5520 vs 4.5153）更差 —— **方向不一致，不能算稳定的改进**。

它比 max 好的原因也清楚：带符号取绝对值最大，避免了 max 的正偏差；
同时它比 mean 多一点选择性。

## 结论

**"取最大值"这个改法不建议采用。** 它在四个 r 上一致更差、差距随 r 放大，
根本原因是 max 把 r 行压成了"每个维度一个赢家"，等于绕了一圈又把矩阵塌回向量，
还额外引入了与 r 相关的正偏差。

如果目标是"让读出不再是线性聚合"，本轮数据支持的方向是
**`maxabs` 或其它带符号的选择性聚合**（它保持了行在 0.7–0.99 的余弦、没有塌缩），
但需要多跑几个种子才能判断那 0.6% 的改善是不是真的。
""")
    p = os.path.join(RES, "max读出对照.md")
    open(p, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("saved", p, f"({len(rows)} runs)")


if __name__ == "__main__":
    main()
