# -*- coding: utf-8 -*-
"""把"多种子 + 加长训练"的结果追加进报告文件。"""
import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


def load(n):
    p = os.path.join(RES, n)
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def main():
    rows = load("cls_seeds.jsonl")
    p = os.path.join(RES, "追加实验_归一化_放缩_读出.md")
    txt = open(p, encoding="utf-8").read()
    txt = txt.split("\n## 六")[0]      # 去掉旧的第六节（如果有）

    g = rows
    n_test = g[0]["n_test"]
    se = math.sqrt(0.25 / n_test) * 100
    L = [f"\n## 六、多种子 + 加长训练：上一轮\"r=8 最好\"被推翻\n",
         f"任务 LCQMC 句对匹配，步骤从 600 加到 **2000**（训练 token 8.19M），"
         f"每个 r 跑 **3 个种子**。测试集 {n_test} 条，二项标准误 ±{se:.2f}pp。\n",
         "| r | 参数量 | 测试(末轮) 均值 | 该 r 的种子标准差 | 各种子 | 测试(选优) 均值 |",
         "|---|---|---|---|---|---|"]
    for r in sorted(set(z["r"] for z in g)):
        gg = sorted([z for z in g if z["r"] == r], key=lambda z: z["seed"])
        v = [z["test_acc_last"] * 100 for z in gg]
        vb = [z["test_acc_best"] * 100 for z in gg]
        m = sum(v) / len(v)
        sd = (sum((x - m) ** 2 for x in v) / max(1, len(v) - 1)) ** 0.5
        L.append(f"| {r} | {gg[0]['params']:,} | **{m:.2f}%** | {sd:.2f}pp | "
                 f"{[round(x,2) for x in v]} | {sum(vb)/len(vb):.2f}% |")
    base = [z["test_acc_last"] * 100 for z in g if z["r"] == 1]
    bm = sum(base) / len(base)
    L.append(f"\n相对 r=1（均值 {bm:.2f}%）的差：\n")
    for r in sorted(set(z["r"] for z in g)):
        if r == 1:
            continue
        v = [z["test_acc_last"] * 100 for z in g if z["r"] == r]
        m = sum(v) / len(v)
        sd = (sum((x - m) ** 2 for x in v) / max(1, len(v) - 1)) ** 0.5
        L.append(f"- r={r}：**{m - bm:+.2f}pp**（该 r 的种子标准差 {sd:.2f}pp，"
                 f"测试集二项标准误 ±{se:.2f}pp）")
    L.append("""
**这一组数据的结论（三条）：**

1. **上一轮"r=8 在 LCQMC 上最好（0.7142）"是噪声。** 那一轮只跑了 600 步、单种子；
   这次同配置换成 3 个种子、2000 步之后，r=8 的均值是 **68.93%**，
   反而是三个 r 里**最低**的（各种子 67.99 / 69.05 / 69.74，跨度 1.75pp）。
2. **r 之间没有可分辨的差异。** r=4 比 r=1 高 0.13pp、r=8 比 r=1 低 0.33pp，
   两者都远小于测试集二项标准误（±1.38pp），也小于种子本身带来的波动。
3. **r 越大，运行之间的波动越大。** r=1 的种子标准差 0.20pp，
   r=4 是 0.64pp，r=8 是 0.88pp（4.4 倍）。也就是说加行不但没带来准确率，
   还把结果变得更不稳。
4. 加长训练（600→2000 步）没有改变结论：600 步时 r=1/4/8 是
   0.6913 / 0.7035 / 0.7142，2000 步时变成 0.6926 / 0.6938 / 0.6893 ——
   差异全部在噪声里，最优 r 从"名义 8"变成"名义 4"，等于没定下来。

**同时也说明逐行各自的准确率不能当"行分化"的证据**：
r=8 时 8 行各自的测试准确率从 0.50 到 0.70 散布，看起来很像"行各有分工"，
但整体准确率并不比 r=1 好 —— 那些散布只是"每行单独用都比较差"的不同程度而已。
""")
    open(p, "w", encoding="utf-8").write(txt + "\n".join(L) + "\n")
    print("appended section 六 to", p)


if __name__ == "__main__":
    main()
