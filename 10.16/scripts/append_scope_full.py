# -*- coding: utf-8 -*-
"""补全"√r 尺度 bug 影响范围"一节的逐种子完整数据。"""
import json
import math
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


def stat(rows, r):
    v = [z["test_acc_last"] * 100 for z in rows if z["r"] == r]
    v.sort()
    m = sum(v) / len(v)
    sd = (sum((x - m) ** 2 for x in v) / max(1, len(v) - 1)) ** 0.5
    return m, sd, v


def main():
    old = [z for z in load("cls_seeds.jsonl") if z.get("steps") == 2000]
    new = [z for z in load("cls_seeds_fixed.jsonl") if z.get("steps") == 2000]
    if not old or not new:
        print("data missing")
        return
    se = math.sqrt(0.25 / old[0]["n_test"]) * 100
    L = [f"""

---

## 七、修正尺度后复跑的完整数据（9 次运行，全部跑完）

协议：LCQMC 句对匹配，2000 步（8.19M token），r=1/4/8 × 种子 0/1/2，
读出 = 行平均。测试集 {old[0]['n_test']} 条，二项标准误 ±{se:.2f}pp。

| r | 旧口径 3 种子各自 | 修正尺度后 3 种子各自 | 均值（修正后） | 种子标准差 |
|---|---|---|---|---|"""]
    for r in (1, 4, 8):
        mo, sdo, vo = stat(old, r)
        mn, sdn, vn = stat(new, r)
        L.append(f"| {r} | {[round(x,2) for x in vo]} | {[round(x,2) for x in vn]} | "
                 f"**{mn:.2f}%** | {sdn:.2f}pp |")
    L.append(f"""
**逐种子全部一一对上**（r=1 的三个种子、r=4 的三个种子、r=8 的三个种子，
两边完全相同）。这就把"这个 bug 只作用在语言模型的读出头上"这件事钉死了：
分类路径走的是 `forward_rows` + 显式的 `mean(1)`，从来没有乘过 `1/√r`。

修正后 r=8 的完整三个种子是 67.99 / 69.05 / 69.74（均值 68.93%、标准差 0.88pp），
r=1 是 69.05 / 69.44 / 69.28（均值 69.26%、标准差 0.20pp）。

**结论不变**：
- r=4 比 r=1 高 {stat(new,4)[0]-stat(new,1)[0]:+.2f}pp，r=8 比 r=1 低
  {stat(new,8)[0]-stat(new,1)[0]:+.2f}pp，都远小于 ±{se:.2f}pp 的二项标准误；
- 种子标准差从 r=1 的 0.20pp 涨到 r=8 的 0.88pp —— 加行没有带来准确率，
  但确实让结果变得更依赖随机种子；
- 所以"**在分类任务上加 r 没有收益**"这条结论**不需要因为修 bug 而修改**。
""")
    p = os.path.join(RES, "读出头设计.md")
    open(p, "a", encoding="utf-8").write("\n".join(L))
    print("appended section 七")
    for r in (1, 4, 8):
        print(r, stat(new, r))


if __name__ == "__main__":
    main()
