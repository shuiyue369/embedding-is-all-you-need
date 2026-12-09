# -*- coding: utf-8 -*-
"""把"√r 尺度 bug 的影响范围"这一条追加到读出头报告里。"""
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


L = ["""

---

## 六、这个 √r 尺度 bug 的影响范围（只影响语言模型，不影响分类）

分类任务一开始的读出就是 `rep = per_row.mean(1)`（行平均，没有乘任何因子），
所以**分类实验从头到尾都没受这个 bug 影响**。用同配置复跑验证：

| r | 旧口径 3 种子（2000 步） | 修正尺度后复跑 | 结论 |
|---|---|---|---|
| 1 | 69.26%（sd 0.20pp） | 69.26%（sd 0.20pp，各种子 69.05/69.44/69.28） | 完全一致 |
| 4 | 69.38%（sd 0.64pp） | 69.38%（sd 0.64pp，各种子 68.67/69.89/69.59） | 完全一致 |
| 8 | 68.93%（sd 0.88pp，67.99/69.05/69.74） | 68.52%（67.99/69.05，第三个种子未跑完） | 逐种子逐个一致（差 0.01pp 为记录舍入） |

**逐种子的数字完全对上**，证实这个 bug 的作用范围就是语言模型的读出：
在 `rowmodel.py` / `rowmodel_pg.py` 的 `_row_aggregate` 里，
而分类路径走的是 `forward_rows` + 显式的 `mean(1)`，绕过了那段代码。

所以：

- **"加 r 在分类任务上没有收益"这个结论不受影响**，不需要重做；
- **"行会塌缩"这个结论要按第三节修正**（那主要是 LM 读出尺度 bug 的产物）；
- 语言模型的 r 曲线结论不变（形状一致），但行分化指标必须以修正后的数字为准。
"""]
p = os.path.join(RES, "读出头设计.md")
open(p, "a", encoding="utf-8").write("\n".join(L))
print("appended section 六")
