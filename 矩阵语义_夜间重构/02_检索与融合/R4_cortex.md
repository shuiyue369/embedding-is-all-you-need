# R4 · cortex：把绑定/精度插件装到 H5 上

> 轮次：R4 ｜ 作者：cortex ｜ 时间：2026-11-21 01:50 ｜ 联网：否（基于既有知识）

## 1. 映射：一半成立，两处必须改

**$Y=\Lambda$ 成立，且比 GRAM 更正确。** Sp 作用给出
$$\mathrm{Im}\,Z'=(CZ+D)^{-\top}Y\,\overline{(CZ+D)}^{-1}$$
——$Y$ 按**合同**变换，这正是精度/协方差应遵循的变换律；GRAM 里 $\Lambda$ 只是"摆在那里"，没有变换律。rank-1 写 $Y\leftarrow Y+vv^\top$ 就是 Sp 的**平移**子群（$B=vv^\top$ 实对称），复合仍等于 scan。更妙：$Z\mapsto -Z^{-1}$ 也在 $Sp(2r,\mathbb{R})$ 内（$\left(\begin{smallmatrix}0&-I\\ I&0\end{smallmatrix}\right)$），$X=0$ 时 $Y\mapsto Y^{-1}$——**平移 + 反演 = 累积 + Sherman–Morrison 下降**，正是 GRAM 的 Kalman 回路；精度-协方差对偶就是 Siegel 空间的自同构。这是 H5 相对 GRAM 实质升级。

**漏一：$\det Y$ 只能是相对量。**
$$\log\det\mathrm{Im}(MZ)=\log\det Y-\log\det|CZ+D|^2$$
是 **Kähler 势的余边界**。绝对"累积证据"不规范，只有沿轨迹的差分有意义。要"承诺体积"就用尺度不变形状泛函 $\det Y/\mathrm{tr}^rY$，否则它是势，不是证据。

**漏二：$X=$ 内容不成立。** $Z\in\mathfrak{S}_r$ 强制 $X$ 对称、满秩，丢掉 $W$ 的**行/列不对称**（谁 vs 什么）与右 $O(d)$ 规范。修法：$W$ **不进 $Z$**，作伴随截面，只随槽轴合同变形。读出必须把 $\Lambda\odot WW^\top$ 换成**双线性** $G_Y=WYW^\top$：Hadamard 在 $Sp$ 下不协变（逐点门 vs 缩并），双线性才协变；而且要验 $W$ 的共变律恰好使 $G_Y$ 不变——这是实现第一天就该跑的等式。$G_Y$ 保留槽序、非置换不变，正好补 R3a 的规范破缺。

**根本漏：$Y$ 没有内容轴。** 它能说"这几个槽绑得紧"，不能说"绑的是哪个内容"。$\mathrm{rank}Y\le r$，第 $r+1$ 个绑定起 $\det$ 涨、秩不涨。所以 $Y$ 是**证据总量计**，不是**实体计数器**。

## 2. CLEFT-BIND 合成任务

词表 $\{E_i\}_{i\le r},\{A_j\},\text{SWAP},\text{NOT},\text{CLEFT}$。序列示例：

```
BIND E1 A3 · BIND E2 A3 · OVER E1 A7 · NOT E2 A3 · SWAP E1 E2 · CLEFT WHICH E HAS A7 → ?
```

**2×2 因子设计**：$k\in\{2,4,8\}$ × 覆盖次数 $w\in\{0,2,8\}$，正交化——把 $k$ 与 $\det Y$ 解相关，这是全实验的支点。关键干扰项：两个实体**同属性**（`E1 A3, E2 A3`），此时只有槽帧能区分。

四头标签：答案 token；基数头 $\hat k$；**精度头** $\hat c_i$（真值：未改=1，改过=0.5，被否定=0）；矛盾头（奇数次否定）。

评分：答案准确率、$|\hat k-k|$、精度头 AUROC、矛盾头 F1、**换名协变测试**（全局 $E_i\leftrightarrow E_j$，答案须跟着换；不换=用位置而非绑定）。

## 3. 可测量与"装饰"判据

观测量：$p_i=\lambda_i/\mathrm{tr}Y$，$H=-\sum p\log p$，$\mathrm{erank}=e^H$，$\kappa=\lambda_{\max}/\lambda_{\min}$。

必须成立：
- $\rho_S(\mathrm{erank},k)>0.7$；
- $\rho_S(\log\det Y,\sum c_i)>0.7$；
- **控制 $w$ 后**偏相关 $\rho(\mathrm{erank},k)>0.5$；
- $\kappa$ 与 $k,w$ 均无关（$\kappa$ 只该是数值条件）。

**判"$Y$ 是装饰"，任一条即死**：
1. $\mathrm{erank}$ 跟 $w$ 跑、不跟 $k$ 跑（偏相关<0.3）；
2. 只改绑定顺序不改 $k$，$\mathrm{erank}$ 变动超过 $k$ 主效应（框架伪迹）；
3. 存在纯 $Gl(r)$ 共轭使 $\det Y$ 变而 loss 不变（规范泄漏）；
4. $k>r$ 外推区 $\mathrm{erank}$ 不再预测 $k$（是内插不是计数）。

## 4. 最小插件

不动 Sp，只加**协变截面** $W\in\mathbb{R}^{r\times d}$。快路径每 token 仍只做平移 $Y\leftarrow Y+vv^\top$（在 Sp 内）；**每 C 步**做慢步：$W\leftarrow W(I-\eta qq^\top)+\eta fq^\top$，可选 $Z\mapsto-Z^{-1}$ 作遗忘/归一（也在 Sp 内）。

不破 Möbius/scan 的理由：慢步是群元素（或其在当前规范下的协变截面），块间只有 $L/C$ 次串行，chunk 内仍用 WY 精确并行。唯一硬约束：慢步**必须用当前规范下的 $q$ 写出**，否则 $G_Y$ 不等变，scan 复合错误。

## 5. 杀死实验

CLEFT-BIND 因子网格上三档：H5-full / $Y\equiv I$ / $Y$ 冻结成 $\kappa I$（谱形状保留、内容抹掉）。**判死**：若 $Y\equiv I$ 在答案与基数头上掉点 <3%，**且** $\log\det Y$ 对模型自身错误的 AUROC ≤0.55，则"$Y$ 承载绑定与证据"不成立——它只是数值条件数。补刀：$k>r$ 外推时 $\mathrm{erank}$ 失效，则"计数器"叙事也死。
