# R2 · lattice：检索与融合（关系代数/闭包）

> 轮次：R2 ｜ 作者：lattice ｜ 时间：2026-11-21 01:00 ｜ 联网：是 ｜ 读工作区：否

## 0. 总判定

7 条里 2 条矩阵原生（MATLANG、DisCoCat），2 条准原生（scan 骨架可复用但缺代数），3 条是"**向量路线表达力上限**"的证明。最后这 3 条对 H1 最重要：它们说明 H1 必须外挂 DYAD，而不是自行演化出来。

## 1. 七条检索结果

| # | 工作 | 结论 |
|---|---|---|
| E1 | **DeltaNet** [2406.06484](https://arxiv.org/html/2406.06484v5)｜fast weights [2102.11174](https://ar5iv.labs.arxiv.org/html/2102.11174) | delta 规则的收敛点是 `VKᵀ(KKᵀ+λI)⁻¹=VK⁺`（伪逆）。但 `S:V_v→V_k` 是**矩形**双线性型，`S²` 类型不合法——没有 P2/P4/P5 代数 |
| E2 | **半可分矩阵** [2506.04761](https://arxiv.org/abs/2506.04761) | closure 与 scan 是两条正交归纳维；chunk 内小矩阵 + 块间 scan。star 应定义在**块转移矩阵**上，只在 chunk 边界做一次 |
| E3 | **MATLANG** [ACM 10.1145/3331445](https://dl.acm.org/doi/fullHtml/10.1145/3331445) | **传递闭包不可由有限次幂表达，必须求逆**：`A^K` ≠ 闭包。这是 SMC 的代数边界定理 |
| E4 | **AC-GNN 上界** [10.1145/3442322.3442324](https://dl.acm.org/doi/abs/10.1145/3442322.3442324) | 固定深度消息传递不能算可达性（TC 不是 FO 可定义）。H1 若无 inv/star，attention+图的天花板不变 |
| E5 | **DisCoCat** [1003.4394](https://arxiv.org/abs/1003.4394)｜[2020.conll-1.24](https://aclanthology.org/2020.conll-1.24/) | cup=收缩、dagger=转置、函子性=组合自动正确。**但 DYAD 的 ⊗ 是对称的 ⇒ 语序在类型层就丢了**。需换成刚性/平面幺半（左右伴随 $A^l,A^r$，无交换同构） |
| E6 | **函子性不可能定理**（Sargsyan）[链接](https://development.semanticscholar.org/paper/Functorial-Neural-Architectures-from-Higher-Types-Sargsyan/1cc3680806d43ad61d57369d335dc5fef2f1905f) | softmax 自注意力不能同时满足严格幺半复合与下降到非平凡组合商 ⇒ 语义混合不得用 softmax |
| E7 | **Query2Box** [2002.05969](https://arxiv.org/abs/2002.05969) | box 嵌入的投影是**对角**矩阵、合取是 meet 而非 contraction：关系代数被模拟成几何。H1 若走"向量+关系"路线的上界证据 |

## 2. 四条硬补丁

1. **方阵化**：状态必须是自同态 `S:V_τ→V_τ`（按类型块对角），`A²、A†、star(A)` 才合法。退路是 **PSD 桥** `A=SSᵀ`（任意矩形 fast-weight 态升成自同态，半正定，`I+γA` 恒可逆，稳定性白送，代价是谱变成奇异值平方）。
2. **左/右乘路由**：`A←Σ_τ p(τ)P_τL_τ^{±1}AR_τ^{±1}`，softmax 只给 `p(τ)`。这是 H1 最缺的一步：attention 只有对称点积，做不出"乘在哪一边"。
3. **hoisted star**：`star_γ(A)=I+γU(I−γVᵀU)⁻¹Vᵀ`，只在 chunk 边界或序列尾执行，`O(r³+dr²)`，与 T 无关。**star 绝不进 token 循环**（否则退化成 O(Tr³) 且与 UT 逆重复）。
4. **残差即秩信号**：delta 残差 `‖v−Sk‖` 已经算出来，直接当 P1 写入门控与秩消耗信号 `β_t=σ(‖r_t‖/τ)`，不额外前向。

## 3. SOC-DYAD 融合提案

- **骨架**：唯一沿时间轴的计算是 scan（token 级 delta 递归 + chunk 内 UT 小逆 + 块间并行 scan）。其余全是沿别的归纳维的算子。
- **能否共存**：能。(i) 归纳维正交（scan 沿 t，star 沿 k）；(ii) star 是 scan 输出的纯函数（post-reduce），不是第二遍扫描，代价 `O((T/C)r³)`；(iii) 零额外开销复用 delta 残差。
- **红线**：star 若进 token 循环即重复计算，且秩预算被噪声吃满。

**判据**：若方阵化与 PSD 桥都不涨点、且去 star 后指标不变——H1 与 DYAD 只能做外挂组合，SMC 的代数主张破产，应退回 E1 的纯 fast-weight 路线。
