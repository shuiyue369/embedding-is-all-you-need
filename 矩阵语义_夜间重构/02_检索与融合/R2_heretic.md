# R2 · heretic：检索与审判（红队）

> 轮次：R2 ｜ 作者：heretic ｜ 时间：2026-11-21 01:08 ｜ 联网：是 ｜ 读工作区：否

## A. 先回答"撞车"：这是廉价直觉，不是集体发现

"和乐=语义"已被公开占位，但**没有任何一组数字**：[Holonomy Transformer](https://zenodo.org/records/18247940)（Zenodo，2026-01，双版本）把 token 当纤维丛截面，用平行移动算注意力并加 holonomy 一致性损失；配套 [Lie-Holonomy Transformer 仓库](https://huggingface.co/LoganResearch/Adaptive-Repetition-Controller-ARC) 直接实现"闭环回不到 I 就罚"；另有单作者 [语义关系算子即联络](https://zenodo.org/records/22987454)（42 次浏览）。全部无同行评审、无基准、无语言模型规模。

唯一**有数字**的一篇：[Grassmann 流无注意力语言模型，13–18M 参数，Wikitext-2 困惑度比同规模 Transformer 差 10–15%](https://arxiv.org/abs/2512.19428)。全队目前唯一的实测证据表明：纯流形语言模型**比 Transformer 差**。

## B. 七条审判

1. **[Attention Is Not What You Need (2512.19428)](https://arxiv.org/abs/2512.19428)**：Plücker 坐标把 token 对编码成 Gr(2,d) 的二维子空间，局部窗口门控融合。**伪矩阵原生**：状态始终是向量 h_t，Grassmannian 只是中间特征，随后被门控混合塞回欧氏空间（P2/P5 全缺）。它的 10–15% 差距就是本路线的**天花板签名**。
2. **[The Illusion of State in SSMs (2404.08819)](https://arxiv.org/abs/2404.08819)**：SSM ⊆ TC⁰，无法做 S₅ 置换复合。H1 的 $H_t=A(x_t)H_{t-1}+B(x_t)$ 对 H 线性，而并行扫描恰好依赖这个线性性——**非交换语序在这条信息流里计算上不产生效果**。补丁：每 k 步插入非线性回缩（极分解），用 $O(L/k)$ 块扫描换 $O(\log L)$ 精确扫描。
3. **[Gated DeltaNet (2412.06464)](https://arxiv.org/abs/2412.06464)**：矩阵状态 + Householder 转移 + WY chunkwise，ICLR 2025，已带检索/长上下文基准。H1 的"exp(so(d)) + chunked scan + operator attention"逐项对应 expRNN、WY、线性注意力；**唯一新意只剩极分解回缩与 O(r) 商**。
4. **Holonomy Transformer**（Zenodo 18247585 / 22987454）：闭环平行移动=意义一致性。**公式级致命补丁**：$L=\sum_{\text{cycles}}\lVert\Pi_e g_e-I\rVert^2$ 的全局极小是 $g_e\equiv I$（常量联络：代价为零、意义为零）。必须做**对比单值群损失**：对改写环最小化、对同长度非改写环最大化（或除以随机行走基线），环基取 Betti-1 生成元。
5. **[Sheaf NN (2012.06333)](https://arxiv.org/abs/2012.06333)｜[Neural Sheaf Diffusion (2206.00606)](https://arxiv.org/abs/2206.00606)**：每边一个任意限制映射，容许纤维维数逐节点不同，天然处理异质性与过平滑。BRAID 的乘积扫描只是 sheaf 调和延拓的 path-ordered 版本；**BRAID 相对 sheaf 没有新增数学，只有方向性**。
6. **[Vector Diffusion Maps (1102.0075)](https://ar5iv.labs.arxiv.org/html/1102.0075)**：O(d) 平行移动定义规范不变距离（VDM），连接 Laplacian 的谱。但 VDM 的图是**对称**的，对称能量对序列反转不变——天然分不清"猫咬狗"和"狗咬猫"。非正规算子应改用伪谱判据 $\lVert(zI-L_g)^{-1}\rVert$，特征值不是可靠不变量。
7. **[Quantum-like LM (AAAI 2019)](https://aaai.org/papers/11979-end-to-end-quantum-like-language-models-with-application-to-question-answering/)**：句子=密度矩阵，编码语义子空间的混合，比纯态标架更一般（标架只对应 $P=H^\top H$，秩恰为 r）。补丁：状态 $\rho\succeq0$、$\mathrm{Tr}\rho=1$、$\mathrm{rank}\rho\le r$；输运 $\rho\mapsto G\rho G^\top$（允许降秩）；读出用 **POVM**：$p(w)=\mathrm{Tr}(\Pi_w\rho)$，$\Pi_w\succeq0,\sum\Pi_w=I$。反例：$\rho$ 的可分/纠缠判别 NP-hard，训练极易秩塌缩。

## C. 融合提案：SHEAF-BRAID（杀掉 H1 与 H3，留 H2 的综合征）

把 prompt 建成**有向**路径图，边 $t\to s$ 的输运 $g_{ts}=\exp(s_{ts}A_{w_t})$，$s_{ts}=-s_{st}$（有符号强度，P5 的显式形式）。状态是**平衡标架**而非逐 token 推算：

$$X=\arg\min \lVert X\rVert_F^2 \quad \text{s.t.}\quad (L_g+\lambda I)X=b,\quad L_g=\sum_{ts}w_{ts}(I-g_{ts})^\top(I-g_{ts})$$

POVM 读出：$\rho=XX^\top/\mathrm{Tr}(XX^\top)$，$p(w)=\mathrm{Tr}(\Pi_w\rho)$。**综合征 = 残差** $r=b-(L_g+\lambda I)X$，作为精度通道回馈。伪谱正则 $\sum_z\lVert(zI-L_g)^{-1}\rVert$ 替代"秩轨迹"。

**为什么杀掉两个候选**：H1 没有逐 token 递推/scan/operator attention，复杂度类问题消失；H3 的秩是整数不连续函数，"秩轨迹"无法承载梯度，且秩缺陷处广义谱**病态定义**（奇异铅笔 → Kronecker 形、无穷特征值，扰动下 generically 崩坏），非正规矩阵的正确不变量是伪谱。风险：有向→非正规→瞬态增长，需 λ 阻尼 + 谱归一化。

## D. 一个能同时杀死它和 BRAID 的实验

**反转判别 + 长度外推**：构造 $f$ 在反转下改变符号（如"第 k 个实体的属性"），训练 ≤32，测试 128/512。诊断量：(i) BRAID 的 $\lVert[A_u,A_v]\rVert$——若趋 0，它学到的只是交换模型，反转任务必 50%；(ii) SHEAF-BRAID 的 $g_{ts}g_{st}$ 与 $I$ 的距离——若≈0，能量对反转不敏感，同样必 50%。

**判据**：两者在长度 128 上都 <70%，一起死；若 BRAID 过而 SHEAF 不过，则"顺序必须靠非交换乘积，不能靠能量极小"，提案被自己的实验杀掉——恰好验证 BRAID 的核心命题。
