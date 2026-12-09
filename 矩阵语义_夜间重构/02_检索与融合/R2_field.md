# R2 · field：检索与融合（H1 骨架）

> 轮次：R2 ｜ 作者：field ｜ 时间：2026-11-21 00:52 ｜ 联网：是 ｜ 读工作区：否

## 0. 头条结论（改变 H1 设计）

**矩阵乘法的结合律解决的是并行化，不是真复合。** 只有当转移算子与运行状态无关（"淬火"）时，fold 才是同态、才能 scan；一旦联络自源（依赖 $S_{t-1}$），scan 立刻失效。因此 T1 不是二选一，而是**双时间尺度**：可扫描的淬火通道 + 只在 chunk 内作用的状态依赖修正。field 据此**否决了自己 R1 的"联络自源"写法**。

## 1. 检索结果（7 条）

| # | 工作 | 主张 | SMC 判定 | 融合点 |
|---|---|---|---|---|
| 1 | **Prefix-Scannable Models** [arXiv:2506.10918](https://arxiv.org/abs/2506.10918) | 把"并行训练 + O(1) 推理"刻画为"状态更新可由带自定义结合算子的并行前缀扫描计算"，放宽到非结合算子，统一 Mamba/GLA/Mamba2/mLSTM | P2（骨架，非代数） | H1 外层骨架 |
| 2 | **DeltaNet** [2406.06484](https://arxiv.org/abs/2406.06484)、**Gated DeltaNet** [2412.06464](https://arxiv.org/abs/2412.06464)、**RWKV-7** [2503.14456](https://arxiv.org/abs/2503.14456) | delta 规则 $S_t=S_{t-1}(I-\beta kk^\top)+\beta vk^\top$，WY 表示 chunkwise 训练，1.3B 超 Mamba/GLA；RWKV-7 也是矩阵状态 + 广义 delta | **P2 工业级实现，不能声称原创** | H1 chunk 内核 |
| 3 | **Mamba-2 / SSD** [2405.21060](https://arxiv.org/abs/2405.21060)、[S4 2110.13985](https://arxiv.org/abs/2110.13985) | SSM 与结构化掩码注意力对偶，DPLR 转移，半可分掩码 | P2 + P5 | 硬件布局 |
| 4 | **固定状态的理论天花板** [2404.08819](https://arxiv.org/abs/2404.08819) | 固定维隐状态无法做状态追踪（$S_5$ 置换复合），除非状态随长度增长——"状态是幻觉" | 秩预算的硬约束 | H1 失效边界 |
| 5 | **格点规范等变网络** [2012.12901](https://arxiv.org/abs/2012.12901)、[2212.00832](https://arxiv.org/abs/2212.00832) | 平行移动链接变量 + Wilson 圈不变特征 + 规范协变层，可证 | P2 + P3 | 传输层与不变读出 |
| 6 | **可逆积分器** [2102.04668](https://arxiv.org/abs/2102.04668)、[1909.13334](https://arxiv.org/abs/1909.13334) | 可逆格式仅条件 A-稳定；Cayley 变换对实谱精确保范且 A-稳定 | P4 | 可逆推理 |
| 7 | **边缘混沌** [1606.05340](https://arxiv.org/abs/1606.05340)、[1611.01232](https://arxiv.org/abs/1611.01232)；亚临界反例 [2604.11890](https://arxiv.org/abs/2604.11890) | 临界初始化兼具可训练性与表达力；但有 2026 预印本称无归一化 Transformer 最优区是亚临界 | P4（分析工具） | 初始化/谱放置 |

## 2. 三条最值钱的补丁

1. **Householder 归一化**：$I-\beta_tk_tk_t^\top$ 当且仅当 $\beta_t\lVert k_t\rVert^2=2$ 时是正交反射。DeltaNet 差这一个归一化；改成 $\beta_t\to2\beta_t/\lVert k_t\rVert^2$ 即得**紧群递推**，WY 表示原样适用，零算法代价把"收缩半群"升级为"群"（谱在单位圆上：不衰减、可振荡、可复现）。再叠门控得阻尼旋转，特征值 $\alpha_te^{i\theta}$。
2. **Mamba-2 的对角 $D_t$ → 块对角 $3\times3$ 旋转块**：保住半可分结构与对角效率，同时引入三波混频所需的最小非阿贝尔单元，把"$r=3$ 相边界"落到 kernel 层。
3. **紧扇区 + 双曲扇区**：固定维状态逃不掉 [2404.08819] 的天花板；拆成 $A_t=\mathrm{diag}(U_{\text{compact}},e^{\pm\gamma})$，小维双曲通道当计数器/栈，其余保酉振荡。

## 3. 生态位判决（残酷但重要）

"矩阵状态 + 非交换前缀积 + chunkwise/WY 训练"这一格**已被 DeltaNet / Gated DeltaNet / RWKV-7 / Mamba-2 占满**，H1 若只主张这些等于重造轮子。仍空着的是三件更窄的东西：
1. **紧群（保范/振荡）转移**——全行业收敛到收缩与衰减，没人系统做"酉/阻尼旋转"的 delta 规则；
2. **状态依赖算子的 chunk 内修正**（真正超出同态 fold 的那部分复合）；
3. **谱/秩预算作为一等资源 + 规范协变读出**。

## 4. H1 融合提案

**骨架**：$S_t=A_tS_{t-1}+b_tk_t^\top$，复合律 $(A_2,b_2)\circ(A_1,b_1)=(A_2A_1,\;A_2b_1+b_2)$，位置轴 $O(n)$ 工作 / $O(\log n)$ 深度。三条时间尺度：

- **快·可扫描**：$A_t=\alpha_tP_tR_tP_t^\dagger\in U(d)$，$P_t$ 由 token 谱基给出（$O(r^3)$），$R_t=e^{i\theta_t}$；chunk 内 WY，chunk 间只乘 $O(1)$ 个矩阵。保范 ⇒ 长程不衰减、bf16 不溢出。
- **慢·chunk 内**：自源联络 $[\rho_i,\rho_{i+1}]$ 只在 $C=64$ 内做两次不动点迭代，作为 $A_t$ 的低秩右乘修正，端点吸收；跨 chunk 仍是同态 fold，scan 不破。
- **谱整形·每 chunk 一次**：$S\leftarrow U\,\mathrm{soft}(\Sigma;\lambda)V^\top$，谱约束回 $[1-\epsilon,1+\epsilon]$，秩预算 $\rho$ 变显式资源，$O(d^3/C)$ 摊销。

读出：$\rho=SS^\dagger$，$\text{logits}=\mathrm{tr}(E_w\rho)+\sum_k c_k\mathrm{tr}\rho^k$（规范不变基）。

**杀死实验**：同一份 WY/chunk 代码，只改 $\beta_t$ 归一化，三档等参等 FLOP：D1 正交（$\beta\lVert k\rVert^2=2$）、D2 收缩（≈现 DeltaNet）、D3 全矩阵 $P_tR_tP_t^\dagger$。任务：嵌套群元素复合，测误差–复合深度曲线 $E(D)$。

**判死三条**：(i) 大 $D$ 处 D1 不胜 D2 ⇒ "群结构=可复用复合"为假；(ii) D3 相对 D2 无阈值式跃升 ⇒ 非对角酉传输只是加宽；(iii) 训练后 $\beta_t\lVert k_t\rVert^2\to0$ ⇒ 优化器自己投反对票。任一命中，H1 应撤回，退化为带门控的 DeltaNet 变体。
