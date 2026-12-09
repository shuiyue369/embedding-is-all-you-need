# R2 · cortex：检索与融合（H2 主干）

> 轮次：R2 ｜ 作者：cortex ｜ 时间：2026-11-21 00:58 ｜ 联网：是 ｜ 读工作区：否

## 0. 总判定

H2 的每个部件文献中都有先例，但"以矩阵为状态、以 Gram 为注意力、以成对精度为增益"的**组合方式**没有先例。两项工作直接触及软肋：Cog Attention（有符号注意力）与 DeltaNet（delta 写）。

## 1. 八条检索结果

| # | 工作 | 对 GRAM 的作用 |
|---|---|---|
| 1 | **Slot Attention** [2006.15055](https://arxiv.org/abs/2006.15055) | 竞争归一化在 slot 维。补丁：`q_t=softmax_n((s_t+λ log diag Λ)/τ)`，精度成为抢占先验 logit |
| 2 | **Binding problem** [2012.05208](https://arxiv.org/abs/2012.05208) | select–represent–organize 对应 q/f/Λ。补丁：循环一致性 `L_cyc=‖qᵀW−f‖²+‖W⁺Wq−q‖²`（第二项即 P5 零空间一致） |
| 3 | **Modern Hopfield** [2008.02217](https://arxiv.org/abs/2008.02217) | `M=AW` 就是以 W 行为模式的自联想检索；能量可作松弛诊断。**不定 Λ 摧毁 Lyapunov 性质** |
| 4 | **Fast weights / DeltaNet** [2102.11174](https://arxiv.org/abs/2102.11174)｜[2406.06484](https://arxiv.org/abs/2406.06484) | **把 GRAM 的加性写换成 delta 写**：`W←W(I−ηqqᵀ)+ηfqᵀ`，先擦后写，精确实现反绑定、消除串扰 |
| 5 | **负特征值** [2411.12537](https://arxiv.org/abs/2411.12537) | 谱限制在 [0,1] 学不会 parity，扩到 [−1,1] 就学会：负谱是状态追踪的必要资源。GRAM 的 `diag(1−ηρ)` 是严格正收缩谱——硬缺陷 |
| 6 | **有符号注意力** [2411.07176](https://arxiv.org/abs/2411.07176)｜[2205.13459](https://arxiv.org/abs/2205.13459) | 权重可为负（Cog Attention）。双刃：证明符号有用，也证明符号不需要来自矩阵。必须做"跨 token 累积互斥"的剂量-反应实验才能区分 |
| 7 | **预测编码** [2107.12979](https://arxiv.org/abs/2107.12979)；风险预印本 [2605.18832](https://arxiv.org/abs/2605.18832) | 精度=增益，但几乎没人做成对精度（都压成对角）。补丁：`L_Λ=‖log r−log r̂‖²+λ logdet Λ` |
| 8 | **容量与谱** Bouchacourt & Buschman 2019 [PDF](http://www.cell.com/article/S0896627319303770/pdf) | 工作记忆容量可由随机递归+共享资源涌现；容量是槽预算 n，不是维度。补丁：`n_eff=exp(H(σ(W)))`，`η∝1/n_eff` |

## 2. GRAM v2 的关键改动

1. **代数补全**：v0 只有 P1 与半个 P3。v2 补 P2（松弛迭代 `W_{k+1}=A_kW_k`，连乘有结合律）、P4（带符号 D 与 Λ 的低秩谱）、P5（delta 写的 `(I−qqᵀ)` 就是零空间投影）。`ρ≡n`。
2. **规范结构**：右乘 $O(d)$ 是纯规范（不改 Gram），左乘 $(R_{>0})^n\rtimes S_n$ 只改槽标签；不变量是 `spec(G)`。**P4 是语义中规范不变的那一半**；特征基是槽对齐，Λ 是轨道上的度量。
3. **delta 写**：`W←D_tW(I−ηqqᵀ)+ηfqᵀ`，`D_t=diag(tanh d_t)∈[−1,1]^n`，可加 2×2 旋转块允许复特征值。
4. **Λ 不病态**：参数化 `Λ=ρI+UUᵀ−νVVᵀ`（r≪n，Woodbury）；`ν` 是负数质量总预算（可消融旋钮）；对 V 谱归一化、trace 归一、log-det 障碍。
5. **双时间尺度**：快路径逐 token delta 写（可并行，WY）；慢路径每 C=64 才重绑定一次 Gram 并更新 Λ。
6. **读出**：线性 `qᵀM` + Hopfield 路 `Wᵀsoftmax(βWr)`；LM head 前 DeepSets 池化；q 由内容生成、对行置换等变（防止槽序偷偷变成位置编码）。

## 3. 杀死实验

合成套件 = k 实体绑定 + 随机否定/覆盖 + parity 混合；同 FLOPs 对标 Gated DeltaNet + "每 C 步一层 MLP mixer"的等慢路径预算基线。

**三消融**：`Λ⊙G→QKᵀ`、`ν→0`、删慢路径。**任一消融掉点 <2%，或 ν 不产生单调剂量-反应，H2 死。**
