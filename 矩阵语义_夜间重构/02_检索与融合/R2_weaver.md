# R2 · weaver：检索与融合（H2 解码/容量）

> 轮次：R2 ｜ 作者：weaver ｜ 时间：2026-11-21 01:04 ｜ 联网：是 ｜ 读工作区：否
> 标 ⚠ 者为本轮未核验全文或证据较弱。

## 1. 八条检索结果

| # | 工作 | 结论 |
|---|---|---|
| 1 | **Learning from the Syndrome** [1810.10902](https://arxiv.org/abs/1810.10902) | 软综合征损失 + 多层 multi-loss 已有先例。**头号反例（原文自承）**：综合征损失可能降低 FER 却升高 BER——模型学会输出"合法但内容错"的码字，映射到 LM 就是**加剧幻觉** |
| 2 | **Unrolled denoising provably learns optimal Bayesian inference**（NeurIPS 2024）[PDF](https://proceedings.neurips.cc/paper_files/paper/2024/file/f40b522ef32bbc050d37a2a1ab7ffc2b-Paper-Conference.pdf) | 展开的 AMP 网络逐层训练收敛到 Bayes-AMP，state evolution 可精确预测每层误差："深度=解码迭代"的最强外部背书。补丁：`β_ℓ∝1/τ̂_ℓ²` 自校准 |
| 3 | **ECCT** [2203.14966](https://arxiv.org/abs/2203.14966) | 把 H 矩阵当 attention 的代数掩码。矩阵作掩码，不作状态。可替代 LSH：只在码图 2 跳邻域算耦合。风险：error floor |
| 4 | **Lexico**（OpenReview）[PDF](https://openreview.net/attachment?id=Yh9vxlxnjA&name=pdf) | OMP 在 KV 压缩中已工程化：先投影后耦合，`H_ij=Z_iᵀ(DWDᵀ)Z_j`，耦合从 `O(r²d)` 降到 `O(r²)` |
| 5 | **稀疏码不可辨识** [OpenReview](https://openreview.net/pdf?id=JiyytGKbA9) | SAE 编码器与 OMP 给出不同但重建等价的支撑；**分解不唯一 ⇒ Bind=uvᵀ 只在商空间有意义**。硬计算：v1 的 `m=2048,d=1024,r=64` 违反 Welch–Tropp（`1/μ≈45<64`），码字不唯一 |
| 6 | **QINCo** [2401.14732](https://arxiv.org/abs/2401.14732) | 积量化把码本分解为笛卡尔积：r 槽 × 256，`2^{8r}` 码字，r 个独立 argmin，精确、无需相干条件、可并行；残差级联 = 变码率 |
| 7 | **MDL**（Grünwald 教程）[ar5iv](https://ar5iv.labs.arxiv.org/html/math/0406077) | 率失真即 ρ 与综合征：`L=D+βR`，`R=Σr_ℓ` 可数；扫 β 得一条 RD 曲线、一个模型多个率 |
| 8 | **Semantic entropy**（Nature 630, 2024）[DOI](https://doi.org/10.1038/s41586-024-07421-0) ⚠ | 幻觉检测的现任基线（多次采样 + 语义聚类熵）。CODA 的优势是单次前向；必须打败它 |

## 2. 四条硬结论

1. **综合征损失会作弊**：模型可以靠改投影把 syndrome 清零，而不改内容。必须对投影 Π 取 stop-gradient，让 syndrome 只能靠**改码本**下降。这是本夜最重要的"防作弊定价"。
2. **码本违反 Welch–Tropp**：v1 的 `m=2048,r=64` 落在可辨识性保证之外。修正：槽位积量化（r×256）或 `m=d+1` 紧框架（`(2r−1)μ=0.124≪1`）。
3. **深度=解码有严格背书但有边界**：state evolution 只在 n→∞、iid 高斯下成立；语言两者皆非。若实测 syndrome 轨迹不单调、与 SE 定性不符，则退化为隐喻。
4. **RD 叙事要真**：软量化后"率"不再是真码率，必须以实测码字熵为准，否则 RD 是假的。

## 3. CODA v2 融合提案

一句话：**GRAM 是校验矩阵，GᵀG 是信道矩阵**——"装配"即"写约束"，"Gram"即"算信道"。

1. **码本**：槽位积量化（r 槽 × 256）或 `m=d+1` 紧框架；把"语义=码字"变成可辨识的陈述。
2. **装配矩阵**：`G∈R^{(Nr)×d}` 按码图 2 跳邻域稀疏堆叠，块 `(i,j)` 即主角度耦合 `H_ij=G_iG_jᵀ`。注水不是注意力，而是**预算 ρ_ℓ 下对 Gram 谱的收缩算子**：`p_k=(1/ν−σ_n²/σ_k²)_+`，`Σtr P≤ρ_ℓ`。P3 与 P4 在此耦合：**收缩的是谱，预算的是秩**。
3. **综合征**：`E^{(ℓ)}=(I−Π_{Φ^{(ℓ)}})G^{(ℓ)}` = 尚未被约束的方向（P5 的核）。`L=CE+Σβ_ℓ‖E^{(ℓ)}‖²_F`，β_ℓ 由 `τ̂_ℓ²` 自校准。
4. **纠错**：每层新增约束与已有行空间近共线即剪除；Π 上 stop-gradient。
5. **一行**：`Φ^{ℓ+1}=Π_code(Φ^ℓ+λ_ℓ W_{ρ_ℓ}(G^ℓ)Φ^ℓ)`。

## 4. 杀死实验："可辨识 × 因果"四臂对照

同参同数据：A=v1 码本（违反 Welch）｜B=修正码本｜C=B 去综合征损失｜D=B 后接"强投影到合法码字"的作弊通道。

预言 B>A（可辨识性有用）、B>C（综合征是信号不是正则）、D≪B（不被捷径利用）。**判死**：A≈B 则码本理论空谈；B≈C 则综合征无新意；D≈B 则综合征在 LM 上必被捷径利用，H2 的纠错半边必须砍掉。三臂任一失守，H2 不成立。
