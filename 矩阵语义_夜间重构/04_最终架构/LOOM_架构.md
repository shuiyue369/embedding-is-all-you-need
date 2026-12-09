# LOOM-1 · 语义织机

> 矩阵语义架构的最终重构提案 ｜ 2026-11-21 02:30 ｜ lead
> 一句话：**语义 = 可逆搬运 + 不可逆承诺。** 矩阵是唯一能同时承载这两种操作的对象；模型必须在两者之间显式路由。

---

## 0. 先给判决

- 原始 v0 **有矩阵的形状，没有矩阵的代数**：$r$ 行是共享权重的副本，$r^2$ 张注意力图高度相关后求平均，`Bp` 是逐通道线性混合，读出是凸组合。它没有乘法、没有谱、没有核、没有秩。
- 夜间五个候选（H1' SOC-scan、H2' AD-assembly、H3' TPF-pencil、H4 SHEAF-BRAID、H5 ORBIT）**全部被证伪或降级**。H5 的死亡证明尤其干净：齐次坐标下它是"同维线性 scan + 一次有理读出"，而且核心已被 Kalman Linear Attention（ICML 2026）占位。
- 但尸检留下了**四条纪律**和**十二块零件**。LOOM 不是新原语，是把这些零件按纪律装成的一台机器。

**LOOM 不主张新的通用函数类。** 它主张：在同一套矩阵运算下，把**可逆/不可逆**、**内容/精度**、**规范/不变量**三刀切开，能换来计算效率、长度外推、绑定能力与可解释性。每一条都可证伪。

---

## 1. 核心命题

一个 token 对语义状态的作用只有两种：

1. **可逆搬运（transport）**：旋转、反射、平行移动、换基。它保谱、保范数、可逆、可精确复合。负责**顺序、角色、关系方向**。
2. **不可逆承诺（commitment）**：秩-1 写入、擦除、谱截断、投影。它降秩、增熵、不可逆。负责**遗忘、决策、否定、绑定**。

v0 只有第 2 种（加法写入）且没有真正的第 1 种；Transformer 只有第 2 种（残差加法）加外挂位置编码。**LOOM 的全部结构，就是把这两种操作分开、显式化、并让它们互相制衡。**

第三个对象是**精度**：矩阵 $\Lambda\succ0$ 不是"又一个特征"，它是"这套绑定有多可信"的度量。它按合同变换，按秩-1 累积，按谱截断遗忘。精度让"注意力"从 softmax 的凸平均变成**带度量的最小二乘/卡尔曼更新**。

---

## 2. 状态：三个寄存器

语义宽度 $r$（建议 64–128），槽数 $n$（建议 16–32）。

| 寄存器 | 符号 | 形状 | 代数 | 角色 |
|---|---|---|---|---|
| **帧** | $R_t$ | $r\times r$，$R_t^\top R_t=I$ | 正交群 $O(r)$ | 顺序、角色、关系方向；可逆 |
| **精度** | $\Lambda_t$ | $r\times r$，$\Lambda_t\succ0$ | 正定锥 + 合同 | 证据、置信、度量；半可逆 |
| **信息** | $\eta_t$ | $r\times r$ | 矩阵 | 内容矩；与 $\Lambda$ 组成卡尔曼对 |
| **绑定** | $W_t$ | $n\times r$ | 矩阵 | 槽×内容；可擦写 |

$R_t$ 是"经线"，$\Lambda_t/\eta_t$ 是"纬线"，$W_t$ 是"梭"。读出是三者织出的"图案"。

---

## 3. 每 token 的更新

### 3.1 发射（emit）

$$k_t=W_k e_t,\quad v_t=W_v e_t,\quad f_t=W_f e_t,\quad q_t=W_q e_t,\quad u_t^{(i)}=\frac{W_u^{(i)}e_t}{\lVert W_u^{(i)}e_t\rVert}$$

$e_t$ 为词嵌入 + 位置（位置只用于发射，不进入状态代数）。$k_t,v_t,f_t\in\mathbb{R}^r$，$q_t\in\mathbb{R}^n$，$u_t^{(i)}\in\mathbb{R}^r$（$m$ 个反射向量，$m=2\text{–}4$）。

### 3.2 经线：帧的正交搬运（可逆）

$$H(u)=I-2uu^\top,\qquad R_t=\Big(\prod_{i=1}^{m}H(u_t^{(i)})\Big)R_{t-1}$$

- 每次反射是**精确对合**：$H^2=I$，$\det H=-1$，$H^\top H=I$。
- 反绑定 = 再作用同一反射一次；无需伪逆、无 NaN。
- $\det R_t=(-1)^{mt}$ 是**浮点下精确的整数不变量**（反射次数的奇偶）。
- 复合严格结合，可 chunked scan（WY 表示精确重构）。
- 不需要 LayerNorm：范数精确守恒。

**为什么不用一般 $U(r)$ 指数**：Cayley/exp 的数值误差会累积，且反向有 $1/(\sigma_i^2-\sigma_j^2)$ 的病态；Householder 是精确、稀疏、可逆、可 scan 的最小生成元。

### 3.3 纬线：精度的秩-1 累积（半可逆）

$$\Lambda_t=\gamma_t\Lambda_{t-1}+k_tk_t^\top,\qquad \eta_t=\gamma_t\eta_{t-1}+k_tv_t^\top$$

- $\gamma_t=\sigma(g_\gamma(e_t))\in(0,1]$：遗忘门。$\gamma=1$ 时只累积、不遗忘；$\gamma<1$ 时指数遗忘。
- $\Lambda_t\succ0$ 由构造保证（PSD 之和）。$\Lambda_t^{-1}$ 用 Cholesky/伍德伯里增量维护，$O(r^2)$。
- 这是**信息型卡尔曼滤波**：$\Lambda$ 是精度，$\eta$ 是信息向量；读出 $\Lambda^{-1}\eta$ 是后验均值。
- 与 KLA 的关系：KLA 已证明这条递推可以 chunked scan、十亿 token 训练。LOOM 的不同在于**后面两步**（帧与绑定）和**读出的双线性化**。

### 3.4 梭：绑定的 delta 写（不可逆）

$$W_t=W_{t-1}\big(I-\beta_tq_tq_t^\top\big)+\beta_t f_tq_t^\top$$

- 先擦后写：$q_t$ 是槽指针（$\lVert q_t\rVert=1$），$f_t$ 是填充。
- $\beta_t\in[0,1]$：写强度。$\beta=1$ 纯替换，$\beta=0$ 保持。
- 这是 DeltaNet 的 delta 规则；它精确实现反绑定（$Wq$ 被擦除），且与 $\Lambda$ 的秩-1 更新共享同一个"写"的几何。
- $W$ 的列是语义特征，行是槽；$W_t\Lambda_t^{-1}W_t^\top$ 是槽间精度加权 Gram。

### 3.5 承诺：周期性的谱截断（不可逆）

每 $C$ 个 token（建议 $C=64$）：

$$\Lambda\leftarrow U\,\mathrm{soft}(\sigma;\tau)\,U^\top,\qquad W\leftarrow W\,V_{:\rho}$$

- $\mathrm{soft}(\sigma;\tau)=\mathrm{sign}(\sigma)\max(|\sigma|-\tau,0)$：奇异值软阈值；小于 $\tau$ 的方向被真正丢弃。
- $\rho$ 是秩预算：$W$ 只保留前 $\rho$ 个右奇异方向（$\rho\le r$）。
- **熵产率**：$\Delta S_t=\log\det\Lambda_t-\log\det\Lambda_{t-1}-r\log\gamma_t$。它是"这一步做了多少不可逆承诺"的标量；训练时作为正则/门控信号，推理时作为"决策强度"读出。
- 这是 v0 完全没有的东西：v0 只有加法，没有删除；LOOM 的"遗忘"是一个显式的、可计量的操作。

### 3.6 路由

一个轻量门控 $c_t=\sigma(w_c^\top e_t)\in[0,1]$ 决定本 token 的"承诺率"：

$$\beta_t=c_t\,\sigma(\cdot),\qquad \tau_t=c_t\,\tau_0,\qquad \gamma_t=1-c_t\,(1-\gamma_0)$$

- $c_t\approx0$：几乎纯搬运（旋转、保谱、长程记忆）。
- $c_t\approx1$：几乎纯承诺（写入、擦除、遗忘）。
- 路由使模型可以在"记"与"改"之间连续调节；这是 LOOM 对"深度=层数"的替代：**深度是承诺的次数，不是堆叠的层数**。

---

## 4. 读出

### 4.1 精度度量下的槽注意力

$$a_t=\mathrm{softmax}\Big(\frac{W_t\Lambda_t^{-1}W_t^\top q_t}{\sqrt{r}}\Big)\in\Delta^{n-1},\qquad o_t=R_t\,\big(a_t^\top W_t\big)^\top\in\mathbb{R}^r$$

- $W_t\Lambda_t^{-1}W_t^\top$ 是**双线性**的槽间亲和：内容通过精度度量耦合。它不是 Hadamard $\Lambda\odot WW^\top$（后者不协变），而是合同协变的二次型。
- $R_t$ 把读出旋转回"当前帧"；没有 $R_t$，读出会被历史帧污染。
- $a_t$ 的熵是"槽歧义度"；$a_t$ 的谱是"参与绑定的槽数"。

### 4.2 不变量通道

$$z_t=\Big[\log\det\Lambda_t,\ \mathrm{tr}\Lambda_t,\ H_{\text{spec}}(\Lambda_t),\ \mathrm{tr}R_t,\ (-1)^{mt}\Big]$$

- $H_{\text{spec}}=-\sum_i p_i\log p_i$，$p_i=\lambda_i/\mathrm{tr}\Lambda$：精度谱熵，规范不变。
- $\mathrm{tr}R_t$：帧的旋转角之和（$O(r)$ 的迹类函数）。
- $(-1)^{mt}$：反射次数奇偶，精确整数。
- 这些量进入一个小的读出 MLP，与 $o_t$ 拼接后出 logits。

### 4.3 输出

$$\text{logits}_t=W_{\text{out}}\big[o_t;\ z_t\big]+b$$

$W_{\text{out}}$ 可与词嵌入绑定（需一个 $d\to r$ 的投影）。

**POVM 可选**（高-risk 高-reward）：若把输出改成 Born 型 $p(w)=\mathrm{tr}(\Pi_w\rho_t)$，$\rho_t$ 由 $(\Lambda_t,\eta_t)$ 组装，$\Pi_w=u_wu_w^\top$ 且 $U$ 为 Parseval 紧框架，则概率归一由构造保证、允许相消干涉。代价是 $O(Vr^2)$ 或相干态近似。建议作为 LOOM-2 的实验，不进主路径。

---

## 5. 损失

$$\mathcal{L}=\mathcal{L}_{\text{CE}}+\lambda_S\sum_t|\Delta S_t-\bar S|+\lambda_\Lambda\sum_t\big(\log\det\Lambda_t-r\log(\mathrm{tr}\Lambda_t/r)\big)^2+\lambda_R\lVert R_t^\top R_t-I\rVert_F^2$$

- $\mathcal{L}_{\text{CE}}$：next-token。
- **熵产正则**：把承诺率拉向一个目标 $\bar S$（课程：先高后低），防止模型要么全忘要么全记。这是"决策节奏"的旋钮。
- **精度形状正则**：防止 $\Lambda$ 塌成标量（各向同性）或爆条件数。用 $\log\det$ 与 $\log\mathrm{tr}$ 的差，尺度不变。
- **正交罚**：数值上每 100 步投影一次 $R\leftarrow\mathrm{polar}(R)$，罚项只作诊断。
- **可选**：KL 综合征（预测下一步 $\Lambda$ 与真实 $\Lambda$ 的 KL，stop-grad 在预测上）；对比单值群损失（释义对 $\lVert R_{\text{path}}-I\rVert$ 小，非释义对大）。

---

## 6. 前向伪代码

```python
# states
R = eye(r)                  # orthogonal frame
L = eye(r) * l0             # precision
E = zeros(r, r)             # information
W = zeros(n, r)             # binding slots

for t in range(T):
    e = emb[x[t]] + pos[t]
    k, v, f = Wk(e), Wv(e), Wf(e)
    q = normalize(Wq(e))    # slot pointer, ||q||=1
    u = [normalize(Wu_i(e)) for i in range(m)]
    c = sigmoid(wc @ e)

    # 1) reversible transport (exact reflections)
    for ui in u:
        R = (I - 2 * outer(ui, ui)) @ R

    # 2) precision / information (rank-1 PSD)
    gamma = 1 - c * (1 - gamma0)
    L = gamma * L + outer(k, k)
    E = gamma * E + outer(k, v)

    # 3) binding (delta write)
    beta = c * sigmoid(wb @ e)
    W = W @ (I - beta * outer(q, q)) + beta * outer(f, q)

    # 4) periodic irreversible commitment
    if (t + 1) % C == 0:
        L, W = spectral_prune(L, W, tau=c * tau0, rho=rho)

    # 5) readout
    S = W @ solve(L, W.T) @ q          # n
    a = softmax(S / sqrt(r))
    o = R @ (a @ W)                     # r
    z = invariants(L, R, m, t)
    logits[t] = Wout(cat([o, z]))
```

复杂度：每 token $O(mr^2+n r+r^2)$；chunked scan 把 $R$ 与 $(\Lambda,\eta)$ 的串行压到 $O(\log T)$ 深度；$W$ 的 delta 写可用 WY 表示 chunk 并行。$r=64,n=32,m=2$ 时每 token 约 $10^4$ flops，与 $d=768$ 的 Transformer 单层同量级。

---

## 7. 与 v0 的逐项差异（重构清单）

| 维度 | v0 | LOOM-1 |
|---|---|---|
| 状态 | $r$ 行向量，共享权重 | 三个寄存器：帧 $R$ / 精度 $\Lambda$ / 绑定 $W$ |
| 顺序 | 位置编码 + 行偏移 | 正交帧的精确反射积（内蕴、可逆） |
| 注意力 | $r^2$ 张图，对 $j$ 平均 | 精度度量下的单张槽注意力 $W\Lambda^{-1}W^\top$ |
| 行间交互 | `Bp` 逐通道线性混合 | delta 写 + 双线性 Gram（内容×精度） |
| 读出 | 平均/残差，权重和为 1 | 不变量（谱熵/迹/奇偶）+ 帧旋转 |
| 遗忘 | 无 | 谱软阈值 + 熵产率（显式、可计量） |
| 不确定性 | 无 | $\Lambda$ 作为一等状态 |
| 否定 | 不可能（凸组合） | 精度/符号读出 + 非对称扩展（LOOM-1.5） |
| 深度 | 层数 | 承诺次数 + chunk 数 |
| 参数量 | +0.18% | 主参数在 $W_k,W_v,W_f,W_q,W_u$，$r=64$ 时约 +2–5% |

---

## 8. 三个实现层级

- **LOOM-0（最小可跑，1 周）**：只保留 $\Lambda,\eta,W$，去掉 $R$（用固定位置编码）。验证 delta 写 + 精度读出是否优于同参 DeltaNet/GLA。这是"最小可行矩阵语义"。
- **LOOM-1（主提案，3–4 周）**：加正交帧 $R$、周期谱截断、不变量读出、熵产正则。对标 GPT-2 124M / KLA / DeltaNet。
- **LOOM-2（高风险，1–2 月）**：非对称精度 $W\Lambda\bar W^\top$（方向/否定）、POVM 读出、区间状态（CYK 半环）、八元数非结合原语（P6）。

---

## 9. 可证伪实验（详见 `05_形式化与实验/实验方案.md`）

1. **CLEFT-BIND**：$k$ 实体 × 覆盖次数 $w$ 的 2×2 因子设计，测答案、基数、精度 AUROC、换名协变。判死：$Y\equiv I$ 掉点 <3%。
2. **count-to-1000**：数 token 出现次数，长度 64/1024/4096。判死：LOOM 在 1024 以上 <50%，说明它只是模周期计数。
3. **irreversible forgetting**：长流中夹 forget(k)，答案只依赖未遗忘项。判死：纯可逆版崩、LOOM 不崩才算路由有效。
4. **reversal**：反转判别（"猫咬狗" vs "狗咬猫"）。判死：对称版必然 50%；LOOM-1.5 的非对称读出需 >80%。
5. **长度外推**：训练 64，测 256/1024；对比同参 Transformer / DeltaNet / KLA。

---

## 10. 诚实的 novelty 声明

**已被占位、不主张**：
- 精度递推 = Möbius = 前缀 scan：Kalman Linear Attention（ICML 2026）。
- delta 写 / Householder 归一化：DeltaNet / Gated DeltaNet。
- Siegel 空间 / 辛群：Siegel NN（NeurIPS 2025）。
- 正交 RNN / Cayley：expRNN / scoRNN。
- 线性注意力：GLA / Mamba-2。

**LOOM 主张的新意（可证伪，不夸大）**：
1. **三寄存器的显式分离**：帧（可逆）/精度（半可逆）/绑定（不可逆）各有自己的代数与更新律；v0 与上述工作都没有把这三者作为**不同代数**并列。
2. **熵产率作为承诺信号**：$\Delta S_t$ 既是正则也是可读出的"决策强度"；这是把热力学量放进 LM 训练目标的尝试。
3. **双线性绑定读出** $W\Lambda^{-1}W^\top$：相对 Hadamard 的协变修正，且有明确的合同变换律。
4. **不变量读出 + 精确奇偶通道**：谱熵/迹/反射奇偶进入 logits，不反传特征向量。
5. **CLEFT-BIND / count-to-1000 / irreversible forgetting 基准**：一套专门杀"矩阵语义"叙事的评测。

**如果这些也被证伪**：LOOM 退化为"KLA + delta 写 + 槽注意力"，仍然是一个可用的 124M 基线，但不是新架构。这就是本夜的底线。

---

## 11. 开放问题

1. **非结合原语（P6）**：八元数/非结合环能否在第三个 token 起提供矩阵模型**可证不可表达**的东西？（heretic 的 OCT 提案）代价：不能 scan。
2. **区间状态**：状态挂在 $[s,t]$ 上，CYK 半环，$O(n^2)$ 状态；句法是区间上的秩。（axiom 的沉默假设）
3. **2D 格点**：把 token 放边上、范畴当顶点，曲率才非平凡；1D 上曲率是真空。（heretic/axiom）
4. **非对称精度**：$W\Lambda\bar W^\top$ 承载方向；任何对称架构在反转任务上必 50%。
5. **计数到 1000**：紧群只能记角度 mod $2\pi$；需要非紧/双曲通道或显式整数栈。
