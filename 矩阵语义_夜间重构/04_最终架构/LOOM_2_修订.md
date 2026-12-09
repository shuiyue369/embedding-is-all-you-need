# LOOM-2.1：R5 五堂审计后的定稿

> 2026-11-21 03:40 ｜ lead ｜ 输入：axiom / lattice / cortex / weaver / heretic 的 R5 审计
> 结论：LOOM-1 有 **5 处硬错 + 3 处语义错**；修订后不再是"三寄存器"，而是"**一个帧 + 一个带路由的写规则 + 一个导出的度量**"。

## 0. 五处硬错（必须改，否则代码跑不对）

| # | 错 | 修正 |
|---|---|---|
| E1 | $H(u)=I-2uu^\top$ 在 $\lVert u\rVert\ne1$ 时不正交 | $H(u)=I-2uu^\top/\lVert u\rVert^2$ |
| E2 | $W(I-\beta qq^\top)$ 要求 $W\in R^{r\times n}$，而 $W\Lambda^{-1}W^\top$ 要求 $W\in R^{n\times r}$，**形状互斥** | 统一 $W\in R^{n\times r}$；写律改左乘 $W_t=(I-\beta qq^\top)W_{t-1}+\beta qf^\top$，$q\in R^n,f\in R^r$ |
| E3 | 软阈值 $(\sigma-\tau)_+$ 可取 0 ⇒ $\Lambda$ 降秩 ⇒ $\Lambda^{-1}$ 不存在 | $\sigma_i\mapsto\sigma_i^2/(\sigma_i+\tau)>0$；或各向同性垫底 $\Lambda+\tau\mathrm{tr}(\Lambda)I/r$ |
| E4 | $W\leftarrow WV_{:\rho}$ 把宽度 $r\to\rho$，下一段读律维度错 | $W\leftarrow W(V_{:\rho}V_{:\rho}^\top)$（投影，不降宽） |
| E5 | $\eta_t$ 是孤儿：有更新律，从不进读出 | 读出补 $\Lambda_{t-1}^{-1}\eta_{t-1}$（信息型卡尔曼均值），或删 $\eta$ |

## 1. 三处语义错

- **S1 $\mathrm{tr}R$ 不是不变量**：更新是左乘，$\mathrm{tr}(MR)\ne\mathrm{tr}R$；它只是 **$O(r)$-共轭类函数**。要完备就取 $\mathrm{tr}R^k,k=1..\lfloor r/2\rfloor$。$(-1)^{mt}$ 是定理（与输入无关），**零信息，删**。
- **S2 $\Delta S$ 漏记剪枝**：$\gamma=1$ 时 $\Delta S=\log(1+k^\top\Lambda^{-1}k)\ge0$（Mahalanobis 新颖度），良定义；$\gamma=0$ 时 $-\infty$；而 $\tau>0$ 的剪枝**完全不进账**。改为：$\Delta S_t=\log\det\Lambda_t-\log\det\Lambda_{t^-}$（$t^-$=写入后、剪枝前），剪枝单列整数 $k_t$。
- **S3 长程自衰减**：$\gamma=1$ 时 $\mathrm{tr}\Lambda$ 线性增长 ⇒ $\Lambda^{-1}\sim1/t$ ⇒ logits 按 $1/t$ 衰减 ⇒ $a_t\to$ 均匀，注意力在长上下文静默失效。加 $\mathrm{Corr}(M)=D^{-1/2}MD^{-1/2}$（$D=\mathrm{diag}M$），去量纲并治衰减。

## 2. 定稿更新律

状态：帧 $R_t\in O(r)$；记忆 $\Lambda_t\succ0,\eta_t\in R^{r\times r}$；槽 $W_t\in R^{n\times r}$。

```
e_t = emb[x_t]
k,v,f ∈ R^r, q ∈ R^n, u_i ∈ R^r (i=1..m)
k ← R_{t-1} k,  v ← R_{t-1} v,  f ← R_{t-1} f      # 帧进状态，不只进输出
R_t = (∏_i H(u_i)) R_{t-1},  H(u)=I-2uuᵀ/‖u‖²
γ_t = exp(s_t σ(·)) > 0
Λ_t = γ_t Λ_{t-1} + β_e k kᵀ
η_t = γ_t η_{t-1} + β_w k vᵀ
W_t = (I - β_e q qᵀ) W_{t-1} + β_w q fᵀ
# read BEFORE write for position t
a_t = softmax( Corr(W_{t-1} Λ_{t-1}^{-1} W_{t-1}ᵀ) q / √r )
o_t = a_tᵀ W_{t-1}  +  P (Λ_{t-1}^{-1} η_{t-1} q')     # q'∈R^r
o_t ← R_tᵀ o_t                                          # 回到规范帧
logits_t = Head([o_t; invariants])
```

**关键顺序**：读出用 $(W_{t-1},\Lambda_{t-1})$，写入在其后——防止 token 泄漏进自己的读出（cortex）。

**共享指针**：$\Lambda$ 用概率 $q=\mathrm{softmax}(s)$，$W$ 用单位 $\hat q=q/\lVert q\rVert$；诊断 $\cos(q_W,q_\Lambda)<0.7$ 即错位。

**数值**：$\Lambda\leftarrow n\Lambda/\mathrm{tr}\Lambda$；读出用 $(\Lambda+\epsilon I)^{-1}$；监控 $\kappa(\Lambda)$，$>10^3$ 时 logit 标准化。

## 3. 承诺通道

每 $C$ 步：

1. **硬计数**：$k_t=\#\{i:\sigma_i(\Lambda_t)\le\tau\}$（整数，直通）。
2. **软地板**：$\Lambda\leftarrow\Lambda+\tau\,\mathrm{tr}(\Lambda)I/r$（**遗忘 = 不确定性上升**，不是置信度上升）。
3. **联合投影**：对铅笔 $(W^\top W,\Lambda)$ 取前 $\rho$ 个广义本征对，用同一斜投影同时更新 $W\leftarrow W\Pi_\rho$、$\Lambda\leftarrow\Pi_\rho^\top\Lambda\Pi_\rho$；**不要**对 $W$ 与 $\Lambda$ 各做各的 SVD（子空间会错位）。
4. **形状变化**：$\Delta S_t^{\perp}=\sum_i(\ell_i^{(t)}-\ell_i^{(t-1)})-\frac1r\sum_j(\ell_j^{(t)}-\ell_j^{(t-1)})$，$\ell=\log\sigma$；对 $\gamma$ 恒等不变。
5. **硬/软**：若要"深度=承诺次数"的容量叙事，用硬阈值 + 直通；软阈值是光滑收缩，给不出离散跃变（axiom）。

## 4. 损失

$$\mathcal{L}=\mathrm{CE}+\lambda_1k_t+\lambda_2|\Delta S_t^{\perp}|+\lambda_3\big(\mathrm{CE}_{\text{砍}}-\mathrm{CE}_{\text{留}}\big)_{\mathrm{sg}}+\lambda_4\lVert R^\top R-I\rVert_F^2$$

- $k_t$：每次承诺的价格（整数，直通）。
- $\Delta S^\perp$：形状变化（去趋势，防 $\gamma$ 归零）。
- 第三项：stop-grad 的 $\Delta$CE，防"假装承诺"。
- **冻结 $\gamma$** 或固定 schedule；$\gamma$ 若可路由，$\Delta S$ 可被解析归零（weaver）。

## 5. 保留 / 删除

| 项 | 处置 |
|---|---|
| 帧 $R$ | 保留，**作用在 key/value/f 上**（进状态），不作用在输出后 |
| $\Lambda$ 独立寄存器 | 删除；$\Lambda$ 是 key 的二阶矩 |
| 三寄存器叙事 | 改为"帧 + 记忆 + 槽" |
| $\beta_e=\beta_w$ 的精确反射写 | 拆开；$\beta_e\ll\beta_w$ 时可计数到 $\sim1/(\beta_e\lVert k\rVert^2)$ |
| 谱压零 | 改各向同性垫底（遗忘=不确定性上升） |
| 体积熵产 | 改去趋势形状 + 整数 $k_t$ |
| 路由 $c_t$ | 保留（唯一不被吸收的新东西） |
| 双线性读出 | 保留 + Corr 归一 + ridge |
| 不变量 | $\mathrm{tr}R^k$（共轭类）、谱熵、$k_t$；删 $(-1)^{mt}$ |

## 6. 一句话

**帧是算子，写是算子，读是投影；矩阵不再是容器。** 唯一不可被吸收的，是"写什么、删什么、何时停"——路由与承诺通道。这就是 LOOM-2.1 的全部。

## 7. 待验证

- field 的 LOOM-0 玩具：$\beta_e\ne\beta_w$ 是否在 flipflop 上救回计数。
- CLEFT-BIND：$\Lambda^{-1}\to I$ 的差分预测（总体 3–6 点，同属性子集 12–20 点）。
- count-to-1000：泄漏积分器 $\beta_e\lVert k\rVert^2\approx10^{-3}$ 能否到 1000。
- irreversible forgetting：垫底版（不确定性上升）是否优于压零版。
