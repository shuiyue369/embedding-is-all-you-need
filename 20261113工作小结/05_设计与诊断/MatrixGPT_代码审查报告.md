# MatrixGPT 代码审查报告

审查日期：2026-11-04  
审查对象：服务器 `/root/exp/code`，以 `gpt2_matrix_v2.py`、`train_gpt2_r.py` 和当前 `r4d512v7` 运行配置为主线  
审查方式：静态逐行审查 + 服务器 CPU 独立数值测试；未修改模型或训练代码，未中断训练

## 1. 结论摘要

1. **在本次审查和测试范围内，核心模型的前向计算与训练反向传播未发现错误。** 4×d 嵌入、16 个行对注意力、逐 token 轴 causal softmax、除以 4、共享权重／分行偏置的 SwiGLU、残差加权读出均与模型说明一致。
2. **训练采用全词表读出是正确的。** 按你的更正，Top-128 只属于推理稀疏加速，不把“训练代码没有 Top-128”列为缺陷。
3. 发现的主要问题在外围脚本：**最终评估和 GPT-2 基线误用训练分片、逐层秩诊断与 v2 接口不兼容、看护脚本日志变量顺序错误**。它们不影响当前训练梯度，但会影响最终评估可信度与训练后的自动诊断。
4. 当前 v2 是现代单流 Transformer 风格的 MatrixGPT，而不是严格保持 OpenAI GPT-2 组件的实现：RoPE、QK RMSNorm、SwiGLU 取代了学习式绝对位置编码和 GELU MLP。因此，`r=1` 可退化为单行 Transformer，但**不会在 v2 中数值等价于原版 GPT-2**。

## 2. 一个 token 的完整输入／输出链路

可编辑流程图：`matrix_gpt_flow/matrix_gpt_token_flow.kanva.pptd`  
渲染预览：`matrix_gpt_flow_preview/page-1.png`

![一个 token 如何穿过 MatrixGPT](matrix_gpt_flow_preview/page-1.png)

### 2.1 输入

- 文本已在数据预处理阶段编成 token ID；本次审查的训练脚本直接读取 `uint16` ID，不包含在线分词器，因此具体分词器实现不在此次代码审查范围内。
- 单个 ID `t` 查找 `wte[t]`，得到 `4×512` 矩阵；一个批次形成 `X:(B,L,4,512)`。
- v2 不把绝对位置向量加到嵌入上，而是在每个 Block 内对 Q、K 施加 RoPE。

### 2.2 每个 Block：多行注意力

对每层、每个头 `h`、每个输出行 `i` 和值行 `j`：

```text
S_ij^h[l,m] = q_i^h[l] · k_j^h[m] / sqrt(64)
A_ij^h[l,:] = softmax_m(causal_mask(S_ij^h[l,:]))
O_i^h[l] = (1/4) Σ_j Σ_m A_ij^h[l,m] v_j^h[m]
```

- `r=4`，所以每个头有 `4×4=16` 个行对；每个行对仍有一张 `L×L` 注意力图。
- softmax 只沿历史 token 轴 `m`，不在 `i/j` 行轴上归一化。
- 16 个行对结果求和后除以 4，再拼接 8 个头，经过共享 `Wo` 和分行 `bo`，最后做残差相加。

### 2.3 每个 Block：分行 SwiGLU

```text
h = SiLU(W_gate(x) + b_gate) * (W_up(x) + b_up)
y = W_down(h) + b_down
```

三个权重矩阵都跨行共享，三组偏置都逐行独立；随后与注意力后的 `X` 做残差相加。

### 2.4 残差加权读出与输出

最终逐行 LayerNorm 后，对词表中每个 token `v`：

```text
s_k[v] = h_k · E_{v,k}                         k=1…4
logit[v] = s1 + α(s2-s1) + β(s3-s2) + γ(s4-s3)
```

代码使用完全等价的系数形式：

```text
(1-α, α-β, β-γ, γ)
```

四个系数之和恒为 1，但不要求每一项非负。

- **训练**：输出全部 50,257 个 logits，使用右移一位的标签计算全词表交叉熵。
- **稠密推理**：可直接对全部 logits 做 softmax，再贪心或采样下一个 token；当前仓库没有完整文本生成循环。
- **Top-128 稀疏推理设计**：先用 `s1` 粗筛 128 个候选，只计算这些候选的残差加权总分，再在候选内解码。它是近似路径：候选外 token 被截断，不能保证与全词表解码得到相同概率或相同 token。

## 3. 与模型结构说明逐项对照

| 设计要求 | 当前实现 | 判定 |
|---|---|---|
| 每个 token 映射为 4×d 矩阵 | `wte:(V,4,512)`，直接索引 | 已实现 |
| 每个 `(l,m)` 有 r×r 得分矩阵 | 每头显式循环 `i,j`，共 16 次 SDPA | 已实现 |
| 每个行对沿 token 维独立 softmax | 每次 SDPA 独立 causal softmax | 已实现 |
| 加权 Value、跨 j 求和并除以 r | 累加 16 个输出后 `/r` | 已实现 |
| MLP 权重跨行共享 | `W_gate/W_up/W_down` 均无 r 维 | 已实现 |
| MLP 偏置逐行可学习 | 三组偏置都有 r 维 | 已实现 |
| 残差加权读出 | 与原始公式逐项一致 | 已实现 |
| 训练保留全词表目标 | 全词表 logits + CE | 已实现且必要 |
| Top-128 仅用于推理稀疏化 | 当前未实现 | 符合本次更正，不算 bug |
| r=1 退化 | 单行注意力和单行内积成立 | 通用 Transformer 意义下成立；非严格 GPT-2 等价 |

## 4. Bug 与风险清单

### 高：最终评估和 GPT-2 基线用了训练分片，不是独立验证集

**位置**

- `_final_eval.py:8,24`：导入并实例化 `ShardData`。
- `_eval_gpt2.py:5,14`：同样使用 `ShardData`。
- 对照 `train_gpt2_r.py:79-97,236,318`：训练中周期评估正确使用 `ValWindows` 和 `fineweb_val_000000.bin`。

**影响**

- 最终评估可能抽到训练过程中已经出现过的窗口，指标偏乐观。
- 最终评估与训练日志中的 val 不是同一数据分布／同一批窗口。
- `_report.py` 中“同一验证文件、同一窗口”的对比表述不成立。

**修复**

两处都改用 `ValWindows`，随后用相同 `seed=12345`、相同批次数和 batch size 重跑本模型与 GPT-2 基线。现有训练中的周期 val 本身不受这个 bug 影响。

### 高：`_rank_layers.py` 仍调用旧版接口，训练结束后必然报错

**位置**

- `_rank_layers.py:52`：访问 `m.wpe`，但 v2 `MatrixGPT` 没有该参数。
- `_rank_layers.py:57`：调用 `blk(x)`，但 v2 `Block.forward` 需要 `x, cos, sin`。

**影响**

看护脚本训练完成后的逐层秩诊断会失败，不会得到有效的 `layer_rank.txt`。

**修复要点**

```python
x = m.wte[idx]
for blk in m.blocks:
    x = blk(x, m.rope_cos, m.rope_sin)
```

同时把输出标签“输入 (wte+wpe)”改为“输入 (wte)”。

### 中：`watchdog.sh` 在赋值 `NM` 前展开日志路径

**位置**：`watchdog.sh:7-8`

```bash
RUNLOG=/root/exp/logs/"$NM".run.log
NM=r4d512v7
```

**影响**

若启动环境没有预先设置 `NM`，`RUNLOG` 会固定成 `/root/exp/logs/.run.log`。随后完成检测、发散检测和重启日志都会检查或写入错误路径。当前进程是否受环境影响不能仅凭源文件断定，但脚本本身顺序确实错误。

**修复**：把 `NM=r4d512v7` 移到 `RUNLOG` 定义之前。

### 中：逐行诊断对最终隐藏态重复做了两次 `ln_f`

**位置**：`_diag_rows.py:79`

`m.encode(x)` 已包含最终 `ln_f`，当前又写为 `m.ln_f(m.encode(x))`。因此该脚本末尾“每行单独 logits 标准差”并不是模型真实读出输入。

**修复**：改为 `hh = m.encode(x).reshape(-1, r, cfg.d)`。

### 低：自动报告仍写入旧版参数和文件名

**位置**

- `_report.py:53,78`：仍写 `141,522,947 / 141.5M`；当前 v2 日志和参数检查为 **141,823,491**。
- `_report.py:114`：仍写 `gpt2_matrix_r.py`，当前训练实际导入 `gpt2_matrix_v2.py`。
- 基线数值被硬编码；修复评估数据后应重新生成，而不是沿用旧值。
- `_report.py:90-100` 把有效秩直接解释为“r 偏大／偏小”依据不足。有效秩可以描述行向量多样性，但不能单独证明最优 r 或语义质量。

### 低：测试和注释存在版本错位

- `_test_pipeline.py:5`、`_check_r1.py:4` 仍导入旧版 `gpt2_matrix_r`，所以它们通过并不代表当前 v2 的 checkpoint 或 r=1 行为也通过。
- `gpt2_matrix_v2.py:4` 的顶部注释写 RMSNorm，但主 Block 实际使用 `RowLayerNorm`；QK 归一化才是 RMSNorm。属于文档错误，不是计算错误。

## 5. 实际运行通过的检查

### 服务器原有 `_test_ops_v2.py`

- 注意力逐项展开对照：最大误差 `1.301e-18`，PASS。
- 逐行 LayerNorm：最大误差 `6.661e-16`，PASS。
- 单行 LayerNorm 与 `nn.LayerNorm`：最大误差 `8.882e-16`，PASS。
- SwiGLU、Block 残差：误差 0，PASS。
- 门控系数和为 1、门控全 0 时只读第一行：PASS。

### 新增 `audit_current_model.py`

- 任意非单调门控 `α=0.31, β=-0.12, γ=0.47` 下，原始残差公式与 `head()`：最大误差 `6.939e-17`，PASS。
- α、β、γ 都获得非零有限梯度：PASS。
- 修改位置 4 之后的 token，前 4 个位置 logits 最大变化为 0：无未来泄漏，PASS。
- `chunk=7` 与一次性全词表 CE：loss 差 `4.768e-07`，参数梯度最大差 `1.490e-08`，PASS。
- r=1 读出严格等于普通单行内积：误差 0，PASS。

## 6. 需要你确认的两个设计口径

1. **v2 的现代化组件是否就是你的正式设计？** 当前是 RoPE + QK RMSNorm + SwiGLU，而不是 GPT-2 的学习式位置编码 + GELU。如果要求 `r=1` 严格数值等价原版 GPT-2，需要单独保留旧版／基线模式。
2. **读出门控是否允许负权重，且默认四行均匀初始化？** 当前 α、β、γ 是无约束全局标量，等价行权重可为负；默认初始行权重为 `(0.25,0.25,0.25,0.25)`。如果你希望凸组合或初始更接近“只用第一行”，需要改参数化或初值。

## 7. 建议修复顺序

1. 先修 `_final_eval.py`、`_eval_gpt2.py` 的数据源，避免最终指标失去可比性。
2. 再修 `_rank_layers.py` 与 `watchdog.sh`，保证训练结束后的自动流程可运行。
3. 修正 `_diag_rows.py`、`_report.py` 和版本错位注释／测试。
4. 在确认门控和 v2 组件口径后，再单独实现并验证 Top-128 推理；不要改训练目标。
