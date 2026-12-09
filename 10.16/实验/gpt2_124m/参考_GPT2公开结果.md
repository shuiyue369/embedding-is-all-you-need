# 参考：GPT-2 124M 的公开训练结果

> 用途：r=1（= GPT-2）不再单独训练，用公开结果作参照。
> 整理时间：2026-10-28。所有数字均标注来源；**换算关系：ppl = exp(loss)，loss = ln(ppl)**。

---

## 1. 结论先行：哪些能比，哪些不能比

| 对比方式 | 是否可用 | 说明 |
|---|---|---|
| 我们 r=4 vs 我们 r=1（同 0.3B token） | ✅ 可用 | 同数据、同 token 数、同 schedule，唯一变量是 r |
| 我们 vs llm.c 的 val loss 3.29 | ❌ 不可用 | 他们跑满 10B token（我们 0.3B），且验证集/分词细节未必一致 |
| 我们 vs GPT-2 论文的 WikiText-2 ppl 65.85 | ❌ 不可用 | 那是 WebText 上训练、零样本迁移到 WikiText-2，不是同分布 |
| 我们的 1B token 结果 vs llm.c 的 10B | ⚠️ 只能定性 | 同为 FineWeb 系数据，但预算差 10 倍 |

**唯一能写进报告的跨论文数字是"我们的 r=4 在同预算下比 r=1 好/差多少"**，外部数字只能作背景。

---

## 2. 公开结果汇总

### 2.1 llm.c（Karpathy）—— 与我们最接近的配方

| 项目 | 数值 |
|---|---|
| 模型 | GPT-2 124M（12 层 / 768 / 12 头 / 1024 上下文） |
| 数据 | FineWeb 10B（1 epoch） |
| 最终验证 loss | **3.29**（ppl ≈ 26.8） |
| HellaSwag | **29.9%** |
| 训练成本 | 8×H100 约 90 分钟，约 $20 |

来源：<https://github.com/karpathy/llm.c/discussions/481>（"Reproducing GPT-2 (124M) in llm.c in 90 minutes for $20"）

### 2.2 nanoGPT 系复现（OpenWebText）

| 项目 | 数值 |
|---|---|
| 验证 loss（预注册目标 3.29） | **3.0503** |
| HellaSwag | **30.43%** |

来源：<https://github.com/Padraigobrien08/nanogpt-from-scratch>
（注意：OpenWebText 与 FineWeb 不同分布，loss 不可直接与 llm.c 的 3.29 比较）

### 2.3 OpenAI GPT-2 论文（2019）—— 124M（"small"）

零样本结果（原论文表格）：

| 任务 | 指标 | 数值 |
|---|---|---|
| WikiText-2 | perplexity | **65.85** |
| LAMBADA | accuracy | **45.99%** |
| HellaSwag | accuracy | **28.92%** |
| CBT-CN | accuracy | 87.65% |
| Winograd | accuracy | 70.70% |

来源：Radford et al., *Language Models are Unsupervised Multitask Learners*, 2019。
（训练数据 WebText ≈ 40GB，未公开；ppl 65.85 是零样本迁移，不是同分布验证）

### 2.4 FineWeb 系开源复现

| 项目 | 数值 |
|---|---|
| cloudkites/gpt2-124m-fineweb-edu | GPT-2 124M，FineWeb-Edu 10B token 从头训练 |

来源：<https://huggingface.co/cloudkites/gpt2-124m-fineweb-edu>
（可作"同数据规模、同模型"的对照，但需自行在其模型卡上核对 loss/ppl）

---

## 3. 我们自己的数字（FineWeb sample-10BT，自有验证分片）

验证集：`fineweb_val_000000.bin`，固定 20 批 × 32 序列 × 1024 = 655,360 token。

| 模型 | token | val loss | ppl | 备注 |
|---|---|---|---|---|
| r=1（=GPT-2 骨架） | 0.300B（572 步） | **4.9681** | **143.76** | 3% 预算，已跑完 |
| r=4（无行归一化） | 0.099B（188 步） | 6.0558 | 425.4 | 已停止 |
| r=3（无行归一化） | 0.074B（141 步） | 6.2648 | 525.7 | 已停止 |
| **r=4 + 行归一化** | 训练中（目标 1B，1908 步） | — | — | 双卡 DDP，25 s/步 |

**换算参考**：loss 4.97 ↔ ppl 144；loss 3.29 ↔ ppl 26.8；loss 3.05 ↔ ppl 21.1。

---

## 4. 我们与 llm.c 的差距有多大（心里有个数）

- 我们 r=1 在 **0.3B token** 时 ppl 143.76；llm.c 在 **10B token** 时 ppl ≈ 26.8。
- 差距 33 倍预算 + 5.4 倍 ppl。**这不是模型问题，是预算问题**——0.3B 时任何 124M 模型都不可能到 ppl 27。
- 我方若跑满 1B（前 10% 语料），预期 ppl 会明显下降，但仍到不了 26.8（那需要 10B）。

---

## 5. 引用格式（写报告时用）

- Karpathy, A. *llm.c: Reproducing GPT-2 (124M) in 90 minutes for $20.* GitHub Discussion #481, 2024. <https://github.com/karpathy/llm.c/discussions/481>
- Radford, A., et al. *Language Models are Unsupervised Multitask Learners.* OpenAI, 2019.
- Padraig O'Brien. *nanogpt-from-scratch: GPT-2 124M reproduction.* GitHub, 2025. <https://github.com/Padraigobrien08/nanogpt-from-scratch>
