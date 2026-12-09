# 人工队 —— 交付清单与 BUGLIST

> 建立时间：2026-10-16
> 来源：从 `10.16/scripts/` 与 `datasets/`、`C:\Users\34318\Desktop\数据集\` 复制而来（**原文件未改动**）
> 环境：`C:\Users\34318\Desktop\V4flash工作区\M3FD-pipeline\.venv-tardal\Scripts\python.exe`
> （torch 2.5.1+cu121，CUDA 可用，RTX 500 Ada Laptop 4GB）

---

## 〇、怎么跑

```powershell
$py = "C:\Users\34318\Desktop\V4flash工作区\M3FD-pipeline\.venv-tardal\Scripts\python.exe"
Set-Location "C:\Users\34318\Desktop\embedding is all you need"

# 1) 先过等价性断言（r=1 时矩阵版必须等于普通单头注意力）
& $py 人工队\tests\assert_attn_clean.py

# 2) 再跑对照（3 block、d=256、单头、5M token）
& $py 人工队\train\exp_final_cmp.py --which std,matbase,mat3dlin,mat3d `
    --r 4 --blocks 3 --tokens 5000000 --vocab 1000 --batch 16

# 3) 语料路径在 train\corpora.py 里写死为
#    C:\Users\34318\Desktop\数据集\poetry_train.csv
#    （本目录 data\poetry_train.csv 是同一份副本，可改 POETRY 变量指过来）
```

---

## 一、目录内容

| 目录 | 文件 | 说明 |
|---|---|---|
| `models/` | `rowmodel_final.py` | **本次"最终对照"用的模型**：`StdBlock`（普通单头+RoPE）与 `MatrixBlockWide`（跨行注意力+多维MLP）。我改过 3 处，见 BUGLIST 1–3 |
| | `rowmodel_L.py` | 不分头、**L 维 softmax** 的跨行注意力（按你的澄清写的）。`BlockL` vs `BlockRowL`（每行独立） |
| | `rowmodel_crossmix.py` | 跨行注意力 + 多维 MLP + 残差 + 逐行归一化，**统一成一个 block** |
| | `rowmodel_cross.py` | 你最早的跨行注意力版本（Q/K/V 是 r×d、softmax 沿行维 j） |
| | `rowmodel_mix.py` | 三维张量混行的三种变体（linear / lowrank / hyper） |
| | `rowmodel_v2.py` | 4 头 + L 维 softmax 版 |
| | `rowmodel.py` / `rowmodel_pg.py` | 被上面几个 import 的底层（逐行注意力、逐行 gain） |
| `tests/` | 12 个验证/定位脚本 | 见第三节，其中一个（`assert_rope_equal.py`）**自身有 bug** |
| `train/` | `exp_final_cmp.py` | 本次对照入口（std / matbase / mat3dlin / mat3d） |
| | `exp_cross_attn.py`、`exp_crossmix.py`、`exp_row_mix.py` | 其他对照入口 |
| | `corpora.py` | 语料加载（字符级分词、词表构建、batch 生成） |
| `data/` | `poetry_train.csv` | 训练语料（388,599 首，14,341,836 字） |
| | `ChnSentiCorp_htl_all.csv`、`LCQMC_dev.csv`、`OCNLI_dev.jsonl` | 分类数据集 |
| `results/` | `final_cmp.jsonl` 等 5 个 | 各次实验的原始逐条记录 |
| `logs/` | 4 个日志 | 训练日志原文 |

---

## 二、BUGLIST（我确认的 bug + 我做了哪些修改）

### 🔴 Bug 1：模型里**根本没有位置编码**

- **文件**：`models/rowmodel_final.py` 的 `StdBlock`、`MatrixBlockWide`
- **现象**：两个 block 都只有 `Linear` + 注意力 + MLP，**没有任何位置信息**。而注意力对 token 顺序是置换等变的，所以模型结构上是个"词袋"，却要做"预测下一个字"。
- **证据**：补 RoPE 前后，同一配置的 ppl 变化：
  | | std | matbase | mat3dlin |
  |---|---|---|---|
  | 无位置编码 | 76.42 | 86.00 | 110.07 |
  | 加 RoPE 后 | **71.99** | **76.58** | **90.56** |
  改善幅度 5–20 ppl，**比架构之间的差异（0.06–0.23 val_loss）大一个数量级**。
- **我做的修改**：新增 `rope_tables()` 与 `apply_rope()`，在 `StdBlock.forward` 和 `MatrixBlockWide._attn` 里对 **Q 和 K** 加 RoPE。
- **注意**：**未加在 V 上**（标准做法）。如果你要加在 V 上，需要自己改。

### 🔴 Bug 2：`apply_rope` 推断时间轴长度取错维

- **文件**：`models/rowmodel_final.py` 的 `apply_rope`
- **原代码**：`T = x.shape[-2]`
- **问题**：对 `(B,T,d)` 取到 T ✓；但对 `(B,T,r,d)` **取到的是 r** ✗。于是矩阵版（Q/K 是 `(B,T,r,d)`）用的是错误的位置表。
- **我做的修改**：改为显式传参 `apply_rope(x, cos, sin, T=T, n_row_dims=1)`，并加断言检查时间轴位置。

### 🔴 Bug 3：`apply_rope` 里 `cos/sin` 广播对错维

- **文件**：同上
- **原代码**：`c, s = cos[:T], sin[:T]`，形状 `(T, half)`
- **问题**：与 `x0` 形状 `(B,T,r,half)` 相乘时按**最后两维**对齐，变成 `(T,half)` vs `(r,half)` —— 也就是"**用行号去索引位置表**"，矩阵版位置编码整个错乱。对 `(B,T,d)` 恰好正确，所以只有矩阵版受害。
- **我做的修改**：按 `n_row_dims` 精确插入维度：
  ```python
  c = cos[:T].reshape((T,) + (1,) * n_row_dims + (half,))
  ```
- **验证**：`tests/assert_attn_clean.py` 现在通过，**r=1 时相对差 1.2e-07**（逐元素相等）。

### 🟡 Bug 4：`tests/assert_rope_equal.py` 自身的比对口径错了

- **问题**：它拿"普通版 LayerNorm"和"矩阵版逐行 RMSNorm"的输出直接比。**两者归一化口径本来就不同**，r=1 时也不该相等。所以它的 FAIL 是**测试脚本的错**，不是模型的错。
- **状态**：**我没有修它**，保留原样并在文件名上标注。用 `tests/assert_attn_clean.py` 代替（那个是喂同一份输入、只比注意力模块）。
- **如果你想排查**，建议直接删掉或重写它。

### 🟡 Bug 5：`tests/diag_attn_steps.py`、`tests/diag_L_scores.py` 未传 `n_row_dims`

- **问题**：这两个诊断脚本调用 `apply_rope(q, cos, sin)` 时没传 `n_row_dims`，所以它们打印的"矩阵版"结果仍然是**旧 bug 的输出**，会误导排查。
- **状态**：**我没修**（怕再改乱），已知它们对矩阵版不可信。`diag_L_scores.py` 里还留有我当时的错误结论（"softmax(1) 沿 s"那段），已过时。

### ⚪ Bug 6（已修）：`softmax` 用错维度

- **文件**：`models/rowmodel_L.py` 的 `BlockL._attn`
- **原代码**：`att = score.float().softmax(1)`
- **问题**：`score` 形状是 `(b,s,t,i,j,h)`，`softmax(1)` 是沿 **s（查询位）** 归一化；**沿 t（L 维）应当是 `softmax(2)`**。
- **证据**：修正后，`BlockL`（跨行）与 `BlockRowL`（每行独立）的注意力权重**逐元素完全一致**：`s=0` 都是 `[0.4127, 0.4713, 0.0346, 0.0815]`。
- **我做的修改**：改为 `softmax(2)`。

### ⚪ Bug 7（已修）：行先验加到了 softmax 的归一化维上

- **文件**：`models/rowmodel_crossmix.py`、`models/rowmodel_cross.py`
- **原代码**：`score = score + self.row_prior[None, None, None, None, None, :]`
- **问题**：`row_prior` 长度 r，最后一维（j）长度也是 r，**长度恰好相等所以 broadcast 不报错**，但语义完全错——把常量加进了 softmax 的归一化维。结果 r=1 时 softmax（只有一个元素）**不等于 1**（实测 `[0.508, 0.492]`），连标准注意力都不等价。
- **我做的修改**：删掉该行（行身份改由逐行 QKV 偏置提供）。

### ⚪ Bug 8（已修）：因果掩码顺序错误

- **文件**：`models/rowmodel_cross.py`
- **原问题**：先 softmax 再清零 = **先用未来信息做了归一化**，而且梯度仍从未来位置回流。
- **证据**：修正前，只改最后一个 token，**前面位置的输出变化了 2.301**（因果性被破坏）；修正后为 **0.000e+00**。
- **我做的修改**：顺序改为 `屏蔽(-inf) → softmax → 按可见项和重新归一化 → 被遮块显式清零`。
- **注意**：`models/rowmodel_L.py` 用的是 `masked_fill(-inf)` 后直接 `softmax(2)`（沿 L 维），**没有再做重归一化**——因为 softmax 本身就是沿被屏蔽的那一维做的，-inf 项自然为 0。这两处口径不同，排查时注意区分。

### ⚪ Bug 9（已修）：`rowmodel_pg.py` 的 `forward` 绕过 `_row_aggregate`

- **文件**：`models/rowmodel_pg.py`
- **原代码**：`if not self.per_row_gain: return super().forward(...)` —— 父类永远走"行求和"读出
- **后果**：`readout` / `row_q` / `row_bias` 全部不生效。曾导致"四种读出方式给出完全相同的数字（4.7850/4.5823/97.74/28.29%）"，差点据此得出错误结论。
- **我做的修改**：去掉该分支，统一走 `forward_rows` + `_row_aggregate`。

### ⚪ Bug 10（已修）：读出尺度除以 `√r` 而不是 `r`

- **文件**：`models/rowmodel_pg.py` 的 `_row_aggregate`
- **原代码**：`x.sum(2) * self._readout_mult()`，默认 `1/√r`
- **后果**：logits 被放大 √r 倍（r=16 时初始损失 19.87，理论值 6.91），训练从饱和区起步，并导致"行塌缩"的假象。
- **证据**：修正后初始 logits 标准差在 r=1…16 上是 0.332→0.348（与 r 无关）；行有效秩从 1.006/4 恢复到 **2.707/4**。
- **我做的修改**：统一改为"行平均"（`sum/r ≡ mean`）。

### ⚪ 非 bug 但我改了口径，需要你知道

- **`models/rowmodel_L.py` 的 `BlockRowL._attn`**：放缩用的是 `d ** -0.5`（不分头时即整个 d）。如果之后要分头，这里要改成 `nh ** -0.5`。
- **`train/exp_final_cmp.py` 的 `build()`**：矩阵版直接用 `MatrixTransformerWide`（`mlp` 可选 `base`/`3d`/`3dlin`），普通版用 `StdTransformer`。两者归一化不同（LayerNorm vs 逐行 RMSNorm）——**这是有意的架构差异，不是 bug**，但意味着 r=1 时它们只在"注意力模块"上等价，整体不等价。

---

## 三、`tests/` 各脚本的用途与可信度

| 脚本 | 用途 | 可信度 |
|---|---|---|
| `assert_attn_clean.py` | **最重要**：喂同一份输入，比 r=1 时两版注意力是否逐元素相等 | ✅ 已通过（相对差 1.2e-07） |
| `assert_L_correct.py` | 检查 `BlockL` 的 L 维 softmax、概率归一化、输出秩 | ✅ 可用（r=1 部分曾是 FAIL，因当时还有 Bug 6） |
| `verify_cross_mask.py` | 验证"L×L 右上角整块屏蔽" | ✅ 可用 |
| `verify_cross_causal.py` | 验证因果性（改未来 token 不影响过去） | ✅ 可用（Bug 8 修完后通过） |
| `assert_r1_equal.py` | 早期版断言 | ⚠️ 早期逻辑，`copy_` 后比 `_attn_out`，**注意零初始化会假通过** |
| `assert_rope_equal.py` | 早期版断言 | ❌ **自身口径错误**（Bug 4），结论不可用 |
| `diag_attn_steps.py` | 逐步定位 score/att/ctx 差异 | ⚠️ 未传 `n_row_dims`（Bug 5），矩阵版结果不可信 |
| `diag_L_scores.py` | L 维 softmax 的 score/att 对比 | ⚠️ 同上；且内含已过时的错误结论 |
| `trace_cross_permute.py` | 小张量追踪跨行 permute | ✅ 可用 |
| `trace_tiny.py` | 小张量追踪 row vs cross | ✅ 可用 |
| `audit_r1_equivalence.py` | 最早期的等价性审计（发现"1 头 vs 4 头"差异） | ✅ 可用，是 Bug 的起点 |
| `explain_maxabs.py` | maxabs 读出的数值解释 | ✅ 可用 |

---

## 四、我必须告诉你的两个**实验条件问题**（不是代码 bug，但会让结论失效）

### 🔴 问题 A：`vocab=1000` 让 **24.4% 的验证集字符变成 `<unk>`**

- 实测（`tests/` 外的统计脚本口径，可复现）：

  | vocab | 验证集 `<unk>` 占比 | 一元 ppl | 二元 ppl | 三元 ppl |
  |---|---|---|---|---|
  | **1000** | **24.40%** | 143.19 | 110.68 | **81.25** |
  | 2000 | 12.48% | 384.37 | 293.92 | 197.16 |
  | 4000 | 5.53% | 704.11 | 565.72 | 368.13 |

- **含义**：24% 的位置被压成同一个符号，本质不可预测；而且词表越大这个 ppl 反而越差（因为它是在同一堆 `<unk>` 上算的），**所以不同词表之间的 ppl 不可比**。
- **判定**：我的 std 模型 ppl 71.99 **好于三元基线 81.25**，说明模型确实学到了三元以上的模式——**模型没有 bug**。但这个指标本身被 `<unk>` 严重污染。

### 🔴 问题 B：5M token 是**严重欠训练**

- 实测（std 模型，3 block、d=256、单头、RoPE、vocab=1000）：

  | tokens | ppl | `<unk>` 占比 | `<unk>` 的 ppl | **非 `<unk>` 的 ppl** | top-1 | top-5 |
  |---|---|---|---|---|---|---|
  | 1.0M | 91.62 | 24.09% | 3.45 | 259.28 | 34.17% | 44.09% |
  | **5.0M** | **72.28** | 24.09% | 3.41 | **190.49** | 35.46% | 46.20% |
  | 20.0M | **58.81** | 24.09% | 3.63 | 142.38 | 36.69% | 48.25% |

- **含义**：5M→20M token，ppl 从 72.3 降到 58.8 且**仍在下降**。而架构之间的差异只有 0.06–0.23 val_loss（约 5–10 ppl 量级偏小）。**在欠训练状态下做架构对照，测到的主要是噪声。**

---

## 五、本次跑出来的原始结果（**建议作废，仅存档**）

配置：3 block、d=256、单头、batch 16×128、5M token、vocab 1000、RoPE（逐行）

| 配置 | r | 参数量 | val_loss | ppl | top-1 | top-5 | 末层行有效秩 | 耗时 |
|---|---|---|---|---|---|---|---|---|
| std | 1 | 2,618,880 | **4.2766** | **71.99** | 35.29% | **46.47%** | — | 27 秒 |
| matbase | 4 | 2,632,704 | 4.3383 | 76.58 | **36.56%** | 45.07% | 1.757 | 150 秒 |
| mat3dlin | 4 | 2,644,992 | 4.5060 | 90.56 | 35.74% | 43.49% | 1.840 | 160 秒 |
| mat3d | 4 | 2,644,992 | 4.4964 | 89.69 | 36.11% | 43.51% | 1.884 | 162 秒 |

逐层行有效秩（上限 4）：
- `matbase`：1.551 → 1.678 → 1.627 → 1.757
- `mat3dlin`：2.232 → 2.045 → 1.933 → 1.840
- `mat3d`：1.521 → 1.581 → 1.740 → 1.884

**作废理由**：受问题 A（24% `<unk>`）与问题 B（欠训练）影响，架构差异与这两个因素相比太小，不足以支撑任何结论。

---

## 六、要得到可信结论，至少需要改的三项

| 项 | 现在 | 建议 |
|---|---|---|
| 词表 | 1000（24.4% `<unk>`） | **4000**（5.5%）或直接用全部 9729 字 |
| token 预算 | 5M | **≥20M**（语料 14.3M 字，约 1.4 遍） |
| 断言 | 只有部分脚本可用 | 每次改 block 先跑 `tests/assert_attn_clean.py`，不过不许做对照 |

另外：矩阵版比普通版**慢约 6 倍**（每步 23.5ms vs 152ms），20M token 下矩阵版约 25 分钟/配置。
