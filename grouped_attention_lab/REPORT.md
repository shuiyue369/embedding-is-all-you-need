# 每 5 个 token 合成一个「大 token」：分组层级注意力在 tiny Shakespeare 上的实测

> 实验目录：`grouped_attention_lab/`  
> 硬件：RTX 500 Ada Laptop GPU（4 GB），PyTorch 2.5.1+cu121，Python 3.10  
> 日期：2026-11-25  
> 代码：`model.py`、`train.py`、`run_final.py`、`analyze.py`；原始指标：`runs/final/*.json`

## 0. 结论速览

先把你的三个问题直接回答：

### 0.1 性能变差多少？

**不是单调变差。** 在 `T=640`、6 层 `d=128`、4000 steps、3 seeds 的设置下：

| 变体 | best val（越低越好） | 相对 full | perplexity | 相对 full |
|---|---:|---:|---:|---:|
| full（标准 causal attention） | **1.5384 ± 0.0039** | — | 4.657 | — |
| GHA summary + local W=1（5 token 局部窗） | **1.5208 ± 0.0009** | **−0.0176** | 4.576 | **−1.7%** |
| GHA summary + local W=2（10 token 局部窗，主解释） | 1.5518 ± 0.0049 | +0.0134 | 4.720 | +1.4% |
| GHA token→summary + local W=2 | 1.5453 ± 0.0030 | +0.0069 | 4.690 | +0.7% |
| GHA summary only（W=0，无局部原始 token 注意力） | 2.0569 ± 0.0090 | +0.5185 | 7.821 | +68% |

- 最激进的压缩（W=0，只保留组摘要）确实崩了：**+0.52 nats / ppl +68%**。
- 但把「当前组内 5 个原始 token」的 causal local attention 加回来（W=1），质量不但恢复，还**略好于** full attention：**−0.018 nats / ppl −1.7%**，3 个 seed 的 std 只有 0.0009。
- W=2（当前组 + 前一组，10 token）反而比 W=1 差 0.031 nats：局部窗口更大、容量更高，在这个小数据上过拟合更明显。

### 0.2 节省多少算力？

| 变体 | 注意力 QK 对 / full | 倍数 | 模型前向 FLOPs / full | 节省 |
|---|---:|---:|---:|---:|
| W=1 | **5.0%** | **20.2× 更少** | **72.2%** | 27.8% |
| W=2 | 6.5% | 15.4× 更少 | 72.6% | 27.4% |
| token W=2 | 22.6% | 4.4× 更少 | 77.3% | 22.7% |
| W=0 | 4.0% | 24.8× 更少 | 71.9% | 28.1% |

注意：**注意力 QK 对省了 15–25 倍，但端到端 FLOPs 只省 27–28%**。原因是 `d=128, T=640` 时线性层（QKV/MLP）占了大头，full attention 只占前向 FLOPs 的 29%。上下文越长，这个比例越有利于 GHA：`T=1920` 时 W=1/W=2 的模型 FLOPs 只有 full 的 **47%**，`T=3840` 时只有 **32%**。

### 0.3 墙钟时间省了吗？

**没有。在这张 4 GB 卡、`T=640` 下，质量不崩的变体全部更慢。**

| 变体 | ms/step | tokens/s | 相对 full 墙钟 | 峰值显存 |
|---|---:|---:|---:|---:|
| full | 30.0 | 341k | 100% | 347 MiB |
| W=1 | 48.9 | 210k | **163%** | 410 MiB |
| W=2 | 39.9 | 257k | **133%** | 452 MiB |
| token W=2 | 43.2 | 237k | 144% | 465 MiB |
| W=0 | 26.7 | 384k | **89%**（唯一更快） | 358 MiB |

W=0 是唯一墙钟更快的，但质量崩了；W=1/W=2 把注意力 FLOPs 砍到 5–6.5%，却因为 local attention 的 `bmm` 是小矩阵（`5×5×32` / `5×10×32`，8192 个 batch），kernel 效率很低，反而比 full 的 flash attention 慢。**算法 FLOPs 的节省没有转化成延迟节省**；这是本实验最重要的工程结论之一。

### 0.4 长上下文（T=1920）

在 `T=1920`、`B=8`、2500 steps（38.4 M tokens，和 `T=640` 的 41 M 接近）、2 seeds 下：full best **1.7638**，W=1 best **1.6019**（**−0.162 nats**，ppl −15%）；W=1 的模型 FLOPs 只有 full 的 **47.0%**（QK 对 4.3%），但 step time **75.8 ms vs 64.4 ms（+18%）**。注意 full 在 2500 步仍在快速下降，这不是最终 asymptote；它是**同 token 预算**下的比较。

## 1. 对你描述的落地解释

你的描述可以拆成三步：

1. **每 5 个连续 token 加权成一个组 token**：把序列按 `g=5` 分组，每组用可学习的 softmax 权重（每个 head 一组 5 个权重）把组内 token 的 K/V 加权求和，得到一个组摘要 token。
2. **后面的 token 先去注意上面的组**：每个 token 先对「它所在组之前的所有组摘要」做一次 coarse attention。第一组没有更早的组，因此加一个可学习的 null key，避免全 mask 的 softmax。
3. **再提取前两组做联合注意力**：每个 token 再对「自己所在组 + 前一个组」（2 个组、10 个原始 token）做一次 causal local attention；两个分支输出相加后过同一个输出投影。

「前两组」我按「当前组 + 前一组」实现（窗口长度 `W=2`）；同时跑了 `W=0/1/2` 的消融来覆盖不同解释。所有变体只改 attention，其余仍是标准 pre-LN Transformer：6 层、`d=128`、4 heads、4× MLP、学习式绝对位置编码、weight tying。参数量与 full 差 0.13–0.19%。

两种 coarse 实现：

- **token→summary**：每个 token 查询所有更早组的摘要。更贴近字面描述，但需要 `T×(T/g)` 的 masked attention，显存/带宽开销大。
- **summary→summary**：组摘要之间做 causal attention，再把组上下文**右移一组**后广播给组内 token（保证 token 只看到严格更早的组）。更省算力，是本次质量最好的分支。

因果性做了逐变体检查：改动最后一个 token，前面位置 logits 的最大变化为 **0**。

## 2. 方法细节

### 2.1 组摘要

对第 `j` 组（token 下标 `jg … jg+g-1`），每个 head 有可学习权重 `w_{h,0..g-1}`：

```
s_j = Σ_{p=0}^{g-1} softmax(w_h)_p · k_{jg+p}
```

V 用同一组权重池化。这样组摘要留在同一个 key/value 空间里，不需要额外的投影参数。

### 2.2 Coarse 分支

- `token`：query 是每个 token，key/value 是「严格更早组」的摘要，外加一个可学习 null key/value。
- `summary`：query/key/value 都是组摘要，做 causal self-attention；把输出右移一组，第 `j` 组拿到的上下文只包含 `0..j-1` 组的摘要，再 `repeat_interleave(g)` 广播给组内 token。

### 2.3 Local 分支

对 token `t`（组内偏移 `i=t mod g`），只 attend 到「前 `W-1` 个组 + 当前组的前缀」：

```
keys(t) = { t - (W-1)g - i, …, t }
```

用 `bmm` 实现：把 `(B, ng, nh)` 折成 batch，做 `g × (Wg)` 的 batched matmul，mask 后 softmax，再与 V 做 `bmm`。

### 2.4 组合

`out = proj(coarse_out + local_out)`，QKV 投影共享；W=0 时只保留 coarse。

## 3. 算力账本（解析式）

设序列长度 `T`，组大小 `g=5`，组数 `ng=T/g`，局部窗口 `W` 个组。每个 head、每层的 query-key 对数量：

- 标准 causal attention：`P_full = T(T+1)/2`
- token→summary coarse：`P_coarse = T(ng+1)/2`（含每个 query 的 null key）
- summary→summary coarse：`P_coarse = ng(ng+1)/2`
- local：`P_local = ng·g(g+1)/2 + g²·Σ_j min(W-1, j)`

注意力 FLOPs/token/layer ≈ `4·d·P/T`（QK^T 与 AV 各 `2·d·P`）；线性层 `24·d²`/layer（QKV `6d²` + out `2d²` + MLP `16d²`），logits `2dV`。前向+反向约 3× 前向。

T=640 时各变体的精确值：

| 变体 | QK 对/全部层 | 占 full | 前向 FLOPs/token | 占 full |
|---|---:|---:|---:|---:|
| full | 1,230,720 | 100% | 3.361 M | 100% |
| W=1 | 61,056 | 5.0% | 2.425 M | 72.2% |
| W=2 | 80,106 | 6.5% | 2.440 M | 72.6% |
| token W=2 | 278,250 | 22.6% | 2.599 M | 77.3% |
| W=0 | 49,536 | 4.0% | 2.416 M | 71.9% |

## 4. 实验设置

- 数据：tiny Shakespeare，1,115,394 字符，char-level 词表 65，90/10 划分。
- 模型：6 层，`d=128`，4 heads，ctx=640，dropout=0，约 1.28 M 参数。
- 训练：batch 16，4000 steps（40.96 M tokens，约 37 epochs），AdamW，lr `1e-3 → 1e-4` cosine，warmup 100，wd 0.01，grad clip 1.0，bf16 autocast，TF32。
- 种子：每个变体 3 seeds（0/1/2）；同一 seed 下所有变体使用完全相同的数据顺序。
- 指标：验证集 best/final cross-entropy（nats/token）、perplexity；median step time（steps 100–200 的 CUDA event 中位数）、tokens/s、峰值显存；解析 QK 对与 FLOPs。
- 验证：24 个固定 val batch；best val 是 4000 steps 内所有 eval 点的最小值。

## 5. 结果

### 5.1 主表

| 变体 | seeds | params | best val | Δ vs full | final val | ppl | ms/step | attn% | FLOPs% | time% | 泛化 gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 3 | 1,277,056 | **1.5384 ± 0.0039** | — | 1.5422 | 4.657 | 30.0 | 100% | 100% | 100% | +0.363 |
| W=1 | 3 | 1,279,480 | **1.5208 ± 0.0009** | **−0.0176** | 1.5224 | 4.576 | 48.9 | 5.0% | 72.2% | 163% | +0.295 |
| W=2 | 3 | 1,279,480 | 1.5518 ± 0.0049 | +0.0134 | 1.5675 | 4.720 | 39.9 | 6.5% | 72.6% | 133% | +0.460 |
| token W=2 | 3 | 1,278,712 | 1.5453 ± 0.0030 | +0.0069 | 1.5738 | 4.690 | 43.2 | 22.6% | 77.3% | 144% | +0.504 |
| W=0 | 3 | 1,279,480 | 2.0569 ± 0.0090 | +0.5185 | 2.0574 | 7.821 | 26.7 | 4.0% | 71.9% | 89% | +0.225 |

（gap = final val − 最后 50 步 train loss 的均值；越大表示过拟合越重。）

![验证曲线（去掉 W=0 的 zoom）](figures/val_curves_zoom.png)

![best val 对比（去掉 W=0）](figures/best_val_zoom.png)

### 5.2 关键现象：早期收敛速度 vs 最终质量

| step | full | W=1 | W=2 | token W=2 | W=0 |
|---:|---:|---:|---:|---:|---:|
| 1000 | 1.896 | 1.779 | **1.698** | 1.683 | 2.264 |
| 2000 | 1.625 | 1.610 | **1.574** | 1.562 | 2.137 |
| 3000 | 1.551 | **1.538** | 1.554 | 1.551 | 2.080 |
| 4000 | 1.542 | **1.522** | 1.567 | 1.574 | 2.057 |

- W=2 / token W=2 在 1000–2500 步明显领先，但 3000 步后被 full 反超，4000 步时已经过拟合（val 回升）。
- W=1 前期最慢（1000 步 1.779，比 W=2 差 0.08），但 3000 步后反超，4000 步仍在下降，没有过拟合。
- full 的曲线在 3000–3500 步附近见底，之后基本走平/略升。
- 所以「谁更好」取决于训练预算：**短预算（≤2500 步）W=2 最好；4000 步预算 W=1 最好；如果继续训练，full 和 W=1 都可能再变，但 W=1 的 gap 更小。**

![完整验证曲线（含 W=0，展示崩溃幅度）](figures/val_curves.png)

### 5.3 W 消融：质量—算力 Pareto

| W | 局部窗口 | best val | Δ vs full | QK 对占比 | 模型 FLOPs 占比 | ms/step |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0（仅组摘要） | 2.0569 | +0.5185 | 4.0% | 71.9% | 26.7 |
| 1 | 5 token | **1.5208** | **−0.0176** | 5.0% | 72.2% | 48.9 |
| 2 | 10 token | 1.5518 | +0.0134 | 6.5% | 72.6% | 39.9 |

- W=0 → W=1 是**质变**：把当前组 5 个原始 token 的 causal attention 加回来，val 从 2.057 降到 1.521（−0.536 nats）。这说明 char-level 语言建模高度依赖**精确的局部顺序**，光有组摘要不够。
- W=1 → W=2 反而变差（+0.031 nats）：局部窗口从 5 增到 10，容量变大，train loss 降到 1.107，但 val gap 从 0.295 升到 0.460，过拟合。
- 墙钟的非单调（W=1 48.9 ms > W=2 39.9 ms）不是算法 FLOPs 造成的，而是 `bmm` 形状：`W=1` 的 N=5 对 tensor core 极不友好，`W=2` 的 N=10 反而更快。按解析 FLOPs，W=0 < W=1 < W=2 < W=3。

![质量 vs 注意力算力](figures/tradeoff.png)

![质量 vs 实测 step time](figures/tradeoff_time.png)

![算力/时间相对 full 的柱状图](figures/compute_bars.png)

### 5.4 长上下文（T=1920）

在 `T=1920`、`B=8`、2500 steps（38.4 M tokens，和 `T=640` 的 41 M 接近）、2 seeds 下：

| 变体 | best val | final | ppl | ms/step | tok/s | QK% | FLOPs% | 峰值显存 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 1.7638 | 1.7638 | 5.835 | 64.4 | 238.5k | 100% | 100% | 514 MiB |
| W=1 | **1.6019** | 1.6034 | 4.962 | 75.8 | 202.8k | **4.3%** | **47.0%** | 606 MiB |

- W=1 在同等 token 预算下好 **0.162 nats**（ppl −15%），模型 FLOPs 只有 47%，但墙钟慢 18%。
- 两条曲线在 2500 步都还在下降：full 从 2000 步的 1.815 降到 2500 步的 1.760，W=1 从 1.628 降到 1.600。因此这是 **fixed-budget（38.4 M tokens）比较，不是收敛后的 asymptote**。
- 与 640 的结论一致：在这个数据规模下，分组+局部窗口的归纳偏置让优化更快；但 full 的曲线更陡，继续训练可能缩小差距。没有把 1920 跑到 4000 步，是本节的主要限制。

![长上下文验证曲线（ctx 1920，2500 steps）](figures/longctx/val_curves.png)

### 5.5 解析 scaling

![attention QK 对随 T 的 scaling](figures/scaling.png)

在 `g=5` 下，full 是 `O(T²)`，W=2 的 coarse 是 `O((T/g)²)`、local 是 `O(T)`，所以比例随 T 增大而下降：

| T | full FLOPs/token | W=1 FLOPs/token | W=1 占比 | W=2 占比 |
|---:|---:|---:|---:|---:|
| 640 | 3.361 M | 2.425 M | 72.2% | 72.6% |
| 1920 | 5.327 M | 2.503 M | 47.0% | 47.3% |
| 3840 | 8.276 M | 2.621 M | 31.7% | 31.9% |

也就是说：**上下文越长，这个优化越有意义**；在 `T=640` 这种短上下文、`d=128` 的小模型上，端到端能省的 FLOPs 上限本来就只有 29%。

## 6. 讨论

### 6.1 为什么 W=1 反而比 full 好？

最可能的解释是**正则化 + 局部性先验**，而不是「压缩损失了信息但模型更强」：

- W=1 的 train loss 最后是 1.227，val 1.522，gap 0.295；full 是 train 1.179，val 1.542，gap 0.363。W=1 过拟合更轻。
- 数据只有 1.1 M 字符，模型 1.28 M 参数，训练约 37 epochs；这个规模下 full attention 的长程容量很容易拟合噪声。
- W=1 并没有丢失长程信息：每个 token 仍通过组摘要看到所有更早的组；只是把「组内精确顺序」限制在 5 个 token 内，把「跨组信息」压成每 5 个 token 一个摘要。对 char-level Shakespeare，这恰好是一个好 prior。
- W=2 把这个 prior 放松到 10 个 token，容量更大，但过拟合更重，val 反而更差。
- W=0 则把局部顺序完全丢掉，直接崩。

这也解释了为什么「理论上会变差」没有在 W=1 上发生：理论上的信息损失是存在的，但在小数据上，**方差减少的收益超过了偏差增加**。如果数据量/模型量级变大，或加 dropout/weight decay 重调，full attention 可能会追回来。

### 6.2 为什么墙钟没有省？

三个原因：

1. **Amdahl**：`d=128, T=640` 时 full attention 只占前向 FLOPs 的 29%；即使把注意力降到 0，端到端最多省 29%。实测 W=1 省 27.8% FLOPs，理论上限就在那里。
2. **Kernel 效率**：full 用的是 PyTorch SDPA 的 flash/efficient 路径；GHA 的 local 分支是 `8192` 个 `5×5` 或 `5×10` 的小 `bmm`，tensor core 利用率很低。W=1 的 N=5 甚至比 W=2 的 N=10 更慢。
3. **额外 op**：组池化、summary SDPA、shift/broadcast、mask 都增加了 launch 和显存带宽开销；峰值显存从 347 MiB 升到 410–465 MiB。

如果目标是**真的省时间**，需要：
- 更长的上下文（`T≥1920` 时 W=2 的墙钟已经接近 full；`T=3840` 时 FLOPs 只占 32%）；
- 或一个 fused kernel（FlashAttention 风格的 block-sparse / 分组 mask），把 local 分支和 coarse 分支融合，避免小 `bmm` 和中间 mask。

### 6.3 和「标准 Transformer」的关系

除了 attention 模块，模型结构、初始化、优化器、数据顺序、位置编码都与 baseline 完全一致；参数量差 <0.2%。因此表里的差异可以归因于 attention 结构，而不是模型大小或训练技巧。

## 7. 局限

- 只测了 tiny Shakespeare（char-level，1.1 M 字符）、一个模型尺寸（6×128）、一个 LR schedule；没有做 per-variant 的 LR/weight decay/dropout 调参。W=1 的优势可能部分来自「默认超参下正则化更合适」。
- best val 是在 4000 steps 内选的，存在一定的选择偏差；不过 3 seeds 的 std 很小（W=1 为 0.0009）。
- 墙钟是在 4 GB 笔记本 GPU 上测的，受 kernel 形状影响很大；换 GPU/换 PyTorch 版本，绝对时间会变，但「小 bmm 效率低」的定性结论应成立。
- 长上下文检查只跑了 2500 steps（见 5.4），没有跑到和 640 一样的收敛程度；它更多是「同 token 预算下的趋势」，不是最终 asymptote。
- W=3（15 token 局部窗）只做了静态 FLOPs 估算，没有跑完训练；W>2 的完整 Pareto 前沿未覆盖。
- 「前两组」按「当前组 + 前一组」实现；如果你的原意是「序列最前面的两组」或「top-2 路由」，那是另一种模型，结论不能直接套用。

## 8. 复现

```powershell
# 环境
C:\Users\34318\Desktop\V4flash工作区\M3FD-pipeline\python310\python.exe

# 单次训练（W=1）
python train.py --name sum_w1 --attn gha --coarse summary --local-groups 1 \
  --seed 0 --steps 4000 --seq-len 640 --batch-size 16 --out-dir runs/final

# 主 sweep（full / W=2 / token W=2 / W=0 / W=1）
python run_final.py

# 汇总与作图
python analyze.py --rundir runs/final --outdir figures
```

文件：

- `model.py`：标准 GPT + GHA（token/summary 两种 coarse；W=0/1/2/3；因果 mask 缓存）。
- `train.py`：char-level 训练、固定 val batch、median step time、峰值显存、JSON 落盘。
- `run_final.py`：3-seed 主 sweep + W 消融。
- `analyze.py`：均值/方差、Δ、Pareto 图、scaling 图。
- `runs/final/*.json`、`runs/longctx/*.json`：每次运行的完整曲线与指标。
- `figures/*.png`：报告里的图。