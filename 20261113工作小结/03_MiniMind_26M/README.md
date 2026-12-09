# 小模型对照（与 MiniMind2-Small 同数据同规模）

目的：在与 MiniMind2-Small **完全相同的数据、分词器、参数量**下，验证三处优化
      ① r×d 语义矩阵  ② 多维注意力  ③ 残差读出

## 一、已确证的事实（2026-10-21）

### 1. 对齐配置（照抄官方 README 的表）
```
| Model Name      | params | len_vocab | rope_theta | n_layers | d_model | kv_heads | q_heads |
| MiniMind2-Small | 26M    | 6400      | 1e6        | 8        | 512     | 2        | 8       |
```
我们的 r 模型：d=512, 8 层, 8 头, GQA(2 KV), head_dim=64, SwiGLU(1408),
vocab=6400, RoPE theta=1e6, RMSNorm eps=1e-5, 权重绑定。
参数量：r=1 **25,840,640**（+0.04%）· r=2 25,867,777 · r=4 **25,946,627**（+0.41%）

### 2. 基线数字（重要）
- HuggingFace 上的 `MiniMind2-Small` 是 **SFT/chat 模型**，不是预训练模型。
  实测：对纯文本每步都预测 eos(2)，真实 token 平均概率 5.25e-4，ppl 8 万级。
  **不能当预训练基线。**
- 真正的预训练基线是 ModelScope `gongjy/MiniMind2-Pytorch` 里的 `pretrain_512.pth`。
  参数 29,106,688（25.83M + 独立 lm_head 3.28M），HF 兼容键名。
- **官方 README 里公开的下游分数（SFT 之后）**：C-Eval 26.37 / CMMLU 24.97 /
  ACLUE 25.39 / TMMLU+ 24.63（26M 参数）。预训练耗时约 1.1 小时。

### 3. 验证集划分的坑（已修正）
`pretrain_t2t_mini.jsonl` **尾部是英文多选题数据**（MMLU/CEval 风格），与主体分布不同。
早期按"取最后 2000 篇"做验证集，导致基线 ppl 虚高到 1366（同一模型在训练集头部 ppl 仅 14.4）。
**已改为随机划分**（seed=1234）：训练 342,255,754 token，验证 548,294 token（2000 篇）。

## 二、官方基线（随机验证集，50K token）
| 指标 | pretrain_512.pth |
|---|---|
| val_loss | 2.9734 |
| **ppl** | **19.56** |
| top-1 | 44.18% |
| top-5 | 65.89% |

## 三、我们的训练设置
```
r=4, d=512, 8 层, 8 头, GQA(2KV), hd=64, SwiGLU 1408, vocab 6400
B=4, L=128, accum=8 → 4096 token/步
lr 1e-3, wd 0.1, warmup 2% + cosine, AdamW(betas 0.9,0.95), bf16 autocast
预算 171,000,000 token（0.5 epoch）
```
加速：bf16 autocast + TF32 + SDPA + fused AdamW（torch.compile 在 Windows 无 triton，不可用）
实测：r=4 → 2.98 ktok/s，1.93 GB；r=1 → 18.6 ktok/s，0.79 GB

## 四、注意力归一化：除以 r（已改）
聚合后对 j 求和的总权重是 r（r 个通道各归一化为 1），所以除以 r 才是对 (t,j) 的真加权平均。
嵌套初始化实测 ‖out‖：不除 2.14/4.77，÷√r 1.51/2.38，**÷r 1.07/1.19** ⇒ ÷r 与 r 无关。
实测 r=4 时 attn 输出范数：div_r 52.92 / sqrt 105.83 / none 211.66（比值 0.5 / 0.25 ✓）

## 五、文件
```
data/  pretrain_t2t_mini.jsonl (1241 MB, ModelScope 官方)
       mm_train2.npy (342,255,754 token, uint16)   mm_val2.npy (548,294 token)
       minimind2_small_baseline/ (HF SFT 模型，仅作参考，不是基线)
       pretrain_512.pth (55.5 MB, 真正的预训练基线)
       baseline_scores2.json
code/  smallmodel.py (r×d + 多维注意力 + 残差读出)
       eval_baseline.py (手工 Llama 前向，无 transformers 依赖)
       build_tokens.py  dl_minimind.py  bench.py
logs/  r4_26M.log
results/ r4_26M.jsonl
ckpt/  r4_26M.pt
```
## 六、r=4 正式结果（2026-10-22 04:12 完成）

### 训练
```
r=4 · 25,946,627 参数 · d=512 · 8 层 · 8 头 · GQA(2KV) · hd=64 · SwiGLU 1408 · vocab 6400
数据 342,255,754 token（官方 mini 集，官方 BPE-6400）；预算 170,999,808 token（0.5 epoch）
B=4 · L=128 · accum=8 → 4096 token/步 · lr 1e-3 · warmup 2% + cosine
13:46:55 → 04:12:10，11 小时 47 分，41748 步
```

### 全量验证集结果（548,224 token，与基线完全同协议）
| 指标 | 我们 r=4 | 官方 pretrain_512 | 差值 |
|---|---|---|---|
| 参数量 | 25,946,627 | 25,829,888 | +116,739（**+0.45%**） |
| val_loss | **2.3626** | 3.0082 | −0.6456 |
| ppl | **10.62** | 20.25 | **−9.63（−47.6%）** |
| bits/token | **3.409** | 4.340 | **−0.931 bit** |
| top-1 | **50.38%** | 44.11% | **+6.27pp** |
| top-5 | **72.97%** | 65.63% | **+7.34pp** |

### 残差读出最终参数（按用户的 α/β/γ 记法）
```
logits = 得分1 + α(得分2−得分1) + β(得分3−得分2) + γ(得分4−得分3)
w（Σ=1）= [+1.5080, −2.8272, +2.0930, +0.2261]
α = 1 − w1 = −0.5080      ← 首次为负
β = w3 + γ = +2.3192
γ = w4     = +0.2261
gate t = [−1.258, +1.8192, −0.0239]
```
解读：第 1 行 +1.508 主证据、第 2 行 −2.827 强负纠偏、
第 3 行 +2.093 补回、第 4 行 +0.226 微调。
**3 个标量参数（t）换来 47.6% 的 ppl 改善。**

### 评估口径的三个坑（都用过，都会骗人）
1. **HF 上的 `MiniMind2-Small` 是 SFT 模型**，不是预训练模型（每步预测 eos，ppl 8 万级）
2. **jsonl 尾部是英文 MCQ**，用它当验证集会让基线虚高到 1366（同模型在训练集头部 ppl 仅 14.4）
3. **训练日志的 val 只有 1.6 万 token 子集**，和基线全量不可比
   （step 10000 时训练日志 19.43，同协议重测实为 20.93）

### 产物
```
ckpt/r4_26M.pt              最终检查点（step 41748）
results/r4_26M.jsonl        41 个评估点（含 w 轨迹）
data/baseline_full.json     官方基线全量结果
data/ours_r4_full.json      我们全量结果
logs/r4_26M.log             完整训练日志
```

### 关于参数量的更正（重要）
`.pth` 里存了 `lm_head.weight`，看起来基线是 29,106,688 参数。
实测 **`lm_head.weight` 与 `model.embed_tokens.weight` 逐元素完全相同（最大绝对差 0.0）**
⇒ 预训练时就是权重绑定，那 3,276,800 个参数是**重复保存的一份拷贝**，不是额外可训练参数。
因此正确口径：**基线 25,829,888 vs 我们 25,946,627，我们只多 116,739（+0.45%）**。
评估脚本读的是同一套权重，结果不受影响。
## 七、全量数据集（2026-10-22 05:39 就绪）

```
pretrain_t2t.jsonl      7,892 MB    8,468,827 篇    32.44 亿字符
→ full_train.bin        4,564.8 MB  2,282,377,544 token  (uint16, 流式写入)
→ full_val.bin              7.3 MB      3,631,677 token  (最后 4000 篇)
```

是 mini 集的 **6.7 倍**。训练脚本已支持 `--data full`（memmap 直读 .bin，不载入内存）。

**注意**：全量 1 epoch = 22.8 亿 token，r=4 要 8.8 天，因此必须用**固定 token 预算**
而不是按 epoch 跑。

### 分词踩的坑
初版 `build_tokens.py` 会把所有文本读进内存、并攒 1690 万个 numpy 小数组，
到 340 万篇时占用 10.9 GB 且碎片化，速度从 0.115 ms/篇掉到 3.57 ms/篇（30 倍）。
**改用 `build_tokens_stream.py`**：逐批 `tofile` 追加、不持有大数组，
846 万篇全程匀速，44 分钟跑完。以后处理大语料一律用这个。
## 八、三方对比与归因（2026-10-22 09:26）

全部在同一份随机验证集（548,224 token，`mm_val2.npy`）、同一 L=128 分块、同一 top-k 统计下测得。

| 模型 | 参数量 | ppl | bits/token | top-1 | top-5 |
|---|---|---|---|---|---|
| 官方 MiniMind2-Small pretrain（2025-02 权重） | 25,829,888 | 20.25 | 4.340 | 44.11% | 65.63% |
| 我们 r=1（171M token） | 25,840,640 | 10.93 | 3.450 | 50.06% | 72.59% |
| 我们 r=4（171M token） | 25,946,627 | **10.62** | **3.409** | **50.38%** | **72.97%** |

### 归因（必须这样拆，不能把功劳全给架构）

```
20.25 --(训练配方, -46.0%)--> 10.93 --(r 架构, -2.8%)--> 10.62
```

| 来源 | ppl 降幅 | 占比 |
|---|---|---|
| 训练配方 | −9.32 | 约 93% |
| r=1 → r=4 架构 | −0.31 | 约 7% |

**教训**：没有 r=1 对照时，"−47.6%" 会被误读成架构贡献；实际上绝大部分来自训练配方
（我们的 lr 1e-3 / warmup 2% / cosine / bf16 / 等效批次 4096，对比他们未公开的配方）。
**任何论文里的"我们的模型更好"，都必须有同配方、同参数量、同 token 的 r=1 对照。**

### r 架构的正面证据（幅度小但完全一致）

42 个评估点逐一对照，r=4 在**全部 42 个点**上优于 r=1：

| step | r=1 | r=4 | r=4 领先 |
|---|---|---|---|
| 10000 | 20.02 | 19.43 | −0.59 |
| 20000 | 16.05 | 15.60 | −0.45 |
| 30000 | 13.22 | 12.92 | −0.30 |
| 41000 | 11.79 | 11.44 | −0.35 |
| 最终（全量验证集） | 10.93 | 10.62 | −0.31 |

### 官方预训练预算的考证
README 的实测表只测了 `pretrain` 与 `sft_mini_512`；`(1 epoch)` 的 Zero 配方
= pretrain 1.1h + sft 1.0h = 2.1h，即**预训练 1 遍**。
FLOP 验证：6·N·T = 6×2.58e7×3.42e8 = 5.3e16，除以 1.1h(3960s) = **13.4 TFLOPS**，
落在 3090（bf16 峰值 71 TFLOPS）的 19% MFU 合理区间 ⇒ 官方预训练约 **342M token**。
## 九、官方训练配方的完整考证（2026-10-22 18:20，决定性）

用 `ghproxy.net` 抓到了官方 master 分支源码，逐项确认（这是之前所有猜测的终结）：

### `trainer/train_pretrain.py` 的默认参数
```python
--data_path            ../dataset/pretrain_t2t_mini.jsonl   ← 官方 26M 用的就是这份
--epochs               2
--batch_size           32
--learning_rate        5e-4
--accumulation_steps   8        => 每优化步 32*8*340 = 87,040 token
--max_seq_len          340      ← 上下文是 340，不是 512！
--grad_clip            1.0
--dtype                bfloat16
--seed                 42
optim = torch.optim.AdamW(model.parameters(), lr=...)   # 默认 betas/wd
```

### `trainer/trainer_utils.py` 的学习率
```python
def get_lr(current_step, total_steps, lr):
    return lr*(0.1 + 0.45*(1 + math.cos(math.pi * current_step / total_steps)))
```
即 **1.0× → 0.1×，没有 warmup**。

### `dataset/lm_dataset.py` 的样本构造（与我们旧做法完全不同）
```python
tokens = tokenizer(text, add_special_tokens=False, max_length=338, truncation=True).input_ids
tokens = [bos] + tokens + [eos]          # bos=1, eos=2
input_ids = tokens + [pad]*(340-len(tokens))   # pad=0
labels = input_ids.clone(); labels[input_ids == pad] = -100
```
**单篇一个样本、补 pad 到 340、pad 位不参与 loss。**

### 关键更正
| 项 | 我之前的错误假设 | 官方真实值 |
|---|---|---|
| 上下文 | 512 | **340** |
| `pretrain_512` 的 512 | 以为是 seq_len | **是 d=512**（README：`*` 为 model dimension） |
| 轮数 | 1 | **2** |
| lr | 1e-3 + warmup 2% | **5e-4，无 warmup** |
| 样本 | 拼接长流、无 BOS | **单篇、BOS+EOS、补 pad** |
| loss | 每 token 都算 | **pad 位 ignore** |

### 官方基线在**官方口径**下的真实成绩（必须用这个当目标）
```
随机 2000 篇（与 mm_val_idx.npy 同一批），非 pad token 426,825，L=340
val_loss 2.7623   ppl 15.84   top1 47.89%   top5 69.15%
```
**之前报的 20.25 是旧口径（拼接流/L=128/全 token 计算），和 15.84 不是同一个指标，作废。**

### 踩过的坑（第二次！）
`build_docs.py` 最初又用"最后 2000 篇"当验证集，正好落在文件尾部的**英文多选题区**，
导致官方模型 ppl 虚高到 1302。改用 `mm_val_idx.npy`（seed=1234 的随机划分）后回到 15.84。
**教训：这个 jsonl 的尾部是 OOD 数据，验证集必须随机抽。**

## 十、完全对齐后的重跑（2026-10-22 18:22 启动）

```
模型   r=4 + 逐行 MLP 偏置（gate/up 各 (r,1408)、down (r,512)）· 26,053,123 参数（+0.86%）
数据   docs_mini.npy (1,268,238 × 340)，62.9% 非 pad
训练   2 epochs · 87,040 token/优化步 · 共 9,908 步 · 862M token 槽位
       lr 5e-4 cosine 1.0→0.1 无 warmup · clip 1.0 · bf16 · 官方 AdamW 默认
批次   B=2, accum=128（显存所限，用累积逼近官方的 32×8）
吞吐   1.73 ktok/s（L=340、B=2、3.2 GB）
预计   ≈138 小时（5.75 天）→ 10-28 早上
接力   r=4 结束后自动启动 r=1（同配方，B=8/accum=32，15.4 ktok/s，约 15.5 小时）
目标   低于官方的 ppl 15.84
```
## 十一、运维手册（2026-10-23 15:25 更新）

### 当前在跑什么
```
r=4 官方对齐训练（official_train.py）
  ckpt : ckpt/r4_aligned.pt        （每 5M token 存一次）
  日志 : logs/r4_aligned.log       （每次评估一行）
  结果 : results/r4_aligned.jsonl  （含 weights / lr / ppl）
  守护 : code/supervise.py（PID 在 logs/supervise.lock）
         → 进程死掉 30 秒后自动 --resume 重启
         → r=4 跑完自动接 r=1（ckpt/r1_aligned.pt）
```

### 进度公式（重要：日志里的 token 是"会话内"计数）
```
绝对 token = ckpt 的 opt_step × 87,040
预算 862M token = 9,908 步
```
因为中断过一次（Windows 更新重启），续训后日志里的 `5.0M/10.0M` 是本次会话内的，
**判断总进度一律看 opt 步数**。

### 怎么快速看进度
```powershell
# 最新 3 行
Get-Content .\logs\r4_aligned.log -Tail 3 -Encoding UTF8
# 看检查点在第几步
$py -c "import torch;ck=torch.load('ckpt/r4_aligned.pt',map_location='cpu');print(ck['opt_step'],ck['best'])"
# 守护状态
Get-Content .\logs\supervise.log -Tail 5 -Encoding UTF8
```

### 如果训练又停了怎么恢复
```powershell
# 1. 看有没有进程
Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'official_train' }
# 2. 没有就重启守护（它会自动 --resume）
Start-Process -FilePath "<venv python>" -ArgumentList "supervise.py" -WorkingDirectory "<code 目录>" -WindowStyle Hidden
```

### 已知的两次事故
| 时间 | 现象 | 原因 | 处理 |
|---|---|---|---|
| 10-23 06:14 | 训练进程消失，stderr 为空 | **Windows 更新强制重启**（事件 1074，MoUsoCoreWorker.exe） | 检查点完整，10:36 续训，只丢约 27 分钟 |
| 10-22 18:00 前 | 官方基线 ppl 测成 1302 | 验证集取成文件尾部的**英文 MCQ 区** | 改用 mm_val_idx.npy 随机划分，回到 15.84 |

**Windows 更新防不住**（写注册表需管理员被拒），所以只能靠 `supervise.py` + 检查点兜底。
真正重启的话守护进程也会被杀，需要人工重新拉起。
## 十二、评测口径的第三个坑：英文文档（2026-10-24 00:35）

### 现象
用全量语料尾部 4000 篇做"谁都没见过"的评测集，官方模型 ppl **1253**，我们的模型只有 14~18。
差 100 倍，明显不合理。

### 根因
1. `pretrain_t2t.jsonl` 和 `pretrain_t2t_mini.jsonl` 的**尾部都是英文/数学 MCQ 区块**
   （样例："What is the value of the autoionization constant of water (Kw) at 25 °C?"）
2. 抽样 5 万篇统计：mini 里"英文为主"的文档占 **7.8%**，全量语料 **7.5%** —— 两者组成相近
3. **但官方 README 明说**：他们的预训练数据是"匠数大模型数据集的**中文部分**" ⇒ **官方没见过英文**
4. 而我们的 mini 训练集**包含英文 MCQ**（尾部那批），所以我们的模型在英文题上 ppl 只有 12.84

⇒ **在英文文档上比较对官方不公平**，必须只比中文文档。

### 修正后的公平对比（同一批 200 篇中文留出文档，官方口径）
| 模型 | 训练 token | 中文留出 ppl |
|---|---|---|
| **官方 pretrain_512** | ~684M | **12.76** |
| 我们 r=1 | 207M | 15.19 |
| 我们 r=4 | 140M | 17.83 |

**官方最好。** 之前的"我们领先"是英文文档拉高了官方的 ppl 造成的假象。

### 结论修正
- **不能再声称"轻松超过官方"**。在公平口径下，我们的模型（训练量只有官方的 20~30%）还落后。
- 唯一有意义的对撞要等 **r=1 跑满 862M**（与官方 684M 同量级），那时才能回答"r 架构值不值"。
- 数据组成差异（英文比例、尾部 MCQ 区块）必须写进任何报告。

### 新增文件
```
data/docs_mini_val_zh.npy   中文为主的留出文档（1728 篇，取 200 篇评测）
data/docs_full_val.npy      全量语料尾部 4000 篇（英文/数学为主，仅作 OOD 参考）
code/eval_all.py            三模型统一评测
code/compare_protocols.py   同 token / 同算力 / 收敛 三口径对比
```
## 十三、对齐后的最终目标与已确认结论（2026-10-24 12:40）

### 已确认：官方 ppl 的"真值"取决于评测集
| 评测集 | 官方 ppl |
|---|---|
| 中英混合留出 2000 篇 | 15.84 |
| 纯中文留出 200 篇 | **12.76** |
| 训练见过 200 篇 | 11.27 |

**用户裁定**：以 **12.76**（纯中文留出）作为官方参照。中英混合口径会把官方不擅长的英文算进去，
而官方训练数据只用"匠数数据集的中文部分"，属其自身选择，不作为主要判据。

### 已确认：r=1 在同训练量下优于官方
| 模型 | 训练量 | 中文留出 ppl |
|---|---|---|
| 官方 | 684M | 12.76 |
| **我们 r=1** | 684M（step 7859） | **≈10.68**（按自身曲线折算） |
| 我们 r=1 最终 | 882M | **10.34**（实测） |

差距约 **16~19%**。用户裁定：其中约 2 ppl 可归因于**数据版本差异**
（官方 2025-02 版 vs 我们 2026-04 版，我们的训练集与验证集同版本，官方跨版本），
这个量级可以接受，不视为模型结构的功劳。

### r=4 的目标（用户设定）
1. **ppl 必须 < 10**
2. **至少不能比 r=1 的 8.73 差** —— 否则 r 架构在本尺度上无理由存在
3. 参考：r=4 每 token 算力是 r=1 的 5.32 倍、实测墙钟 8.5 倍

用户的预期：这次 block 深度从 2 增到 8、语料从 77M 增到 486M 字符，
r 的优势应该比旧实验更明显。

### r=4 续训
```
从 ckpt/r4_aligned.pt（step 1609 = 140.0M token，best ppl 15.67）续起
目标 9908 步 = 862M token · B=2×accum=128 · 守护 guard_r4
预计 111 小时（10-29 凌晨）
```
## 十四、更正：官方与我们的训练量其实完全相同（2026-10-24 12:46）

### 我之前算错了
曾报"官方 ~684M token、我们 r=1 882M ⇒ 多训 29%"，**错误**。
684M 用的是"拼接流无 pad"的记账（2 × 342M）；而官方格式是**单篇补 pad 到 340**，记账应为：

```
docs = 1,268,238  ·  batch 32 × accum 8 = 256 篇/步  ·  L = 340
每步 token = 256 × 340 = 87,040
每 epoch 步数 = 1,268,238 ÷ 256 = 4,954
epochs = 2  ⇒  总步数 9,908  ⇒  slot token = 862M
其中非 pad 真实内容 ≈ 542M（每 epoch 271M）
```

### 实际对照
| | slot token | 步数 | 相对官方 |
|---|---|---|---|
| 官方 pretrain_512 | 862M | 9,908 | 1.00× |
| 我们 r=1（最终） | 882M | 10,134 | **1.02×** |
| 我们 r=4（目标） | 862M | 9,908 | **1.00×** |

**⇒ r=1 与官方是几乎严格同训练量（差 2.3%），不需要任何折算。**

### 因此结论加强
同数据、同配方、同步数（9,908 步 / 862M slot）下：
**r=1 中文留出 ppl 10.34 vs 官方 12.76，好 19%。**
其中约 2 ppl 仍可归因于数据版本差异（我们训练/验证同版本，官方跨版本），其余是结构改进
（逐行 MLP 偏置 + q/k/v 偏置 + B 混行 + row_emb，共 +37,376 参数 = +0.14%）。

### r=1 的 2.3% 超跑原因
`official_train.py` 的续训逻辑从 ckpt 的 `opt_step` 继续，但 epoch 循环从 `ck['epoch']` 重新开始，
导致多跑了已完成的步数。**已修复**：加入 `if opt_step >= total_opt: break`。