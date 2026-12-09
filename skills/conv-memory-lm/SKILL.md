---
name: conv-memory-lm
description: 训练与调优 "激活码当卷积核 + 记忆图" 的 ConvMemory 语言模型（残差流只放 n×n 激活码，记忆矩阵 M1 是图像，读出用 M2），包含参数配平公式、Toeplitz GEMM 读出、CUDA graph 加速、MiniPile/OpenWebText 数据流程，以及在 5.5M 参数上验证过的分配结论。
---

# ConvMemory LM：架构、配平、加速

## 什么时候用这个 skill

- 要训练 / 复现 "小激活码 + 卷积记忆" 架构的语言模型；
- 要在固定参数预算下把参数从注意力挪给记忆模块，并判断拐点；
- 记忆模块的卷积读出太慢（每 token 一次 unfold+bmm 或 conv2d dgrad 占 70%）；
- 想把单步训练时间压到 GPU-bound（CUDA graph）。

## 架构（一句话）

残差流维度 d = n²（激活码是 n×n）；每层：因果注意力 → LayerNorm → **激活码当卷积核**扫描
记忆图 M1 (m×m, stride 非 1) 得响应图 s×s → GELU → 可选零初始化 1×1 conv latent MLP →
读出核 M2 (r×r) 卷回 n×n → 乘 gamma 加回残差。

几何关系（必须记住）：

    s = ⌊(m − n) / stride⌋ + 1        # 响应图边长
    r = s − n + 1                     # 读出核边长，必须 ≥ 1，所以 stride ≤ (m−n)/(n−1)

每 token 每层乘加：`n²s² + r²n²`；每层记忆参数：`m² + r²`；每层注意力参数：`4d²`。

**关键洞察**：m 增大时同步增大 stride 可以保持 s 不变，于是记忆参数按 m² 涨、算力几乎不变。
这是"给记忆加参数不花算力"的唯一正确姿势。

## 参数配平

总参数（byte 级 vocab 256，block 64，L 层）：

    P = 320·d + L·4d² + (2L+1)·d + L + 2 + L·(m² + r²) + 13L·(latent)

给定目标 P 后，先定 d=n²（n 取平方数），注意力自动是 L·4n⁴，剩下的全给 L·(m²+r²)，
再按 "m/stride ≈ 常数 → s 固定" 去解 m 和 stride。经验：**让 r ≈ n（读出核和激活码同尺寸）**
是自然工作点，即 stride ≈ 9n/(2n−2) ≈ 4.5（n=20 时 4~5）。

## 已验证的分配结论（MiniPile, 20k 步, ~5.58M 参数, 单种子）

| 记忆占比 | n | L | m | stride | s | r | val |
|---|---|---|---|---|---|---|---|
| 5.8% | 20 | 8 | 200 | 4 | 46 | 27 | 1.5405 |
| 12.1% | 20 | 8 | 300 | 6 | 47 | 28 | 1.5283 |
| 32.6% | 19 | 7 | 509 | 10 | 50 | 32 | 1.4960 |
| 52.9% | 18 | 6 | 700 | 11 | 63 | 46 | 1.4847 |
| **79.5%** | **14** | **7** | **794** | **12** | **66** | **53** | **1.4736** |
| 90.2% | 12 | 6 | 914 | 11 | 83 | 72 | 1.4950 |

- 同参数 FFN 对照：1.5105（d=240, L=8, hidden=952）。
- 单调改善到 ~80%，再往上（90%）因为激活码只有 144 维而回落。
- 注意：这些点同时改了 n/L/m/stride，只能算观察，不是隔离的单变量结论；均需多 seed。

## 性能：必须做的三件事

### 1) 读出用 Toeplitz GEMM，别用 unfold+bmm 或 conv2d 的 dgrad

每 token 一次 unfold+bmm（768 个小 GEMV）或 cuDNN 的 grouped dgrad 都会吃掉 70% 时间。
把 r×r 权重展开成 [s², n²] 矩阵，读出就是一次 GEMM：

```python
# 初始化时建一次索引
a, b, i, j = (torch.arange(x) for x in (r, r, n, n))
rows = ((a[:,None,None,None] + i[None,None,:,None]) * s
        + (b[None,:,None,None] + j[None,None,None,:]))
cols = (i[None,None,:,None] * n + j[None,None,None,:]).expand_as(rows)
idx = (rows * (n*n) + cols).reshape(-1)          # register_buffer(..., persistent=False)

# 前向
T = torch.zeros(s*s, n*n, device=h.device, dtype=h.dtype)
T.view(-1)[idx] = w.reshape(-1,1).expand(-1, n*n).reshape(-1).to(h.dtype)
out = (h.reshape(BT, s*s) @ T).reshape(BT, 1, n, n)
```

数值上与 conv2d 完全等价（float64 下 out/grad 差 0.0）。实测：读出前向+反向 5.21 ms → 0.45 ms。

### 2) fused AdamW + 关闭逐 step 同步

`torch.optim.AdamW(..., fused=True)`（约 10%），日志每 200 步一次即可，避免 `.item()` 抖动。

### 3) CUDA graph（最大的一档，约 2.7×）

eager 时 GPU 只忙 6 ms、墙钟 18 ms —— 瓶颈是 CPU 发指令。整步捕获后墙钟 7.8 ms。

要点：
- 用 **bf16**（不需要 GradScaler，捕获才干净）；bf16 本身不比 fp16 快，但图捕获需要它。
- optimizer 必须 `capturable=True`。
- **学习率要用张量**（`lr=torch.tensor(...)`，每步 `lr.fill_(schedule)`），否则图里固化常量，cosine 退火失效。
- 静态输入 buffer：`x_static.copy_(batch)` 再 `graph.replay()`。
- 捕获不执行 kernel，**捕获完要 replay 一次再读 loss**，否则第一步 log 出 0。
- eval 放在图外跑（eager），每 1000 步一次。

完整实现见 `reference/cuda_graph_step.py`。

## 数据流程

- MiniPile：`JeanKaddour/minipile`，12 个 parquet (~3.18GB) → 5.5GB byte 语料。
  国内下载：先 `curl -sI` 拿 hf-mirror 的 302 Location，再直连 CDN（15 MB/s）；不要走默认代理。
- 转 byte：pyarrow 逐 batch 读 `text` 列，UTF-8 编码后拼接，文档间加 `\n\n`。
- 加载：`torch.frombuffer(bytearray(raw), dtype=torch.uint8).clone()`，5.5GB 在 90GB 内存机器上没问题。

## 环境（Ubuntu + 4090 实战）

```bash
# 机器常有预装 conda 环境，先找 torch
ls /usr/local/miniconda3/envs/*/bin/python
/usr/local/miniconda3/envs/py312/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# 缺 pyarrow 就单独装，别重装 torch（CUDA 依赖 4-6GB）
pip install pyarrow -i https://mirrors.aliyun.com/pypi/simple/
```

**大坑**：云主机常预置 `HTTP_PROXY=mihomo...`，会让大文件下载卡在 0%。
用 `env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy` 或 `curl --noproxy '*'`。

## 训练命令

```bash
python -u train.py --model_type memory --n 14 --m 794 --stride 12 \
  --num_layers 7 --n_head 7 --latent_mult 4 --micro_batch 12 --no_checkpoint \
  --cuda_graph --fused_adam \
  --train_file /root/data/minipile_train.bin --val_file /root/data/minipile_val.bin \
  --max_steps 20000 --lr 1e-3 --min_lr 1e-5 --warmup 500 \
  --eval_interval 1000 --eval_iters 20 --run_name myrun
```

约 2.6 分钟 / 20k 步（768 token/步）。

## 验证清单

- 改读出实现后：float64 下对比 conv2d 的 out 和两个梯度，差应为 0。
- 开 CUDA graph 后：与 eager 跑 400 步对比 val（应在噪声内），确认 step 0 的 loss 不是 0。
- 报结论前：至少 3 seed，并注明"同时改了哪些变量"。
