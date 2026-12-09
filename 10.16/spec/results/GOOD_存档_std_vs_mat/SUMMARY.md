# GOOD 存档：std vs 矩阵版（跨行注意力 + 三维 MLP）

> 存档时间：2026-10-16
> **可信度声明：单种子、仅 1 次运行。幅度（val −0.0168）较小，在做多种子复核前不应当作定论。**

## 一句话结论

在**修正了位置编码、把词表提到 2000、并训练到 60M token（4.08 遍语料）**之后，
r=4 的矩阵版（跨行注意力 + 三维 MLP + 逐行 RMSNorm + 逐行 RoPE）
**首次全面略优于普通单头 transformer**，但代价是 **2.7 倍**算力。

## 主表

| 配置 | r | 参数量 | val_loss | ppl | top-1 | top-5 | 训练/验证差 | 耗时 | 吞吐 |
|---|---|---|---|---|---|---|---|---|---|
| **std**（普通 transformer） | 1 | 2,874,880 | 4.6243 | 101.93 | 28.31% | 40.35% | -0.4261 | 11.2 分 | 5.36M tok/min |
| **mat_r4_3d** | 4 | 2,900,992 | **4.6075** | **100.24** | **29.22%** | **40.82%** | -0.4319 | 31.4 分 | 1.91M tok/min |

**矩阵版相对 std：val -0.0168、ppl -1.70、top-1 +0.91pp、top-5 +0.47pp、耗时 ×2.8**

## 交叉点（最关键证据）

按 token 逐档比较 val_loss（矩阵版 − std，负 = 矩阵版更好）：

- 1.0M ~ 10.2M token：矩阵版**更差**（最多 +0.13）
- **首次反超：11.3M token**
- 此后 50 个可比检查点中，**48 个矩阵版更好、11 个更差**

## 完整配置

```json
{
 "d": 256,
 "blocks": 3,
 "heads": 1,
 "位置编码": "RoPE，按 r 维的每一行各自加（r=1 时与标准单头注意力逐元素相等，相对差 1.2e-07）",
 "vocab": 2000,
 "unk_占比_验证集": "12.48%",
 "batch": 16,
 "block_len": 128,
 "tokens": 59998208,
 "steps": 29296,
 "语料": "poetry_train.csv（388,599 首 / 14,341,836 字），4.08 遍",
 "优化器": "AdamW(lr 1.5e-3, betas 0.9/0.95, wd 0.1)",
 "seed": 0,
 "早停": "val 连续 6 个检查点不改善（实际两者都跑满，未触发）",
 "过拟合判据": "train_loss - val_loss < 0 表示尚未过拟合"
}
```

## 复现命令

```powershell
$py = "C:\Users\34318\Desktop\V4flash工作区\M3FD-pipeline\.venv-tardal\Scripts\python.exe"
Set-Location "C:\Users\34318\Desktop\embedding is all you need"

# std
& $py -u 人工队\train\train_long.py --kind std --blocks 3 --tokens 60000000 `
    --vocab 2000 --batch 16 --eval-every 500 --patience 6

# 矩阵版
& $py -u 人工队\train\train_long.py --kind mat --mlp 3d --r 4 --blocks 3 `
    --tokens 60000000 --vocab 2000 --batch 16 --eval-every 500 --patience 6
```

## 重要限制

1. **单种子**，需要 3 种子复核。
2. **慢 2.7 倍**：同样 31 分钟 std 能训约 160M token。按墙钟算矩阵版目前不划算。
3. **语料只有 14.3M 字**，60M token 已 4 遍。std 若继续训练**大概率会过拟合**，所以这组对照的"上限"由语料量决定，不是模型能力。

## 文件

| 文件 | 内容 |
|---|---|
| `metrics.json` | 完整指标 + 逐检查点曲线数据 |
| `train_long.jsonl` | 原始逐条记录 |
| `curve_std_vs_mat.png` / `.svg` | 训练曲线 |
