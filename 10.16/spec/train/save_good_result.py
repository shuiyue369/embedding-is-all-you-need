# -*- coding: utf-8 -*-
"""把 std vs 矩阵版 这组"好结果"固化成独立存档。

产出：
  results/GOOD_存档_std_vs_mat/          <- 目录
      SUMMARY.md       中文结论 + 完整配置 + 复现命令
      metrics.json     两组的最终指标与逐检查点曲线
      train_long.jsonl 原始逐条记录（复制）
      curve_std_vs_mat.png
"""
import json
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "results", "train_long.jsonl")
DST = os.path.join(ROOT, "results", "GOOD_存档_std_vs_mat")
os.makedirs(DST, exist_ok=True)

rows = [json.loads(l) for l in open(SRC, encoding="utf-8") if l.strip()]
std = [z for z in rows if z["tag"] == "std"]
mat = [z for z in rows if z["tag"] != "std"]
a, b = std[-1], mat[-1]


def series(g):
    return [{"tokens": z["tokens"], "step": z["step"],
             "val_loss": z["val_loss"], "top5": z["top5"],
             "train_loss": z["train_loss"], "secs": z["secs"]} for z in g]


metrics = {
    "实验": "std(普通transformer) vs 矩阵版(跨行注意力+三维MLP)",
    "日期": "2026-10-16",
    "是否可信": "单种子，仅 1 次；幅度小，需多种子复核后才能当定论",
    "共同配置": {
        "d": 256, "blocks": 3, "heads": 1,
        "位置编码": "RoPE，按 r 维的每一行各自加（r=1 时与标准单头注意力逐元素相等，相对差 1.2e-07）",
        "vocab": 2000, "unk_占比_验证集": "12.48%",
        "batch": 16, "block_len": 128,
        "tokens": 59998208, "steps": 29296,
        "语料": "poetry_train.csv（388,599 首 / 14,341,836 字），4.08 遍",
        "优化器": "AdamW(lr 1.5e-3, betas 0.9/0.95, wd 0.1)", "seed": 0,
        "早停": "val 连续 6 个检查点不改善（实际两者都跑满，未触发）",
        "过拟合判据": "train_loss - val_loss < 0 表示尚未过拟合",
    },
    "std": {
        "r": 1, "params": a["params"], "val_loss": a["val_loss"],
        "ppl": a["ppl"], "top1": a["top1"], "top5": a["top5"],
        "train_loss": a["train_loss"], "分钟": round(a["secs"] / 60, 1),
        "tok_per_min": round(a["tokens"] / (a["secs"] / 60) / 1e6, 3),
        "train_minus_val": round(a["train_loss"] - a["val_loss"], 4),
        "series": series(std),
    },
    "mat_r4_3d": {
        "r": 4, "mlp": "3d（三维张量 B(r,r,d) + GELU）", "params": b["params"],
        "val_loss": b["val_loss"], "ppl": b["ppl"], "top1": b["top1"],
        "top5": b["top5"], "train_loss": b["train_loss"],
        "分钟": round(b["secs"] / 60, 1),
        "tok_per_min": round(b["tokens"] / (b["secs"] / 60) / 1e6, 3),
        "train_minus_val": round(b["train_loss"] - b["val_loss"], 4),
        "series": series(mat),
    },
    "差值_mat减std": {
        "val_loss": round(b["val_loss"] - a["val_loss"], 4),
        "ppl": round(b["ppl"] - a["ppl"], 2),
        "top1_pp": round((b["top1"] - a["top1"]) * 100, 2),
        "top5_pp": round((b["top5"] - a["top5"]) * 100, 2),
        "耗时倍数": round(b["secs"] / a["secs"], 2),
    },
}
json.dump(metrics, open(os.path.join(DST, "metrics.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)

# 交叉点统计
sd = {z["step"]: z for z in std}
neg = pos = 0
first_neg = None
for z in mat:
    if z["step"] in sd:
        d = z["val_loss"] - sd[z["step"]]["val_loss"]
        if d < 0:
            neg += 1
            if first_neg is None:
                first_neg = z["tokens"]
        else:
            pos += 1

shutil.copy(SRC, os.path.join(DST, "train_long.jsonl"))
for f in ("curve_std_vs_mat.png", "curve_std_vs_mat.svg"):
    p = os.path.join(ROOT, "results", f)
    if os.path.exists(p):
        shutil.copy(p, os.path.join(DST, f))

md = f"""# GOOD 存档：std vs 矩阵版（跨行注意力 + 三维 MLP）

> 存档时间：2026-10-16
> **可信度声明：单种子、仅 1 次运行。幅度（val −0.0168）较小，在做多种子复核前不应当作定论。**

## 一句话结论

在**修正了位置编码、把词表提到 2000、并训练到 60M token（4.08 遍语料）**之后，
r=4 的矩阵版（跨行注意力 + 三维 MLP + 逐行 RMSNorm + 逐行 RoPE）
**首次全面略优于普通单头 transformer**，但代价是 **2.7 倍**算力。

## 主表

| 配置 | r | 参数量 | val_loss | ppl | top-1 | top-5 | 训练/验证差 | 耗时 | 吞吐 |
|---|---|---|---|---|---|---|---|---|---|
| **std**（普通 transformer） | 1 | {a['params']:,} | {a['val_loss']:.4f} | {a['ppl']:.2f} | {a['top1']*100:.2f}% | {a['top5']*100:.2f}% | {a['train_loss']-a['val_loss']:+.4f} | {a['secs']/60:.1f} 分 | {a['tokens']/(a['secs']/60)/1e6:.2f}M tok/min |
| **mat_r4_3d** | 4 | {b['params']:,} | **{b['val_loss']:.4f}** | **{b['ppl']:.2f}** | **{b['top1']*100:.2f}%** | **{b['top5']*100:.2f}%** | {b['train_loss']-b['val_loss']:+.4f} | {b['secs']/60:.1f} 分 | {b['tokens']/(b['secs']/60)/1e6:.2f}M tok/min |

**矩阵版相对 std：val {b['val_loss']-a['val_loss']:+.4f}、ppl {b['ppl']-a['ppl']:+.2f}、top-1 {(b['top1']-a['top1'])*100:+.2f}pp、top-5 {(b['top5']-a['top5'])*100:+.2f}pp、耗时 ×{b['secs']/a['secs']:.1f}**

## 交叉点（最关键证据）

按 token 逐档比较 val_loss（矩阵版 − std，负 = 矩阵版更好）：

- 1.0M ~ 10.2M token：矩阵版**更差**（最多 +0.13）
- **首次反超：{first_neg/1e6:.1f}M token**
- 此后 50 个可比检查点中，**{neg} 个矩阵版更好、{pos} 个更差**

## 完整配置

```json
{json.dumps(metrics['共同配置'], ensure_ascii=False, indent=1)}
```

## 复现命令

```powershell
$py = "C:\\Users\\34318\\Desktop\\V4flash工作区\\M3FD-pipeline\\.venv-tardal\\Scripts\\python.exe"
Set-Location "C:\\Users\\34318\\Desktop\\embedding is all you need"

# std
& $py -u 人工队\\train\\train_long.py --kind std --blocks 3 --tokens 60000000 `
    --vocab 2000 --batch 16 --eval-every 500 --patience 6

# 矩阵版
& $py -u 人工队\\train\\train_long.py --kind mat --mlp 3d --r 4 --blocks 3 `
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
"""
open(os.path.join(DST, "SUMMARY.md"), "w", encoding="utf-8").write(md)
print("存档完成:", DST)
print("文件:", os.listdir(DST))
print()
print(f"交叉点统计：{neg} 个矩阵版更好 / {pos} 个更差，首次反超在 {first_neg/1e6:.1f}M token")
