"""从磁盘上的真实产物生成 DATA.md：所有原始曲线、配置、相位统计、拟合精度。

只读 out/* 与 configs/*，不重训，不做任何手工转录。
"""

from __future__ import annotations

import csv
import glob
import json
import math
import os
import platform
import time

import torch

from activations import TARGET_FNS, fourier_coefficients
from model import GPT, GPTConfig

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")


def phase_table(sd):
    """逐层相位偏移统计 + 激活函数形状改变量。"""
    rows = []
    x = torch.linspace(-1.5, 1.5, 301)
    for k in sorted(sd):
        if not k.endswith(".mlp.act.phase"):
            continue
        ph = sd[k].float()
        if ph.dim() == 1:          # 共享相位模式：只有 (N,)
            ph = ph.unsqueeze(0)
        p0 = sd.get(k.replace(".phase", ".phase0"))
        if p0 is None:                                   # 旧 checkpoint：统一初相 -pi/2
            init = torch.full_like(ph, -0.5 * math.pi)
        else:
            init = p0.float()
            if init.dim() == 1:
                init = init.unsqueeze(0)
            init = init.expand_as(ph)
        dev = (ph - init + math.pi) % (2 * math.pi) - math.pi

        coef = sd[k.replace(".phase", ".coef")].float()
        omega = sd[k.replace(".phase", ".omega")].float()
        dc = float(sd.get(k.replace(".phase", ".dc"), torch.tensor(0.0)))

        def act_out(phase):
            y = torch.zeros(x.numel(), ph.shape[0])
            for n in range(coef.numel()):
                y = y + torch.cos(x.unsqueeze(1) * omega[n] + phase[:, n].unsqueeze(0)) * coef[n]
            return y + dc

        dy = (act_out(ph) - act_out(init)).abs()
        rows.append({
            "layer": k.split(".")[2],
            "mean": dev.abs().mean().item(),
            "median": dev.abs().median().item(),
            "p90": torch.quantile(dev.abs(), 0.9).item(),
            "max": dev.abs().max().item(),
            "per_h": dev.abs().mean(0).tolist(),
            "dy_mean": dy.mean().item(),
            "dy_max": dy.max().item(),
        })
    return rows


def run_stats(name):
    d = os.path.join(OUT, name)
    with open(os.path.join(d, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    rows = []
    with open(os.path.join(d, "log.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({kk: float(v) for kk, v in r.items()})
    ckpt = torch.load(os.path.join(d, "ckpt.pt"), map_location="cpu", weights_only=False)
    sd = ckpt["model"]
    return {
        "name": name,
        "cfg": cfg,
        "rows": rows,
        "best": min(r["val_loss"] for r in rows),
        "best_iter": min(rows, key=lambda r: r["val_loss"])["iter"],
        "final": rows[-1]["val_loss"],
        "minutes": rows[-1]["elapsed_s"] / 60.0,
        "params": GPT(GPTConfig(**cfg["model"])).num_parameters(),
        "phases": phase_table(sd),
    }


def main() -> None:
    runs = [run_stats(os.path.basename(p)) for p in sorted(glob.glob(os.path.join(OUT, "*")))
            if os.path.isdir(p) and os.path.exists(os.path.join(p, "log.csv"))]
    runs.sort(key=lambda r: r["best"])

    L = []
    w = L.append
    w("# 原始数据与对照（DATA.md）\n")
    w("生成时间：" + time.strftime("%Y-%m-%d %H:%M:%S") + "  ")
    w("机器：" + platform.node() + " / " + platform.system() + " " + platform.release() + "  ")
    w("PyTorch " + torch.__version__ + " / CUDA " + str(torch.version.cuda) + " / GPU "
      + (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu") + "  ")
    w("本文件由 `make_data_md.py` 从 `out/*/log.csv`、`out/*/config.json`、`out/*/ckpt.pt` 直接生成，未经手工转录。\n")

    w("\n## 0. 固定实验条件\n")
    w("| 项 | 值 |")
    w("|---|---|")
    base = runs[0]["cfg"]["train"]
    for k in ("batch_size", "grad_accum", "max_iters", "lr", "min_lr", "warmup_iters",
              "weight_decay", "beta1", "beta2", "grad_clip", "eval_interval", "eval_iters",
              "dtype", "seed"):
        w("| train." + k + " | " + str(base[k]) + " |")
    m = runs[0]["cfg"]["model"]
    for k in ("block_size", "vocab_size", "n_layer", "n_head", "n_embd", "dropout", "bias"):
        w("| model." + k + " | " + str(m[k]) + " |")
    w("| 数据集 | Tiny Shakespeare, char-level, vocab 65, train 1,003,854 / val 111,540 tokens |")
    w("| 等效 batch | 32×2×256 = 16,384 tokens/step；总计 49,152,000 tokens |")

    w("\n## 1. 汇总对照\n")
    w("| # | run | act | act_kwargs | 参数量 | best val | best iter | final val | 用时(min) |")
    w("|---|-----|-----|-----------|--------|----------|-----------|-----------|-----------|")
    for i, r in enumerate(runs, 1):
        kw = r["cfg"]["model"].get("act_kwargs", {})
        items = []
        for k, v in kw.items():
            if k == "half_period":
                items.append(k + "=pi")
            else:
                items.append(k + "=" + str(v))
        w("| " + str(i) + " | `" + r["name"] + "` | " + r["cfg"]["model"]["act"] + " | "
          + ", ".join(items) + " | {:,}".format(r["params"]) + " | **{:.4f}**".format(r["best"])
          + " | " + str(int(r["best_iter"])) + " | {:.4f}".format(r["final"])
          + " | {:.2f}".format(r["minutes"]) + " |")

    w("\n## 2. 完整训练曲线（log.csv 原始值）\n")
    w("`train_loss` / `val_loss` 为该点 50 个 batch 的均值，`tokens` 为已见 token 数，`elapsed_s` 为累计墙钟秒。\n")
    for r in runs:
        w("\n### " + r["name"] + "\n")
        w("| iter | train_loss | val_loss | lr | tokens | elapsed_s |")
        w("|---|---|---|---|---|---|")
        for row in r["rows"]:
            w("| " + str(int(row["iter"])) + " | {:.6f}".format(row["train_loss"]) + " | {:.6f}".format(row["val_loss"])
              + " | {:.3e}".format(row["lr"]) + " | {:,}".format(int(row["tokens"])) + " | {:.2f}".format(row["elapsed_s"]) + " |")

    w("\n## 3. 相位学习统计（逐层，读取 checkpoint）\n")
    w("`|dphi|` 为相对初始相位的偏移（wrap 到 [-pi,pi]）；`|dy|` 为激活输出在 x∈[-1.5,1.5] 上的改变量。\n")
    for r in runs:
        if not r["phases"]:
            continue
        w("\n### " + r["name"] + "\n")
        w("| layer | mean abs(dphi) rad | median | p90 | max | mean abs(dy) | max abs(dy) |")
        w("|---|---|---|---|---|---|---|")
        for p in r["phases"]:
            w("| " + p["layer"] + " | {:.4f}".format(p["mean"]) + " | {:.4f}".format(p["median"])
              + " | {:.4f}".format(p["p90"]) + " | {:.4f}".format(p["max"])
              + " | {:.4f}".format(p["dy_mean"]) + " | {:.4f}".format(p["dy_max"]) + " |")
        w("\n逐谐波平均 |dphi| (n=1..8)：")
        for p in r["phases"]:
            w("- layer " + p["layer"] + ": " + " ".join("{:.3f}".format(v) for v in p["per_h"]))

    w("\n\n## 4. 傅里叶系数与 8 项拟合精度\n")
    w("| target | dc | a_1..a_8 | b_1..b_8 |")
    w("|---|---|---|---|")
    for name in ("tanh", "sigmoid", "relu", "gelu", "silu"):
        dc, an, bn = fourier_coefficients(TARGET_FNS[name], 8, math.pi)
        w("| " + name + " | {:+.6f}".format(dc) + " | "
          + " ".join("{:+.4f}".format(v) for v in an.tolist()) + " | "
          + " ".join("{:+.4f}".format(v) for v in bn.tolist()) + " |")

    w("\n拟合误差（8 项截断 vs 原函数，float64，6001 点网格，L=pi）：\n")
    w("| target | max abs err on [-L,L] | max abs err on [-1.5,1.5] | mean abs err on [-1.5,1.5] |")
    w("|---|---|---|---|")
    for name in ("tanh", "sigmoid", "relu", "gelu", "silu"):
        fn = TARGET_FNS[name]
        dc, an, bn = fourier_coefficients(fn, 8, math.pi)

        def approx(z):
            y = torch.full_like(z, dc)
            for i in range(8):
                y = y + an[i] * torch.cos((i + 1) * z) + bn[i] * torch.sin((i + 1) * z)
            return y

        Lp = torch.linspace(-math.pi, math.pi, 6001, dtype=torch.float64)
        e_full = (approx(Lp) - fn(Lp)).abs()
        xs = torch.linspace(-1.5, 1.5, 6001, dtype=torch.float64)
        e_core = (approx(xs) - fn(xs)).abs()
        w("| " + name + " | {:.4f}".format(e_full.max()) + " | {:.4f}".format(e_core.max())
          + " | {:.4f}".format(e_core.mean()) + " |")

    w("\n## 5. 复现命令\n")
    w("```powershell")
    w('$py = "C:\\Users\\34318\\Desktop\\V4flash工作区\\M3FD-pipeline\\.venv-tardal\\Scripts\\python.exe"')
    for r in runs:
        w("& $py train.py --config configs/" + r["name"] + ".json")
    w("& $py compare_runs.py")
    w("& $py make_data_md.py")
    w("```")

    path = os.path.join(HERE, "DATA.md")
    text = "\n".join(L) + "\n"
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print("wrote " + path + "  ({:.1f} KB, {} runs)".format(len(text) / 1024, len(runs)))


if __name__ == "__main__":
    main()
