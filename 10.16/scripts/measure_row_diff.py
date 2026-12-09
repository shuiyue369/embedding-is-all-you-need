# -*- coding: utf-8 -*-
"""把"行间差异"用两个口径同时量清楚，避免歧义：

  口径 1：行向量的两两余弦相似度（取绝对值再平均，排除对角线）
          → 1.0 = 各行的方向几乎相同；接近 0 = 各行几乎正交
  口径 2：相对偏差 = |每行 - 行均值| / |行均值|
          → 0 = 所有行相同

对训练好的模型（weights/results 里的检查点）和随机初始化的模型都量一遍。
"""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from rowmodel_pg import RowClassifierPG, RowTransformerPG  # noqa

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def two_metrics(z):
    """z: (N,r,d) -> (两两余弦绝对值平均, 相对偏差)"""
    r = z.shape[1]
    if r == 1:
        return float("nan"), float("nan")
    zn = z / z.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    c = torch.matmul(zn, zn.transpose(-1, -2)).abs()
    cos = ((c.sum() - c.diagonal(dim1=-2, dim2=-1).sum())
           / (c.shape[0] * r * (r - 1))).item()
    m = z.mean(1, keepdim=True)
    dev = ((z - m).norm(dim=-1).mean() / m.norm(dim=-1).mean().clamp_min(1e-9)).item()
    return cos, dev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r-list", default="2,4,8,16")
    args = ap.parse_args()
    print(f"device={DEV}")
    print(f"{'来源':>22}{'r':>4}{'行间余弦(|cos|)':>16}{'相对偏差':>12}")
    # ---- 随机初始化（未训练）----
    for r in [int(z) for z in args.r_list.split(",")]:
        torch.manual_seed(0)
        m = RowTransformerPG(1000, d=256, r=r, n_blocks=2, n_heads=4,
                             causal=True, readout="sum").to(DEV).eval()
        ids = torch.randint(0, 1000, (8, 64), device=DEV)
        with torch.no_grad():
            x = m.forward_rows(ids)[-1].reshape(-1, r, 256).float()
        cos, dev = two_metrics(x)
        print(f"{'随机初始化':>22}{r:>4}{cos:>16.4f}{dev:>12.4f}")
    # ---- 训练好的分类检查点 ----
    ck = os.path.join(ROOT, "logs")
    for r in [2, 4, 8, 16]:
        for pg in (0, 1):
            p = os.path.join(ck, f"ckpt_cls2_lcqmc_r{r:02d}_pg{pg}_d256_s0.pt")
            if not os.path.exists(p):
                continue
            d = torch.load(p, map_location="cpu", weights_only=False)
            a = d["args"]
            m = RowClassifierPG(len(d["stoi"]), d=a["d"], r=a["r"],
                                n_class=a["n_class"], per_row_gain=a["per_row_gain"],
                                n_blocks=a["blocks"], n_heads=a["heads"],
                                mlp_ratio=a["mlp_ratio"], dropout=0.0,
                                qk_norm=a["qk_norm"],
                                readout_scale=a["readout_scale"],
                                readout="mean").to(DEV).eval()
            m.load_state_dict(d["model"])
            x, msk, y = next(iter(__import__("corpora").make_cls_batches(
                __import__("corpora").split(
                    __import__("corpora").load_lcqmc(), seed=42,
                    frac=(0.7, 0.15, 0.15))[1],
                d["stoi"], a["block"], 32, shuffle=False)))
            x, msk = x.to(DEV), msk.to(DEV)
            with torch.no_grad():
                st = m.backbone.forward_rows(x)
                mm = msk[:, :, None, None].to(st[-1].dtype)
                z = (st[-1] * mm).sum(1) / mm.sum(1).clamp_min(1.0)   # (B,r,d)
            cos, dev = two_metrics(z.reshape(-1, r, 256).float())
            print(f"{'训练好的 lcqmc pg=' + str(pg):>22}{r:>4}{cos:>16.4f}{dev:>12.4f}")


if __name__ == "__main__":
    main()
