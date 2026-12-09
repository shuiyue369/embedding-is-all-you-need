# -*- coding: utf-8 -*-
"""深度实验的关键追问：r 行在深层塌缩了，那"整个表示云"有没有塌缩？

两个不同的量必须分清：
  行有效秩 (row_eff_rank)  ：每个 token 内部，r 行张成的有效维数。上限 r。
                             掉到 1 = 这个 token 的 r 行变成了同一个向量。
  云参与比 (cloud_PR)      ：所有 token 的表示当成点云，算协方差特征值的参与比。
                             掉下来 = 整个表示空间被压进少数几个方向（真·特征坍缩）。

本文件对刚训好的 2/3/4 block 模型逐层测量这两个量。
"""
import glob
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import corpora  # noqa
from rowmodel_pg import RowTransformerPG  # noqa

DEV = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def measure(ckpt, n_batch=8, batch=32, block=128):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    a = ck["args"]
    stoi = ck["stoi"]
    m = RowTransformerPG(len(stoi), d=a["d"], r=a["r"], n_blocks=a["blocks"],
                         n_heads=a["heads"], mlp_ratio=a["mlp_ratio"],
                         dropout=0.0, qk_norm=a.get("qk_norm", True),
                         causal=True, row_scale=a.get("row_scale", 0.02),
                         readout="mean").to(DEV).eval()
    m.load_state_dict(ck["model"])
    poems = corpora.load_poems()
    val = corpora.encode_stream(poems[-1000:], stoi)
    rows = []
    for i, (x, _) in enumerate(corpora.make_lm_batches(val, block, batch, n_batch,
                                                      seed=7)):
        x = x.to(DEV)
        st = m.forward_rows(x)                       # [(B,T,r,d)]
        rows.append([s.float().cpu() for s in st])
        if i + 1 >= n_batch:
            break
    L = len(rows[0])
    out = []
    for li in range(L):
        S = torch.cat([r[li] for r in rows], 0)      # (N,T,r,d)
        N, T, r, d = S.shape
        z = S.reshape(-1, r, d)                      # (N*T, r, d)
        ent = {"layer": li, "n_token": z.shape[0]}
        # 行有效秩（上限 r）
        if r > 1:
            zc = z - z.mean(1, keepdim=True)
            sv = torch.linalg.svdvals(zc)
            lam = sv ** 2
            ent["row_eff_rank"] = round(
                ((lam.sum(-1) ** 2) / (lam ** 2).sum(-1).clamp_min(1e-30))
                .mean().item(), 3)
        # 云参与比：把 r 行也摊平，看整个 token 云
        flat = z.reshape(-1, r * d)
        flat = flat - flat.mean(0, keepdim=True)
        if flat.shape[0] > 8192:
            flat = flat[:8192]
        sv = torch.linalg.svdvals(flat)
        lam = sv ** 2
        ent["cloud_PR"] = round(
            ((lam.sum() ** 2) / (lam ** 2).sum().clamp_min(1e-30)).item(), 2)
        # 每个 token 只取行平均后的云（口径与分类头一致）
        pm = z.mean(1)
        pm = pm - pm.mean(0, keepdim=True)
        sv2 = torch.linalg.svdvals(pm[:8192])
        lam2 = sv2 ** 2
        ent["cloud_PR_rowmean"] = round(
            ((lam2.sum() ** 2) / (lam2 ** 2).sum().clamp_min(1e-30)).item(), 2)
        out.append(ent)
    del m
    torch.cuda.empty_cache()
    return a["blocks"], a["r"], out


def main():
    cand = sorted(glob.glob(os.path.join(ROOT, "logs", "ckpt_lm_*.pt")))
    # 只取刚跑的深度实验那些（文件名里带 b2/b3/b4）
    want = [c for c in cand if any(f"_b{n}_" in os.path.basename(c) for n in (2, 3, 4))]
    want.sort()
    print(f"device={DEV}  找到 {len(want)} 个检查点")
    print(f"{'blocks':>7}{'r':>3}{'层':>5}{'行有效秩':>10}{'云参与比(摊平)':>16}"
          f"{'云参与比(行平均)':>18}")
    allout = []
    for c in want:
        nb, r, layers = measure(c)
        for e in layers:
            print(f"{nb:>7}{r:>3}{e['layer']:>5}"
                  f"{e.get('row_eff_rank','-'):>10}{e['cloud_PR']:>16}"
                  f"{e['cloud_PR_rowmean']:>18}")
        allout.append({"ckpt": os.path.basename(c), "blocks": nb, "r": r,
                       "layers": layers})
    with open(os.path.join(ROOT, "results", "depth_cloud.json"), "w",
              encoding="utf-8") as f:
        json.dump(allout, f, ensure_ascii=False, indent=1)
    print("saved results/depth_cloud.json")


if __name__ == "__main__":
    main()
