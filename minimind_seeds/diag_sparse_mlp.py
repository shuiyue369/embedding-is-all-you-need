# -*- coding: utf-8 -*-
"""对比 S=4 与 S=2 的 MLP 秩、段间投影相似度、token 注意力门控"""
import glob
import os
import sys

import torch
import torch.nn.functional as F


def eff_rank(W):
    W = W.detach().float()
    s = torch.linalg.svdvals(W)
    s = s[s > 1e-12]
    p = s / s.sum()
    return float(torch.exp(-(p * p.log()).sum()))


def cos(a, b):
    a, b = a.detach().float().flatten(), b.detach().float().flatten()
    return float(F.cosine_similarity(a, b, dim=0))


def report(path, tag):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["model"]
    nb = len([k for k in sd if k.startswith("blocks.") and k.endswith(".gate_proj.weight")])
    print(f"\n  【{tag}】{os.path.basename(path)}  step={ck.get('step')}  block数={nb}")
    for i in range(nb):
        pre = f"blocks.{i}."
        g = sd[pre + "gate_proj.weight"]
        u = sd[pre + "up_proj.weight"]
        d = sd[pre + "down_proj.weight"]
        gate = float(sd[pre + "intra_gate"]) if pre + "intra_gate" in sd else float("nan")
        # 段间投影相似度
        wq = [sd[k] for k in sd if k.startswith(pre + "wq.") and k.endswith(".weight")]
        coss = []
        for a in range(len(wq)):
            for b in range(a + 1, len(wq)):
                coss.append(cos(wq[a], wq[b]))
        cs = f"{sum(coss)/len(coss):+.4f}" if coss else "  n/a "
        print(f"   L{i}: rank gate {eff_rank(g):6.1f}/{g.shape[0]:<5} "
              f"up {eff_rank(u):6.1f} down {eff_rank(d):6.1f}/{d.shape[0]:<5}  "
              f"段间Wq余弦 {cs}  intra_gate {gate:+.5f}")


if __name__ == "__main__":
    R = "/root/mm26/runs"
    report(f"{R}/sparse_s101_latest.pt", "S=4 最终")
    cand = sorted(glob.glob(f"{R}/sparse2_s101_latest.pt"))
    if cand:
        report(cand[0], "S=2 当前")
    else:
        print("  未找到 S=2 检查点")
