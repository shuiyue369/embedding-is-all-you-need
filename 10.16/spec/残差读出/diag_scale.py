# -*- coding: utf-8 -*-
"""诊断：gate 变大时，是"行权重"变化，还是"logits 温度"变化？

对比不同检查点的：
  · 有效行权重 w
  · 合成 logits 的平均 L2 范数（温度代理量）
  · 单行 logits 的平均范数
  · CE

若 |logits| 随 |w| 显著增大 => gate 在当温度旋钮用，这解释了它为何不收敛。
CPU 运行，不占 GPU。
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "train"))
from resread import ResReadLM  # noqa: E402

DEV = "cpu"


def load_val(block=128, n=8):
    va = np.load(os.path.join(HERE, "val_ids.npy"))
    ids = torch.as_tensor(va, dtype=torch.long)
    g = torch.Generator().manual_seed(999)
    out = []
    for _ in range(n):
        st = torch.randint(0, len(ids) - block - 1, (8,), generator=g)
        out.append(torch.stack([ids[i:i + block + 1] for i in st]))
    return out


def analyse(path, label):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["model"]
    V = sd["tok.weight"].shape[0]
    m = ResReadLM(V, d=512, r=4, n_blocks=2, readout="res")
    m.load_state_dict(sd)
    m.eval()
    w = m.weights()
    tot_ce, tot_n, tot_len, tot_row = 0.0, 0, 0.0, 0.0
    with torch.no_grad():
        for xb in load_val():
            lg = m(xb[:, :-1], return_logits_each=False) if False else None
            out, lg_each = m(xb[:, :-1], return_logits_each=True)
            y = xb[:, 1:]
            ce = torch.nn.functional.cross_entropy(
                out.reshape(-1, V), y.reshape(-1), reduction="sum")
            tot_ce += float(ce)
            tot_n += y.numel()
            tot_len += float(out.norm(dim=-1).mean()) * y.numel()
            tot_row += float(lg_each.norm(dim=-1).mean()) * y.numel()
    print("{:<22} w={} ".format(label, [round(v, 3) for v in w]))
    print("     CE {:.4f}    |logits| {:.2f}    单行|lg| {:.2f}    放大倍数 {:.2f}x".format(
        tot_ce / tot_n, tot_len / tot_n, tot_row / tot_n,
        (tot_len / tot_n) / max(1e-9, tot_row / tot_n)))


if __name__ == "__main__":
    pairs = [
        ("ckpt/r4_res.pt", "原语料 300M"),
        ("ckpt/r4_res_ext.pt", "扩展语料 当前"),
    ]
    for p, lab in pairs:
        fp = os.path.join(HERE, p)
        if os.path.exists(fp):
            analyse(fp, lab)
        else:
            print("跳过（不存在）", fp)
