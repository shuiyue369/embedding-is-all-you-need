# -*- coding: utf-8 -*-
"""按官方协议复现 r4_aligned.pt 的 val，确认第三轮起点"""
import os
import sys

import numpy as np
import torch

MM = r"C:\Users\34318\Desktop\embedding is all you need\10.16\实验\minimind"
sys.path.insert(0, os.path.join(MM, "code"))
sys.path.insert(0, os.path.join(MM, "..", "..", "..", "minimind_interlayer"))

from official_train import eval_docs      # noqa: E402


def load_cfg(ckpt):
    from smallmodel import SmallLM
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = ck["model"]
    V, d = sd["tok.weight"].shape
    r = sd["row_emb"].shape[0]
    nb = len({k.split(".")[1] for k in sd if k.startswith("blocks.")})
    n_heads = sd["blocks.0.Wq.weight"].shape[0] // 64
    n_kv = sd["blocks.0.Wk.weight"].shape[0] // 64
    inter = sd["blocks.0.gate_proj.weight"].shape[0]
    m = SmallLM(vocab=V, d=d, r=r, n_blocks=nb, n_heads=n_heads, n_kv=n_kv, hd=64,
                inter=inter, readout="res", mlp_bias=any("bg" in k for k in sd))
    m.load_state_dict(sd, strict=True)
    return m, ck


if __name__ == "__main__":
    ck_path = os.path.join(MM, "ckpt", "r4_aligned.pt")
    m, ck = load_cfg(ck_path)
    m = m.cuda().eval()
    va = np.load(os.path.join(MM, "data", "docs_mini_val.npy"), allow_pickle=True)
    print(f"  验证文档数 {len(va)}  单篇长度 {len(va[0])}")
    vl, t1, t5, nb = eval_docs(m, va, "cuda")
    print(f"  复现结果: val {vl:.4f}  ppl {float(np.exp(vl)):.2f}  "
          f"top1 {t1:.2f}%  top5 {t5:.2f}%  token {nb}")
    print(f"  第二轮日志: val 1.8905  ppl 6.62  top1 58.96%  top5 79.06%  token 111802")
