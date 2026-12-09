# -*- coding: utf-8 -*-
"""残差读出权重 + 行有效秩分析（可重复运行）。

输出：
  · gate t / α β γ / 行权重 w / ‖w‖
  · 嵌入矩阵有效秩（参与率）
  · row_emb 有效秩
  · 逐层行有效秩与行间余弦
  · 第 4 层 B（token 内混行）展平后的有效秩

有效秩定义：participation ratio = (Σσ)² / Σσ²，r 个行时上限为 r。

用法: python analyze_weights.py --ckpt ../ckpt/r4_round2.pt
"""
import argparse
import math
import os

import numpy as np
import torch

from smallmodel import SmallLM

VOCAB, PAD = 6400, 0
HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.abspath(os.path.join(HERE, ".."))


def effrank(M):
    sv = torch.linalg.svdvals(M.float())
    return float((sv.sum() ** 2) / (sv.pow(2).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--docs", type=int, default=4)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    st = ck["model"]
    r = st["row_emb"].shape[0]
    nb = len([k for k in st if k.endswith(".Wq.weight")])
    print("  检查点 {}  step={}  best_ppl={:.3f}  r={}  blocks={}".format(
        os.path.basename(args.ckpt), ck["opt_step"],
        math.exp(min(ck["best"], 20)), r, nb))

    # ---------- 残差读出 ----------
    print("\n  === 残差读出权重 ===")
    if "gate" in st and r > 1:
        t = st["gate"].flatten().tolist()
        tt = [0.0] + t + [0.0]
        w = [1.0 / r + tt[i] - tt[i + 1] for i in range(r)]
        print("    gate t = [{}]".format(", ".join("{:+.4f}".format(x) for x in t)))
        if r == 4:
            print("    α = 1−w₁ = {:.4f}   β = w₃+γ = {:.4f}   γ = w₄ = {:.4f}".format(
                1 - w[0], w[-2] + w[-1], w[-1]))
        print("    w = [{}]".format(", ".join("{:+.4f}".format(x) for x in w)))
        print("    ‖w‖ = {:.4f}   （等权 mean 时为 {:.4f}）".format(
            float(np.linalg.norm(w)), 1.0 / math.sqrt(r)))
    else:
        print("    r={}，无 gate（等权读出）".format(r))

    # ---------- 嵌入层 ----------
    E = st["tok.weight"].float()
    sv = torch.linalg.svdvals(E)
    er = float((sv.sum() ** 2) / (sv.pow(2).sum()))
    print("\n  === 嵌入矩阵 {}×{} ===".format(*tuple(E.shape)))
    print("    有效秩 {:.1f}/{:.0f}（{:.1f}%）".format(er, min(E.shape), er / min(E.shape) * 100))
    print("    前10/50/100 奇异值能量占比: {:.1f}% / {:.1f}% / {:.1f}%".format(
        float((sv[:10] ** 2).sum() / (sv ** 2).sum() * 100),
        float((sv[:50] ** 2).sum() / (sv ** 2).sum() * 100),
        float((sv[:100] ** 2).sum() / (sv ** 2).sum() * 100)))
    print("    row_emb 有效秩 {:.3f}/{:.0f}".format(effrank(st["row_emb"]), r))

    # ---------- 逐层行有效秩 ----------
    m = SmallLM(VOCAB, d=512, r=r, n_blocks=nb, n_heads=8, n_kv=2, hd=64,
                inter=1408, readout="res" if "gate" in st else "mean",
                mlp_bias=any(k.endswith(".bg") for k in st)).to(dev)
    m.load_state_dict(st)
    m.eval()

    va = np.load(os.path.join(B, "data", "docs_full2_val.npy"), mmap_mode="r")
    ids = torch.as_tensor(np.array(va[:args.docs]), dtype=torch.long).to(dev)
    caps = []
    hs = [blk.register_forward_hook(lambda mod, i, o: caps.append(o.detach()))
          for blk in m.blocks]
    with torch.no_grad():
        m(ids)
    for h in hs:
        h.remove()

    print("\n  === 逐层行有效秩（上限 {}）===".format(r))
    print("    {:>4}{:>10}{:>9}{:>11}".format("层", "有效秩", "占比", "行间余弦"))
    tot = []
    for ci, c in enumerate(caps):
        x = c.float()                         # (B,L,r,d)（c 是该层的输出张量）
        tok = x.permute(1, 0, 2, 3)           # (L,B,r,d)
        sub = tok[::max(1, tok.shape[0] // 100)]   # (L',B,r,d)
        ers, cos = [], []
        for k in range(sub.shape[1]):
            M = sub[k]                        # sub 是 (L,B,r,d)，取第 k 个 token -> (B,r,d)
            Mn = torch.nn.functional.normalize(M, dim=2)
            C = Mn @ Mn.transpose(1, 2)
            iu = torch.triu_indices(r, r, 1)
            cos.append(float(C[:, iu[0], iu[1]].mean()))
            # 逐 batch 求有效秩再平均
            for b in range(M.shape[0]):
                ers.append(effrank(M[b]))
        tot.append(np.mean(ers))
        print("    {:>4}{:>10.3f}{:>8.0f}%{:>11.3f}".format(
            ci, np.mean(ers), np.mean(ers) / r * 100, np.mean(cos)))
    print("    {:>4}{:>10.3f}{:>8.0f}%".format("均值", np.mean(tot), np.mean(tot) / r * 100))

    if r > 1:
        Bm = st.get("blocks.4.B")
        if Bm is None:
            Bm = st.get("blocks.0.B")
        if Bm is not None:
            print("\n  第4层 B（r×r×d 展平）有效秩 {:.3f}/{}".format(
                effrank(Bm.reshape(r, -1)), r))


if __name__ == "__main__":
    main()
