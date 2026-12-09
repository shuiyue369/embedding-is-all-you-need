# -*- coding: utf-8 -*-
"""把 analyze_weights.py 的所有量导出成 JSON（供报告脚本读取，避免手工抄写）。

用法: python dump_weight_analysis.py --ckpt ../ckpt/r4_round2.pt --out ../results/wa_r4_final.json
"""
import argparse
import json
import math
import os

import numpy as np
import torch

from smallmodel import SmallLM

VOCAB = 6400
HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.abspath(os.path.join(HERE, ".."))


def effrank(M):
    sv = torch.linalg.svdvals(M.float())
    return float((sv.sum() ** 2) / (sv.pow(2).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--docs", type=int, default=4)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    st = ck["model"]
    r = st["row_emb"].shape[0]
    nb = len([k for k in st if k.endswith(".Wq.weight")])
    out = {"ckpt": os.path.basename(args.ckpt), "step": ck["opt_step"], "r": r,
           "best_ppl": math.exp(min(ck["best"], 20))}

    # 残差读出
    if "gate" in st and r > 1:
        t = st["gate"].flatten().tolist()
        tt = [0.0] + t + [0.0]
        w = [1.0 / r + tt[i] - tt[i + 1] for i in range(r)]
        out["gate"] = t
        out["w"] = w
        out["w_norm"] = float(np.linalg.norm(w))
        if r == 4:
            out["alpha"] = 1 - w[0]
            out["beta"] = w[-2] + w[-1]
            out["gamma"] = w[-1]
    else:
        out["gate"] = None
        out["w"] = [1.0 / r] * r
        out["w_norm"] = float(np.linalg.norm([1.0 / r] * r))

    # 嵌入
    E = st["tok.weight"].float()
    sv = torch.linalg.svdvals(E)
    out["emb_effrank"] = float((sv.sum() ** 2) / (sv.pow(2).sum()))
    out["emb_dim"] = int(E.shape[1])
    out["emb_energy"] = [float((sv[:k] ** 2).sum() / (sv ** 2).sum()) for k in (10, 50, 100)]
    out["row_emb_effrank"] = effrank(st["row_emb"])
    if r > 1:
        Bm = st.get("blocks.4.B", st.get("blocks.0.B"))
        if Bm is not None:
            out["B_effrank"] = effrank(Bm.reshape(r, -1))

    # 逐层行有效秩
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

    layers = []
    for c in caps:
        x = c.float()
        tok = x.permute(1, 0, 2, 3)
        sub = tok[::max(1, tok.shape[0] // 100)]
        ers, cos = [], []
        for k in range(sub.shape[1]):
            M = sub[k]
            Mn = torch.nn.functional.normalize(M, dim=2)
            C = Mn @ Mn.transpose(1, 2)
            iu = torch.triu_indices(r, r, 1)
            if r > 1:
                cos.append(float(C[:, iu[0], iu[1]].mean()))
            for b in range(M.shape[0]):
                ers.append(effrank(M[b]))
        layers.append({"effrank": float(np.mean(ers)),
                       "cos": float(np.mean(cos)) if cos else None})
    out["layers"] = layers
    out["row_effrank_mean"] = float(np.mean([z["effrank"] for z in layers]))

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("  已写 {}  (step={} r={} row_effrank={:.3f})".format(
        args.out, out["step"], r, out["row_effrank_mean"]))


if __name__ == "__main__":
    main()
