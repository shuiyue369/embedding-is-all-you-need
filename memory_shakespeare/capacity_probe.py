# -*- coding: utf-8 -*-
"""Two sharper capacity probes than the usage map:

1) SVD spectrum of each layer's M1  -> is the memory using its degrees of freedom?
2) per-token response selectivity   -> does the code pick windows, or is f uniform?
"""
import json

import numpy as np
import torch

from data import FinewebData
from model import build_model

CKPT = "/root/convmem/runs/convmem_124m_10b_a2/last.pt"
ck = torch.load(CKPT, map_location="cpu", weights_only=False)
cfg = ck["cfg"]
model, mcfg = build_model("memory", **cfg)
model.load_state_dict(ck["model"])
model.eval()
s = mcfg.s

print("=== SVD of M1 (2520x2520) ===")
svd_rows = []
for li, blk in enumerate(model.blocks):
    m = blk.M1[0, 0].detach().float().numpy()
    sv = np.linalg.svd(m, compute_uv=False)
    e = sv ** 2
    en = e / e.sum()
    eff_rank = float(np.exp(-(en * np.log(en + 1e-30)).sum()))   # participation ratio in exp-entropy form
    svd_rows.append({
        "layer": li,
        "top1_share": float(en[0]),
        "top10_share": float(en[:10].sum()),
        "top100_share": float(en[:100].sum()),
        "eff_rank": eff_rank,
        "sv_std_over_mean": float(sv.std() / sv.mean()),
    })
    print("L%02d  top1 %.4f  top10 %.3f  top100 %.3f  eff_rank %.1f  sv cv %.3f"
          % (li, en[0], en[:10].sum(), en[:100].sum(), eff_rank, sv.std() / sv.mean()))

print()
print("=== per-token response selectivity (|f| over the 65x65 grid) ===")
ds = FinewebData("/root/data/fineweb10B", 1024, val=True)
gen = torch.Generator().manual_seed(7)
pos = torch.arange(1024)
ginis = [[] for _ in range(len(model.blocks))]
entropies = [[] for _ in range(len(model.blocks))]
with torch.no_grad():
    for _ in range(8):
        x, _ = ds.sample(gen, 1)
        with torch.amp.autocast("cuda", enabled=False):
            h = model.token_embedding(x) + model.position_embedding(pos)[None]
            for li, blk in enumerate(model.blocks):
                u = h + model.eta_attn * blk.attn(blk.ln_1(h))
                z = blk.ln_2(u)
                r, feat, _ = blk.memory_forward(z)
                f = feat[0, 0].abs().flatten().numpy()          # [s*s]
                p = f / f.sum()
                p = np.sort(p)
                n = len(p)
                gini = 1 - 2 * (p * (n - np.arange(n))).sum() / n
                ginis[li].append(gini)
                entropies[li].append(float(-(p * np.log(p + 1e-30)).sum() / np.log(n)))
                h = u + model.eta_mem * blk.gamma * r

print("layer  gini(|f|)  entropy/ln(N)   (0.5 gini / 1.0 entropy = perfectly uniform)")
for li in range(len(model.blocks)):
    print("L%02d    %.3f      %.4f" % (li, float(np.mean(ginis[li])), float(np.mean(entropies[li]))))

json.dump({"svd": svd_rows,
           "gini": [float(np.mean(g)) for g in ginis],
           "entropy": [float(np.mean(e)) for e in entropies]},
          open("/root/convmem/capacity_probe.json", "w"), indent=1)
