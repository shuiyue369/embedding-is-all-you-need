# -*- coding: utf-8 -*-
"""Paired eval: 4-channel@200M vs stride39@200M vs stride24@200M on identical windows."""
import math

import torch
import torch.nn.functional as F

from data import FinewebData
from model import build_model

CK = {
    "4ch_200M (LR still 6e-4)": "/root/convmem/runs/convmem_4ch_124m_10b/ckpt_200M.pt",
    "A_s39_200M (LR 6e-5)": "/root/convmem/runs_cmp/cmp_s39_200m/last.pt",
    "B_s24_200M (LR 6e-5)": "/root/convmem/runs_cmp/cmp_s24_200m/last.pt",
}
T = 1024
NB, SEQ = 400, 4          # 1,638,400 tokens

ds = FinewebData("/root/data/fineweb10B", T, val=True)
gen = torch.Generator().manual_seed(9999)
batches = [ds.sample(gen, SEQ) for _ in range(NB)]
print("eval tokens:", NB * SEQ * T, flush=True)

res = {}
for name, path in CK.items():
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model, cfg = build_model("memory", **ck["cfg"])
    model.load_state_dict(ck["model"])
    model.eval().cuda()
    out = []
    with torch.no_grad():
        for x, y in batches:
            x, y = x.cuda(), y.cuda()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
            out.append(F.cross_entropy(logits.float().reshape(-1, 50257), y.reshape(-1),
                                       reduction="none").reshape(SEQ, T).mean(1).float().cpu())
    res[name] = torch.cat(out).numpy()
    print("%-26s val %.4f  ppl %.2f" % (name, res[name].mean(), math.exp(res[name].mean())), flush=True)
    del model
    torch.cuda.empty_cache()

keys = list(res)
base_name = keys[0]
for k in keys[1:]:
    d = res[k] - res[base_name]
    se = d.std(ddof=1) / math.sqrt(len(d))
    print("paired %s - %s : %+.4f (SE %.4f, t %.1f)"
          % (k, base_name, d.mean(), se, d.mean() / se))
