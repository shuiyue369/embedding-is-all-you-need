# -*- coding: utf-8 -*-
"""Precise paired evaluation of the two 200M checkpoints on the same windows."""
import json
import math

import numpy as np
import torch
import torch.nn.functional as F

from data import FinewebData
from model import build_model

CK = {
    "A_s39": "/root/convmem/runs_cmp/cmp_s39_200m/last.pt",
    "B_s24": "/root/convmem/runs_cmp/cmp_s24_200m/last.pt",
}
T = 1024
NBATCH, SEQ = 500, 4          # 2,048,000 tokens

ds = FinewebData("/root/data/fineweb10B", T, val=True)
gen = torch.Generator().manual_seed(9999)
batches = [ds.sample(gen, SEQ) for _ in range(NBATCH)]
print("eval tokens: %d" % (NBATCH * SEQ * T), flush=True)

losses = {}
for name, path in CK.items():
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model, cfg = build_model("memory", **ck["cfg"])
    model.load_state_dict(ck["model"])
    model.eval().cuda()
    out = []
    with torch.no_grad():
        for i, (x, y) in enumerate(batches):
            x, y = x.cuda(), y.cuda()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
            ce = F.cross_entropy(logits.float().reshape(-1, 50257), y.reshape(-1),
                                 reduction="none").reshape(SEQ, T).mean(1)
            out.append(ce.float().cpu())
            if i % 100 == 0:
                print("  %s batch %d" % (name, i), flush=True)
    losses[name] = torch.cat(out).numpy()
    print("%s: val %.4f  ppl %.2f  (per-window mean over %d windows)"
          % (name, losses[name].mean(), math.exp(losses[name].mean()), len(losses[name])), flush=True)
    del model
    torch.cuda.empty_cache()

d = losses["B_s24"] - losses["A_s39"]
n = len(d)
se = d.std(ddof=1) / math.sqrt(n)
t = d.mean() / se
print()
print("paired per-window difference B - A:")
print("  mean %+.4f   std %.4f   SE %.4f   t %.2f   n %d" % (d.mean(), d.std(ddof=1), se, t, n))
print("  A %.4f +- %.4f | B %.4f +- %.4f"
      % (losses["A_s39"].mean(), losses["A_s39"].std(ddof=1) / math.sqrt(n),
         losses["B_s24"].mean(), losses["B_s24"].std(ddof=1) / math.sqrt(n)))
