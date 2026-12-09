# -*- coding: utf-8 -*-
"""For A (stride 39) and B (stride 24): how much of M1 is reachable, activated, moved?"""
import numpy as np
import torch

from data import FinewebData
from model import build_model

CK = {
    "A_s39": "/root/convmem/runs_cmp/cmp_s39_200m/last.pt",
    "B_s24": "/root/convmem/runs_cmp/cmp_s24_200m/last.pt",
}
T = 1024
NSEQ = 8

ds = FinewebData("/root/data/fineweb10B", T, val=True)
gen = torch.Generator().manual_seed(4242)
x, _ = ds.sample(gen, NSEQ)
DEV = torch.device("cuda", 0)
idx = x.to(DEV)
pos = torch.arange(T, device=DEV)

for name, path in CK.items():
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    model, mcfg = build_model("memory", **cfg)
    init_model, _ = build_model("memory", model_seed=1337, **cfg)   # same constructor + seed
    model.load_state_dict(ck["model"])
    model.eval().to(DEV)
    s, n, m, stride = mcfg.s, cfg["n"], cfg["m"], cfg["stride"]
    print("\n=== %s | stride %d | s=%d | reachable %.2f%% ==="
          % (name, stride, s, 100 * (n / stride if stride > n else 1.0) ** 2
             if stride > n else 100.0), flush=True)
    row = torch.zeros(m, dtype=torch.bool)
    for k in range(s):
        row[k * stride:k * stride + n] = True
    mask = (row[:, None] & row[None, :]).numpy()
    print("    reachable coverage (exact): %.2f%%" % (100 * mask.mean()))

    tot_act, tot_move = [], []
    with torch.no_grad():
        with torch.amp.autocast("cuda", enabled=False):
            h = model.token_embedding(idx) + model.position_embedding(pos)[None]
            for li, blk in enumerate(model.blocks):
                u = h + model.eta_attn * blk.attn(blk.ln_1(h))
                z = blk.ln_2(u)
                r, feat, _ = blk.memory_forward(z)
                f = feat[:, 0].abs().mean(0).float().cpu().numpy()      # [s,s]
                # scatter window activation back onto M1 pixels
                act = np.zeros((m, m), dtype=np.float32)
                for i in range(s):
                    for j in range(s):
                        act[i * stride:i * stride + n, j * stride:j * stride + n] = f[i, j]
                thr = np.median(f) * 0.5
                act_frac = (act > thr).mean()
                # how far M1 moved from its init
                d = (blk.M1[0, 0].detach().cpu().float()
                     - init_model.blocks[li].M1[0, 0].float()).abs().numpy()
                init_std = 1.0 / n
                moved = (d > 0.1 * init_std).mean()
                moved_reach = (d[mask] > 0.1 * init_std).mean()
                tot_act.append(act_frac)
                tot_move.append((moved, moved_reach, float(d.mean())))
                print("  L%02d activation>median/2: %.1f%%   moved(>%.4f): %.1f%%  (reachable part: %.1f%%)  mean|dW| %.5f"
                      % (li, 100 * act_frac, 0.1 * init_std, 100 * moved, 100 * moved_reach,
                         float(d.mean())))
                h = u + model.eta_mem * blk.gamma * r
    print("  --- mean over layers: activated %.1f%% | moved %.1f%% (reachable %.1f%%)"
          % (100 * np.mean(tot_act), 100 * np.mean([t[0] for t in tot_move]),
             100 * np.mean([t[1] for t in tot_move])))
    del model, init_model
    torch.cuda.empty_cache()
