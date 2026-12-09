# -*- coding: utf-8 -*-
"""Is the memory selective at all? Compare response vectors across tokens,
and check how much the activation code varies from token to token."""
import numpy as np
import torch

from data import FinewebData
from model import build_model

CKPT = "/root/convmem/runs/convmem_124m_10b_a2/last.pt"
ck = torch.load(CKPT, map_location="cpu", weights_only=False)
model, mcfg = build_model("memory", **ck["cfg"])
model.load_state_dict(ck["model"])
model.eval()

ds = FinewebData("/root/data/fineweb10B", 1024, val=True)
gen = torch.Generator().manual_seed(3)
x, _ = ds.sample(gen, 1)
pos = torch.arange(1024)

codes, resps = {}, {}
with torch.no_grad():
    with torch.amp.autocast("cuda", enabled=False):
        h = model.token_embedding(x) + model.position_embedding(pos)[None]
        for li, blk in enumerate(model.blocks):
            u = h + model.eta_attn * blk.attn(blk.ln_1(h))
            z = blk.ln_2(u)
            r, feat, _ = blk.memory_forward(z)
            if li in (0, 5, 11):
                codes[li] = z[0].float().numpy()            # [T, 576]
                resps[li] = feat[:, 0].float().numpy()      # [T, s, s]
            h = u + model.eta_mem * blk.gamma * r

for li in (0, 5, 11):
    z = codes[li]
    f = resps[li].reshape(len(z), -1)
    zc = z - z.mean(0, keepdims=True)
    fc = f - f.mean(0, keepdims=True)
    z_cos = (zc @ zc.T) / (np.linalg.norm(zc, axis=1, keepdims=True)
                           @ np.linalg.norm(zc, axis=1, keepdims=True).T + 1e-9)
    f_cos = (fc @ fc.T) / (np.linalg.norm(fc, axis=1, keepdims=True)
                           @ np.linalg.norm(fc, axis=1, keepdims=True).T + 1e-9)
    iu = np.triu_indices(len(z), 1)
    print("L%02d  code: mean|z| %.3f  std across tokens %.3f  std/mean %.3f"
          % (li, np.abs(z).mean(), z.std(0).mean(), z.std(0).mean() / (np.abs(z).mean() + 1e-9)))
    print("     code cosine between tokens: mean %.4f" % z_cos[iu].mean())
    print("     response cosine between tokens: mean %.4f  p10 %.4f  p90 %.4f"
          % (f_cos[iu].mean(), np.percentile(f_cos[iu], 10), np.percentile(f_cos[iu], 90)))
    # how much of the response is token-independent?
    fbar = f.mean(0)
    print("     ||mean_f|| / ||f - mean_f|| : %.2f"
          % (np.linalg.norm(fbar) / (np.linalg.norm(fc, axis=1).mean() + 1e-9)))
