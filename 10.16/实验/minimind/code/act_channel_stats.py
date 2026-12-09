# -*- coding: utf-8 -*-
"""量每个通道的预激活分布：通道之间到底差多少？（决定"一个共享激活"够不够）"""
import json, os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from smallmodel import SmallLM

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA = os.path.join(ROOT, "data")
CKPT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "_ckpt_lut_rbf32.pt")

dev = "cuda" if torch.cuda.is_available() else "cpu"
va = np.load(os.path.join(DATA, "docs_mini_val.npy"))
m = SmallLM(6400, d=256, r=1, n_blocks=4, n_heads=4, n_kv=2, hd=64, inter=704, readout="res").to(dev)
ck = torch.load(CKPT, map_location=dev, weights_only=False)
st = ck["model"]
st = {k: v for k, v in st.items() if "act." not in k and "lut" not in k}
m.load_state_dict(st, strict=False)
m.eval()

buf = [[] for _ in range(4)]
def mk(i):
    def h(mod, inp, out): buf[i].append(out.detach().float().cpu())
    return h
hs = [b.gate_proj.register_forward_hook(mk(i)) for i, b in enumerate(m.blocks)]
with torch.no_grad():
    for s in range(0, 512, 16):
        ids = torch.as_tensor(np.asarray(va[s:s+16]), dtype=torch.long).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            m(ids[:, :-1])
for h in hs: h.remove()

print("ckpt:", os.path.basename(CKPT), "step", ck.get("step"))
print("每层：把 (B,L) 维合并后按通道统计 mean / std，再看这些统计量在 704 个通道间的离散度")
print("%5s %10s %10s %10s %10s %10s %10s" % ("layer", "mean_p5", "mean_p95", "std_p5", "std_p50", "std_p95", "std_max"))
for i in range(4):
    x = torch.cat(buf[i]).reshape(-1, buf[i][0].shape[-1])   # (N, W)
    mu = x.mean(0).numpy(); sd = x.std(0).numpy()
    print("%5d %10.3f %10.3f %10.3f %10.3f %10.3f %10.3f" % (
        i, np.percentile(mu, 5), np.percentile(mu, 95),
        np.percentile(sd, 5), np.percentile(sd, 50), np.percentile(sd, 95), sd.max()))