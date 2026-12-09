# -*- coding: utf-8 -*-
"""How much of each layer's memory image M1 is actually used?

Forward a sample of FineWeb tokens through the latest checkpoint, average the
absolute response over tokens, and render the 65x65 scan grid per layer.
Dark = strongly activated window, light = barely used.
"""
import json

import numpy as np
import torch
from PIL import Image, ImageDraw

from data import FinewebData
from model import build_model

CKPT = "/root/convmem/runs/convmem_124m_10b_a2/last.pt"
OUT = "/root/convmem/m1_usage.png"
N_CHUNKS = 64
BATCH = 1
T = 1024

ck = torch.load(CKPT, map_location="cuda", weights_only=False)
cfg = ck["cfg"]
model, mcfg = build_model("memory", **cfg)
model.load_state_dict(ck["model"])
model.eval().cuda()
n_layer, s = cfg["n_layer"], mcfg.s
print("checkpoint step", ck["step"], "| layers", n_layer, "| grid", s)

ds = FinewebData("/root/data/fineweb10B", T, val=True)
gen = torch.Generator().manual_seed(1234)
acc = torch.zeros(n_layer, s, s, device="cuda")
cnt = torch.zeros(n_layer, s, s, device="cuda")
pos = torch.arange(T, device="cuda")

n_tok = 0
with torch.no_grad():
    for _ in range(N_CHUNKS):
        x, _ = ds.sample(gen, BATCH)
        idx = x.cuda()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.token_embedding(idx) + model.position_embedding(pos)[None]
            for li, blk in enumerate(model.blocks):
                u = h + model.eta_attn * blk.attn(blk.ln_1(h))
                z = blk.ln_2(u)
                r, feat, _hidden = blk.memory_forward(z)  # feat: [B*T,1,s,s]
                a = feat.abs().mean(0)[0].float()         # [s,s]
                acc[li] += a
                cnt[li] += (a > a.mean()).float()
                h = u + model.eta_mem * blk.gamma * r
        n_tok += idx.numel()
    print("tokens used:", n_tok)

usage = (acc / N_CHUNKS).cpu().numpy()          # [L, s, s] mean |response|
frac = (cnt / N_CHUNKS).cpu().numpy()           # fraction of tokens above mean

# --- stats ---
stats = []
for li in range(n_layer):
    m = usage[li]
    flat = m.reshape(-1)
    order = np.sort(flat)[::-1]
    top10 = order[: int(0.1 * len(order))].sum() / flat.sum()
    stats.append({
        "layer": li,
        "mean": float(flat.mean()),
        "cv": float(flat.std() / (abs(flat.mean()) + 1e-9)),
        "top10_share": float(top10),
        "max_over_median": float(flat.max() / (np.median(flat) + 1e-9)),
    })
print(json.dumps(stats, indent=1))

# --- render ---
def ramp(v):
    """light (unused) -> deep red -> near black (heavily used)."""
    stops = [(0.0, (248, 248, 245)), (0.35, (250, 205, 120)),
             (0.65, (190, 60, 45)), (1.0, (25, 8, 8))]
    for i in range(len(stops) - 1):
        a, ca = stops[i]
        b, cb = stops[i + 1]
        if a <= v <= b:
            t = (v - a) / (b - a)
            return tuple(int(ca[k] + (cb[k] - ca[k]) * t) for k in range(3))
    return stops[-1][1]


SCALE = 6
CELL = s * SCALE
PAD = 14
COLS, ROWS = 4, 3
W = COLS * (CELL + PAD) + PAD
H = ROWS * (CELL + PAD + 22) + PAD + 34
img = Image.new("RGB", (W, H), (255, 255, 255))
draw = ImageDraw.Draw(img)
draw.text((PAD, 10), "M1 window usage per layer (dark = heavily used)  step %d  %.1fM tokens"
          % (ck["step"], n_tok / 1e6), fill=(20, 20, 20))

for li in range(n_layer):
    m = usage[li]
    lo, hi = np.percentile(m, 1), m.max()
    v = np.clip((m - lo) / (hi - lo + 1e-9), 0, 1)
    arr = np.zeros((s, s, 3), dtype=np.uint8)
    for i in range(s):
        for j in range(s):
            arr[i, j] = ramp(float(v[i, j]))
    tile = Image.fromarray(arr).resize((CELL, CELL), Image.NEAREST)
    r_, c_ = divmod(li, COLS)
    x0 = PAD + c_ * (CELL + PAD)
    y0 = PAD + 34 + r_ * (CELL + PAD + 22)
    img.paste(tile, (x0, y0))
    draw.text((x0, y0 - 14),
              "L%02d  mean %.3f  top10%% %.2f" % (li, stats[li]["mean"], stats[li]["top10_share"]),
              fill=(40, 40, 40))

img.save(OUT)
print("saved", OUT, img.size)
