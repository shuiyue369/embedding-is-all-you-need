import math
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/root/mm26/code")
from mm26_sparsewidth import SparseWidthLM

CKPT = "/root/mm26/runs/sparse_s101_latest.pt"
va = np.load("/root/mm26/data/docs_mini_val.npy")
ck = torch.load(CKPT, map_location="cpu", weights_only=False)
m = SparseWidthLM(vocab=6400, d=512, n_stream=4, n_blocks=8, n_heads=8,
                  n_kv=2, hd=64, inter=1408, token_attn=True)
m.load_state_dict(ck["model"])
m.cuda().eval()
scales = (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50)
print("checkpoint step", ck["step"], flush=True)


def evaluate(n_docs, with_scales=False):
    ces = torch.zeros(len(scales) if with_scales else 1, dtype=torch.float64)
    nb = 0
    top1 = top5 = 0
    with torch.no_grad():
        for start in range(0, n_docs, 8):
            ids = torch.as_tensor(np.asarray(va[start:start + 8]), dtype=torch.long).cuda()
            labels = ids[:, 1:]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = m(ids[:, :-1])
            o = o.float()
            valid = labels != 0
            for j, scale in enumerate(scales if with_scales else (m.logit_scale,)):
                logits = o * (scale / m.logit_scale)
                ce = F.cross_entropy(logits.reshape(-1, 6400), labels.reshape(-1),
                                     ignore_index=0, reduction="sum")
                ces[j] += ce.item()
            nb += valid.sum().item()
            if not with_scales:
                pred = o.argmax(-1)
                top1 += ((pred == labels) & valid).sum().item()
                top = o.topk(5, -1).indices
                top5 += ((top == labels.unsqueeze(-1)).any(-1) & valid).sum().item()
    result = [float(x / nb) for x in ces]
    if with_scales:
        return result
    return result[0], top1 / nb, top5 / nb


print("=== full validation: trained gates ===", flush=True)
normal = evaluate(len(va), with_scales=True)
print("scale sweep", list(zip(scales, normal)), flush=True)
default_normal = normal[scales.index(m.logit_scale)]

original = [b.intra_gate.item() for b in m.blocks]
with torch.no_grad():
    for b in m.blocks:
        b.intra_gate.zero_()
print("=== full validation: all token-internal gates zero ===", flush=True)
zero = evaluate(len(va), with_scales=True)
print("scale sweep", list(zip(scales, zero)), flush=True)
default_zero = zero[scales.index(m.logit_scale)]
print("normal minus zero-gate CE", default_normal - default_zero,
      "(negative means token-internal attention helps)", flush=True)
with torch.no_grad():
    for b, value in zip(m.blocks, original):
        b.intra_gate.fill_(value)

print("=== per-layer gate ablation, first 256 validation documents ===", flush=True)
base = evaluate(256)[0]
print("normal", base, flush=True)
for layer in range(8):
    with torch.no_grad():
        m.blocks[layer].intra_gate.zero_()
    value = evaluate(256)[0]
    print("ablate layer", layer, "CE", value, "delta", value - base, flush=True)
    with torch.no_grad():
        m.blocks[layer].intra_gate.fill_(original[layer])
with torch.no_grad():
    for b in m.blocks:
        b.intra_gate.zero_()
value = evaluate(256)[0]
print("ablate all", value, "delta", value - base, flush=True)
