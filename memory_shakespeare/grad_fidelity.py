# -*- coding: utf-8 -*-
"""Is the backward signal actually correct? fp32 vs bf16 vs fp16, and grad SNR."""
import torch
import torch.nn.functional as F

from data import load_byte_dataset
from model import build_model

DEV = "cuda"
torch.manual_seed(0)
model, cfg = build_model("memory", vocab_size=256, n=14, m=794, stride=12,
                         n_layer=7, n_head=7, latent_mult=4, block_size=64)
model = model.to(DEV)
print("params", sum(p.numel() for p in model.parameters()))

tok, train_ids, val_ids = load_byte_dataset("data/enwik8/enwik8", 2_000_000, 90_000_000, 100_000)
T = 64
g = torch.Generator().manual_seed(7)
starts = torch.randint(0, len(train_ids) - T - 1, (8,), generator=g)
x = torch.stack([train_ids[s:s + T] for s in starts]).to(DEV).long()
y = torch.stack([train_ids[s + 1:s + 1 + T] for s in starts]).to(DEV).long()

GROUPS = {"embed": ["token_embedding", "position_embedding"],
          "attn": ["c_attn", "c_proj"],
          "memory": ["M1", "M2", "latent"],
          "ln": ["ln"], "gates": ["eta", "gamma"]}


def group_of(name):
    for k, pats in GROUPS.items():
        if any(p in name for p in pats):
            return k
    return "other"


def grads(dtype, scaler=False):
    model.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=dtype, enabled=dtype is not None):
        logits = model(x)
        loss = F.cross_entropy(logits.float().reshape(-1, 256), y.reshape(-1))
    if scaler:
        s = torch.amp.GradScaler("cuda")
        s.scale(loss).backward()
        s.unscale_(torch.optim.SGD(model.parameters(), lr=0.0))
    else:
        loss.backward()
    return {n: p.grad.detach().float().clone() for n, p in model.named_parameters()
            if p.grad is not None}, loss.item()


ref, _ = grads(None)
for dtype, tag, sc in ((torch.bfloat16, "bf16", False), (torch.float16, "fp16+scaler", True)):
    cur, _ = grads(dtype, scaler=sc)
    print("\n[%s] vs fp32 gradient fidelity" % tag)
    for grp in ("embed", "attn", "memory", "ln", "gates"):
        a = torch.cat([ref[n].flatten() for n in ref if group_of(n) == grp])
        b = torch.cat([cur[n].flatten() for n in cur if group_of(n) == grp])
        cos = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
        rel = ((a - b).norm() / (a.norm() + 1e-12)).item()
        print("  %-7s cos %.6f   relerr %.4f   |g| %.3e" % (grp, cos, rel, a.norm().item()))

print("\n[gradient SNR across micro-batches] (cos of grads from two disjoint halves)")
model.zero_grad(set_to_none=True)
for half in (slice(0, 4), slice(4, 8)):
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits = model(x[half])
        loss = F.cross_entropy(logits.float().reshape(-1, 256), y[half].reshape(-1))
    loss.backward()
    if half.start == 0:
        g1 = {n: p.grad.detach().float().clone() for n, p in model.named_parameters() if p.grad is not None}
        model.zero_grad(set_to_none=True)
    else:
        g2 = {n: p.grad.detach().float().clone() for n, p in model.named_parameters() if p.grad is not None}
for grp in ("embed", "attn", "memory", "ln", "gates"):
    a = torch.cat([g1[n].flatten() for n in g1 if group_of(n) == grp])
    b = torch.cat([g2[n].flatten() for n in g2 if group_of(n) == grp])
    print("  %-7s cos(half1, half2) %.4f" % (grp, torch.nn.functional.cosine_similarity(a, b, dim=0).item()))
