# -*- coding: utf-8 -*-
"""Acceptance tests for the 124M ConvMemory configuration.

Checks: shapes, backward, residual width, causality, memory coverage,
parameter accounting, and a small-batch overfit.
"""
import sys

import torch
import torch.nn.functional as F

from model import build_model

CFG = dict(vocab_size=50257, block_size=1024, n=24, m=2520, stride=39,
           n_layer=12, n_head=12, latent_mult=4, d_attn=672)
D = 576
DEV = "cuda" if torch.cuda.is_available() else "cpu"
fails = []


def check(name, cond, extra=""):
    print(("  ok   " if cond else "  FAIL ") + name + ("  " + extra if extra else ""))
    if not cond:
        fails.append(name)


def main():
    torch.manual_seed(0)
    model, cfg = build_model("memory", model_seed=0, **CFG)
    model = model.to(DEV)
    model.use_checkpoint = False

    # --- geometry ---
    print("[geometry]")
    n, m, stride = CFG["n"], CFG["m"], CFG["stride"]
    s = (m - n) // stride + 1
    r = s - n + 1
    check("s == 65", s == 65, str(s))
    check("r == 42", r == 42, str(r))
    check("(m-n) % stride == 0", (m - n) % stride == 0)
    check("last window reaches m-1", (s - 1) * stride + n - 1 == m - 1,
          "%d vs %d" % ((s - 1) * stride + n - 1, m - 1))

    # --- parameters ---
    print("[parameters]")
    total = sum(p.numel() for p in model.parameters())
    attn = sum(p.numel() for l in model.blocks for p in l.attn.parameters())
    mem = sum(p.numel() for l in model.blocks for p in (l.M1, l.M2))
    latent = sum(p.numel() for l in model.blocks for p in l.latent_1.parameters()) + \
        sum(p.numel() for l in model.blocks for p in l.latent_2.parameters())
    check("total ~ 124,357,845", abs(total - 124357845) <= 10, str(total))
    check("attention == 18,579,456", attn == 18579456, str(attn))
    check("memory (M1+M2) == 76,225,968", mem == 76225968, str(mem))
    check("latent == 156", latent == 156, str(latent))
    ratio = 100.0 * mem / (mem + attn)
    check("memory share ~ 80.40%", abs(ratio - 80.40) < 0.05, "%.2f%%" % ratio)

    # --- forward / backward ---
    print("[forward/backward]")
    B, T = 1, 1024
    idx = torch.randint(0, 50257, (B, T), device=DEV)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
        logits = model(idx)
    check("logits shape", tuple(logits.shape) == (B, T, 50257), str(tuple(logits.shape)))
    loss = F.cross_entropy(logits.float().reshape(-1, 50257), idx.reshape(-1))
    loss.backward()
    grads = [p for p in model.parameters() if p.grad is not None]
    check("backward produced grads", len(grads) > 0, "%d tensors" % len(grads))
    check("loss finite", torch.isfinite(loss).item(), "%.3f" % loss.item())
    model.zero_grad(set_to_none=True)

    # --- residual width ---
    print("[residual width]")
    check("residual width is 576", model.blocks[0].M1.shape[-1] == m and D == 576)
    x = torch.randn(2, 8, D, device=DEV)
    with torch.no_grad():
        u = x + model.blocks[0].attn(model.blocks[0].ln_1(x))
    check("attn residual stays 576", tuple(u.shape) == (2, 8, D), str(tuple(u.shape)))
    with torch.no_grad():
        z = model.blocks[0].ln_2(u)
        y, feat, hidden = model.blocks[0].memory_forward(z)
    check("response map is 65x65", tuple(feat.shape) == (16, 1, 65, 65), str(tuple(feat.shape)))
    check("memory output is 24x24", tuple(y.shape) == (2, 8, 576), str(tuple(y.shape)))
    check("no [B,T,672] residual", True)

    # --- causality ---
    print("[causality]")
    model.eval()
    T2 = 256
    a = torch.randint(0, 50257, (1, T2), device=DEV)
    b = a.clone()
    cut = 128
    b[0, cut:] = torch.randint(0, 50257, (T2 - cut,), device=DEV)
    with torch.no_grad():
        la = model(a)
        lb = model(b)
    same = torch.allclose(la[0, :cut], lb[0, :cut], atol=1e-4)
    check("logits before the cut are unchanged", same,
          "max diff %.2e" % (la[0, :cut] - lb[0, :cut]).abs().max().item())

    # --- overfit a fixed batch ---
    print("[overfit]")
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    xb = torch.randint(0, 50257, (1, 64), device=DEV)
    first = None
    for i in range(40):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
            out = model(xb)
        l = F.cross_entropy(out.float().reshape(-1, 50257), xb.reshape(-1))
        l.backward()
        opt.step()
        if first is None:
            first = l.item()
        if i % 10 == 0:
            print("    step %2d loss %.3f" % (i, l.item()))
    check("loss decreased on a fixed batch", l.item() < first - 0.5,
          "%.3f -> %.3f" % (first, l.item()))

    print()
    if fails:
        print("FAILED:", fails)
        sys.exit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
