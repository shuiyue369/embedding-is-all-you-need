# -*- coding: utf-8 -*-
"""初始化健康度检查：各 r 的初始损失 / logits 尺度 / 行是否分化 / 前 200 步是否稳定。

要求：
  · 初始损失 ≈ ln(V)（不能随 r 恶化，否则 r 大时训练一开始就崩）；
  · 初始 logits std 与 r 无关（数值稳定、softmax 温度可比）；
  · 行间余弦 < 1（行真的不同，否则加 r 等于复制）。
"""
import math
import os
import sys
import warnings

import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rowmodel import RowBlock, RowTransformer  # noqa

DEV = "cuda" if torch.cuda.is_available() else "cpu"
V = 1000


def stats(r, d=256, blocks=2, lr=1.5e-3, steps=200, batch=32, T=128, seed=0):
    torch.manual_seed(seed)
    m = RowTransformer(V, d=d, r=r, n_blocks=blocks, n_heads=4, causal=True).to(DEV)
    ids = torch.randint(0, V, (batch, T), device=DEV)
    tgt = torch.randint(0, V, (batch, T), device=DEV)
    m.eval()
    with torch.no_grad():
        o = m(ids).float()
        init_loss = F.cross_entropy(o.reshape(-1, o.shape[-1]), tgt.reshape(-1)).item()
        init_std = o.std().item()
        h = m.tok(ids)[:, :, None, :] + (m.row_emb * r ** -0.5)[None, None]
        x0 = h
        for blk in m.blocks:
            h = blk(h, causal=True)
        cos0 = row_cos(h)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, betas=(0.9, 0.95))
    warm = max(10, int(steps * 0.06))
    m.train()
    worst = 0.0
    for i in range(steps):
        lr_now = lr * (i + 1) / warm if i < warm else \
            lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (i - warm) / max(1, steps - warm))))
        for g in opt.param_groups:
            g["lr"] = lr_now
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = m(ids)
            loss = F.cross_entropy(o.reshape(-1, o.shape[-1]), tgt.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        worst = max(worst, loss.item())
        if not math.isfinite(loss.item()):
            break
    m.eval()
    with torch.no_grad():
        h = m.tok(ids)[:, :, None, :] + (m.row_emb * r ** -0.5)[None, None]
        for blk in m.blocks:
            h = blk(h, causal=True)
        cos1 = row_cos(h)
        pr = eff_rank(h)
        o = m(ids).float()
        fin_loss = F.cross_entropy(o.reshape(-1, o.shape[-1]), tgt.reshape(-1)).item()
    del m, opt
    torch.cuda.empty_cache()
    return init_loss, init_std, cos0, cos1, pr, worst, fin_loss


def row_cos(h):
    B, T, r, d = h.shape
    if r == 1:
        return float("nan")
    z = h.reshape(-1, r, d).float()
    z = z - z.mean(1, keepdim=True)
    zn = z / z.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    c = torch.matmul(zn, zn.transpose(-1, -2)).abs()
    return ((c.sum() - c.diagonal(dim1=-2, dim2=-1).sum())
            / (c.shape[0] * r * (r - 1))).item()


def eff_rank(h):
    B, T, r, d = h.shape
    if r == 1:
        return float("nan")
    z = h.reshape(-1, r, d).float()
    z = z - z.mean(1, keepdim=True)
    sv = torch.linalg.svdvals(z)
    lam = sv ** 2
    return ((lam.sum(-1) ** 2) / (lam ** 2).sum(-1).clamp_min(1e-30)).mean().item()


if __name__ == "__main__":
    print(f"device={DEV}  d=256 2block mlp4  lr=1.5e-3  200 步记忆任务")
    print(f"{'r':>4}{'初始损失':>10}{'初始logitStd':>14}{'初始行余弦':>12}"
          f"{'200步后行余弦':>14}{'行有效秩':>10}{'训练最差损失':>14}{'末损失':>10}")
    for r in (1, 2, 4, 8, 12, 16, 32):
        a, b, c, e, f, g, hh = stats(r)
        print(f"{r:>4}{a:>10.3f}{b:>14.4f}{c:>12.3f}{e:>14.3f}{f:>10.2f}"
              f"{g:>14.3f}{hh:>10.3f}", flush=True)
