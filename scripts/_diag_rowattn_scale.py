# -*- coding: utf-8 -*-
"""诊断：逐行注意力为什么爆炸/不学习。

假设：逐行版每头只对 nh=8 维求和（标量版对 r*nh 求和），
若输入 q/k 的尺度不变，则分数方差小 r 倍 -> std 小 sqrt(r) 倍
-> 用 1/sqrt(nh) 放缩后比标量版"大 sqrt(r) 倍"
-> softmax 更尖 -> 梯度消失 -> 不学习。

本脚本实测两版的：分数 std、softmax 熵比、max-prob、以及梯度范数。
"""
import math
import os
import random
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exp_depth_collapse  # noqa: F401
from exp_r_only import ROnlyLM  # noqa
from exp_depth_collapse import load_poems, build_char_vocab, make_batches, DEV  # noqa

V = 2500
D = 64
H = 8
NH = D // H


@torch.no_grad()
def probe_scores(model, ids):
    """逐 block 统计：q/k std、分数 std、softmax 熵比、max-prob、每头分布数"""
    has_tau = hasattr(model.blocks[0], "tau")
    out = []
    for blk in model.blocks:
        B, T = ids.shape
        m = model.r
        h = blk._norm(blk.ln1, model.emb_row(model.emb_up(model.tok(ids)))
                      if False else None) if False else None
        out.append(None)
    return out


def build(ra, r, seed=0):
    torch.manual_seed(seed)
    return ROnlyLM(V, r, D, n_blocks=1, p=200, p_out=256, mlp_hidden=256,
                   n_heads=H, norm="row", row_attn=ra).to(DEV)


@torch.no_grad()
def stats_scores(model, ids):
    B, T = ids.shape
    r, n, Hh = model.r, model.d, model.blocks[0].H
    nh = n // Hh
    blk = model.blocks[0]
    # 与 ROnlyLM.forward 完全一致的嵌入
    u = model.emb_up(model.tok(ids))                       # (B,T,p_out)
    e = torch.einsum("...i,ji->...j", u, model.emb_row.weight)
    e = e[..., None, :].expand(B, T, r, n)
    e = e * model.row_scale[None, None, :, None] + model.row_bias[None, None]
    x = e.reshape(B, T, r * n) + model.pos[:T][None]
    xm = x.reshape(B, T, r, n)
    h = blk._norm(blk.ln1, xm)
    q, k = blk.q(h), blk.k(h)
    # 逐头
    if getattr(blk, "row_attn", False):
        qr = q.reshape(B, T, r * Hh, nh).permute(0, 2, 1, 3)
        kr = k.reshape(B, T, r * Hh, nh).permute(0, 2, 1, 3)
        raw = torch.einsum("bkif,bkjf->bkij", qr, kr)
        div = math.sqrt(nh)
    else:
        qh = q.reshape(B, T, r, Hh, nh).permute(0, 1, 3, 2, 4)
        kh = k.reshape(B, T, r, Hh, nh).permute(0, 1, 3, 2, 4)
        raw = torch.einsum("bthml,bshml->bhts", qh, kh)
        div = math.sqrt(r * nh)
    sc = raw / div
    cm = torch.triu(torch.ones(T, T, dtype=torch.bool, device=ids.device), 1)
    sc = sc.masked_fill(cm, float("-inf"))
    att = sc.softmax(-1)
    ent = -(att.clamp_min(1e-12).log() * att).sum(-1)
    return {"heads": raw.shape[1], "q_std": q.std().item(), "k_std": k.std().item(),
            "raw_std": raw.std().item(), "scaled_std": sc[torch.isfinite(sc)].std().item(),
            "entropy_ratio": (ent / math.log(T)).mean().item(),
            "maxprob": att.max(-1).values.mean().item(),
            "divisor": div}


poems = load_poems(3000)
stoi, itos = build_char_vocab(poems, max_vocab=V)
Vv = len(itos)
g = random.Random(0)
x, y = next(make_batches(poems[:-300], stoi, 128, 16, g, 1))
x = x.to(DEV)

print(f"d={D} H={H} nh={NH}  (1 block, 随机初始化)")
print(f"{'注意':>6}{'r':>4}{'头数':>6}{'放缩除数':>10}{'q std':>8}{'k std':>8}"
      f"{'raw std':>9}{'放缩后std':>11}{'熵比':>8}{'maxprob':>9}")
for ra in (False, True):
    for r in (4, 8, 16):
        m = build(ra, r)
        s = stats_scores(m, x)
        tag = "逐行" if ra else "标量"
        print(f"{tag:>6}{r:>4}{s['heads']:>6}{s['divisor']:>10.3f}"
              f"{s['q_std']:>8.3f}{s['k_std']:>8.3f}{s['raw_std']:>9.2f}"
              f"{s['scaled_std']:>11.3f}{s['entropy_ratio']:>8.3f}"
              f"{s['maxprob']:>9.4f}")
        del m
        torch.cuda.empty_cache()

print()
print(f"参考：均匀分布的 maxprob = 1/T = {1/128:.4f}，熵比 = 1.0")
print("若 maxprob 远大于 1/T 且熵比远小于 1 -> softmax 太尖 -> 梯度消失")
