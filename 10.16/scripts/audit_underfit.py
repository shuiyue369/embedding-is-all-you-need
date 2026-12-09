# -*- coding: utf-8 -*-
"""两个诊断：
  1. 5M token 是不是严重欠训练？（把 std 模型训到 20M token 看 ppl 降多少）
  2. <unk> 对 ppl 的贡献有多大？（拆开 <unk> / 非 <unk> 的损失）
"""
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import corpora  # noqa
from rowmodel_final import StdTransformer  # noqa

DEV = "cuda"
LR = 1.5e-3


def lr_at(s, steps, base=LR):
    warm = max(20, int(steps * 0.06))
    if s < warm:
        return base * (s + 1) / warm
    q = (s - warm) / max(1, steps - warm)
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * q)))


@torch.no_grad()
def ev(m, ids, block=128, batch=16, nb=8):
    m.eval()
    tot = n = unk_tot = unk_n = 0.0
    c1 = c5 = nt = 0
    for x, y in corpora.make_lm_batches(ids, block, batch, nb, seed=99):
        x, y = x.to(DEV), y.to(DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = m(x)
        o = o.float()
        l = F.cross_entropy(o.reshape(-1, o.shape[-1]), y.reshape(-1),
                            reduction="none")
        tot += l.sum().item()
        n += y.numel()
        mask = (y.reshape(-1) == 1)
        unk_tot += l[mask].sum().item()
        unk_n += mask.sum().item()
        p = o.reshape(-1, o.shape[-1])
        c1 += (p.argmax(-1) == y.reshape(-1)).sum().item()
        c5 += (p.topk(5, -1).indices == y.reshape(-1)[:, None]).any(-1).sum().item()
        nt += y.numel()
    m.train()
    return {"loss": tot / n, "ppl": math.exp(min(tot / n, 20)),
            "unk_frac": unk_n / n, "unk_loss": (unk_tot / unk_n if unk_n else 0),
            "unk_ppl": math.exp(min(unk_tot / unk_n, 20)) if unk_n else 0,
            "top1": c1 / nt, "top5": c5 / nt}


def train_to(tokens, vocab=1000, blocks=3, d=256, batch=16, block=128, seed=0):
    pl = corpora.load_poems(0)
    tr_p, va_p = pl[:-1000], pl[-1000:]
    stoi, itos = corpora.build_char_vocab(tr_p, max_vocab=vocab)
    tr = corpora.encode_stream(tr_p, stoi)
    va = corpora.encode_stream(va_p, stoi)
    torch.manual_seed(seed)
    random.seed(seed)
    m = StdTransformer(len(itos), d=d, n_blocks=blocks, causal=True).to(DEV)
    steps = max(50, tokens // (batch * block))
    opt = torch.optim.AdamW(m.parameters(), lr=LR, betas=(0.9, 0.95),
                            weight_decay=0.1)
    g = corpora.make_lm_batches(tr, block, batch, steps, seed=seed + 1)
    m.train()
    t0 = time.time()
    for i, (x, y) in enumerate(g):
        x, y = x.to(DEV), y.to(DEV)
        for gg in opt.param_groups:
            gg["lr"] = lr_at(i, steps)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = m(x)
            loss = F.cross_entropy(o.reshape(-1, o.shape[-1]), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    r = ev(m, va)
    r.update({"tokens": steps * batch * block, "secs": round(time.time() - t0, 1),
              "params": sum(p.numel() for p in m.parameters())})
    del m
    torch.cuda.empty_cache()
    return r


if __name__ == "__main__":
    print("=== std 模型（3 block, d=256, 单头, RoPE, vocab=1000）训到不同 token 量 ===")
    print(f"{'tokens':>10}{'ppl':>9}{'<unk>占比':>11}{'<unk>的ppl':>12}"
          f"{'非unk ppl':>11}{'top1':>8}{'top5':>8}{'秒':>7}")
    for tok in (1_000_000, 5_000_000, 20_000_000):
        r = train_to(tok)
        # 非 unk 的位置：用总损失和 unk 损失反推
        # L = f_u * L_u + (1-f_u) * L_n  ->  L_n = (L - f_u*L_u)/(1-f_u)
        Lu = math.log(max(r["unk_ppl"], 1e-9))
        Ln = (r["loss"] - r["unk_frac"] * Lu) / max(1e-9, 1 - r["unk_frac"])
        print(f"{r['tokens']:>10,}{r['ppl']:>9.2f}{r['unk_frac']*100:>10.2f}%"
              f"{r['unk_ppl']:>12.2f}{math.exp(Ln):>11.2f}"
              f"{r['top1']*100:>7.2f}%{r['top5']*100:>7.2f}%{r['secs']:>7.0f}",
              flush=True)
