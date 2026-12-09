# -*- coding: utf-8 -*-
"""行间交流算子对照实验。

要回答：给 r 行之间加上线性/非线性的交流之后，
  (a) 行还会不会在第 0 层就塌成一行？
  (b) 指标（val_loss / top-1 / top-5）会不会动？

配置：d=256，词表 1000，5M token，种子 0，逐行 gain 关闭，读出 = 行平均。
变量：row_mix ∈ {none, linear, lowrank, hyper} × blocks ∈ {2,4} × r ∈ {4,8}
"""
import argparse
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
from rowmodel import RowBlock  # noqa
from exp_final_lm import evaluate, lr_at, no_decay  # noqa
from rowmodel_mix import RowTransformerMix  # noqa

DEV = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def layer_stats(m, val_ids, n_batch=8, batch=32, block=128):
    """逐层：行有效秩 / 行间余弦 / 逐行 logit 差异"""
    m.eval()
    chunks = []
    for i, (x, _) in enumerate(corpora.make_lm_batches(val_ids, block, batch,
                                                      n_batch, seed=7)):
        chunks.append([s.float().cpu() for s in m.forward_rows(x.to(DEV))])
        if i + 1 >= n_batch:
            break
    L = len(chunks[0])
    out = []
    for li in range(L):
        S = torch.cat([c[li] for c in chunks], 0)
        N, T, r, d = S.shape
        z = S.reshape(-1, r, d)
        ent = {"layer": li}
        if r > 1:
            zc = z - z.mean(1, keepdim=True)
            sv = torch.linalg.svdvals(zc)
            lam = sv ** 2
            ent["row_eff_rank"] = round(
                float(((lam.sum(-1) ** 2) / (lam ** 2).sum(-1).clamp_min(1e-30)).mean()), 3)
            zn = zc / zc.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            c = torch.matmul(zn, zn.transpose(-1, -2)).abs()
            ent["row_abs_cos"] = round(
                float((c.sum() - c.diagonal(dim1=-2, dim2=-1).sum())
                      / (c.shape[0] * r * (r - 1))), 4)
        out.append(ent)
    m.train()
    return out


def train(r, n_blocks, row_mix, tokens, vocab, seed=0, batch=32, block=128,
          lr=1.5e-3, mix_rank=2, mix_hidden=64):
    pl = corpora.load_poems(0)
    tr_p, va_p = pl[:-1000], pl[-1000:]
    stoi, itos = corpora.build_char_vocab(tr_p, max_vocab=vocab)
    tr = corpora.encode_stream(tr_p, stoi)
    va = corpora.encode_stream(va_p, stoi)
    torch.manual_seed(seed)
    random.seed(seed)
    m = RowTransformerMix(len(itos), d=256, r=r, n_blocks=n_blocks, n_heads=4,
                          causal=True, readout="mean", row_mix=row_mix,
                          mix_rank=mix_rank, mix_hidden=mix_hidden).to(DEV)
    npar = sum(p.numel() for p in m.parameters())
    steps = max(50, tokens // (batch * block))
    decay, ndecay = [], []
    for n, p in m.named_parameters():
        (ndecay if (no_decay(n) or p.ndim <= 1) else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                             {"params": ndecay, "weight_decay": 0.0}],
                            lr=lr, betas=(0.9, 0.95))
    g = corpora.make_lm_batches(tr, block, batch, steps, seed=seed + 1)
    m.train()
    t0 = time.time()
    runl = 0.0
    for i, (x, y) in enumerate(g):
        x, y = x.to(DEV), y.to(DEV)
        for gg in opt.param_groups:
            gg["lr"] = lr_at(i, steps, lr)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = m(x)
            loss = F.cross_entropy(o.reshape(-1, o.shape[-1]), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        runl += loss.item()
    vl, a1, a5 = evaluate(m, va, block, batch)
    stats = layer_stats(m, va, block=block)
    rec = {"blocks": n_blocks, "r": r, "row_mix": row_mix, "params": npar,
           "steps": steps, "tokens_seen": steps * batch * block,
           "val_loss": round(vl, 4), "ppl": round(math.exp(min(vl, 20)), 3),
           "top1": round(a1, 4), "top5": round(a5, 4),
           "train_loss": round(runl / steps, 4),
           "secs": round(time.time() - t0, 1), "layers": stats}
    del m
    torch.cuda.empty_cache()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mix-list", default="none,linear,lowrank,hyper")
    ap.add_argument("--blocks-list", default="4")
    ap.add_argument("--r-list", default="8")
    ap.add_argument("--tokens", type=int, default=5000000)
    ap.add_argument("--vocab", type=int, default=1000)
    ap.add_argument("--mix-rank", type=int, default=2)
    ap.add_argument("--mix-hidden", type=int, default=64)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "row_mix.jsonl"))
    args = ap.parse_args()
    print(f"device={DEV} tokens={args.tokens} mix_rank={args.mix_rank} "
          f"mix_hidden={args.mix_hidden}", flush=True)
    print(f"{'blocks':>7}{'r':>3}{'混行方式':>12}{'参数量':>11}{'val':>9}"
          f"{'ppl':>9}{'top1':>8}{'top5':>8}{'末层行秩':>9}{'末层余弦':>9}{'秒':>7}",
          flush=True)
    for nb in [int(z) for z in args.blocks_list.split(",")]:
        for r in [int(z) for z in args.r_list.split(",")]:
            for mx in args.mix_list.split(","):
                rec = train(r, nb, mx, args.tokens, args.vocab,
                            mix_rank=args.mix_rank, mix_hidden=args.mix_hidden)
                print(f"{nb:>7}{r:>3}{mx:>12}{rec['params']:>11,}"
                      f"{rec['val_loss']:>9.4f}{rec['ppl']:>9.2f}"
                      f"{rec['top1']*100:>7.2f}%{rec['top5']*100:>7.2f}%"
                      f"{str(rec['layers'][-1].get('row_eff_rank','-')):>9}"
                      f"{str(rec['layers'][-1].get('row_abs_cos','-')):>9}"
                      f"{rec['secs']:>7.0f}", flush=True)
                print(f"          逐层行有效秩: "
                      f"{[z.get('row_eff_rank') for z in rec['layers']]}", flush=True)
                with open(args.out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
