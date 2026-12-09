# -*- coding: utf-8 -*-
"""跨行注意力（用户设计）对照实验。

对照：
  cross : Q/K/V 是 r×d 矩阵、softmax 沿行维 j 做、L×L 右上角整块掩码（用户设计）
  old   : 现在的实现（每行各自在 L 个 token 上做 softmax，行与行零交流）

规模：d=256，L=128，batch 16（score 是 B·L²·r²，r 大时吃显存），
      vocab=1000，1.2M token，4 block。对照 r=1（标准注意力，两版应当同构）。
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
from exp_final_lm import lr_at, no_decay  # noqa
from rowmodel_cross import CrossRowTransformer  # noqa
from rowmodel_pg import RowTransformerPG  # noqa

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def build(kind, vocab, r, blocks, n_heads=4, qk_norm=True):
    if kind == "cross":
        return CrossRowTransformer(vocab, d=256, r=r, n_blocks=blocks,
                                   n_heads=n_heads, causal=True,
                                   qk_norm=qk_norm, readout="mean").to(DEV)
    return RowTransformerPG(vocab, d=256, r=r, n_blocks=blocks, n_heads=4,
                            causal=True, readout="mean").to(DEV)


@torch.no_grad()
def evaluate(m, ids, block, batch, nb=8, seed=99):
    m.eval()
    tot, n, c1, c5 = 0.0, 0, 0, 0
    for x, y in corpora.make_lm_batches(ids, block, batch, nb, seed=seed):
        x, y = x.to(DEV), y.to(DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = m(x)
        o = o.float()
        tot += F.cross_entropy(o.reshape(-1, o.shape[-1]), y.reshape(-1),
                               reduction="sum").item()
        n += y.numel()
        p = o.reshape(-1, o.shape[-1])
        c1 += (p.argmax(-1) == y.reshape(-1)).sum().item()
        c5 += (p.topk(5, -1).indices == y.reshape(-1)[:, None]).any(-1).sum().item()
    m.train()
    return tot / n, c1 / n, c5 / n


@torch.no_grad()
def layer_ranks(m, ids, batch=16):
    """逐层行有效秩 / 行间余弦（用 forward_rows 拿每层表示）"""
    m.eval()
    if not hasattr(m, "forward_rows"):
        return []
    x = ids[:batch].to(DEV)
    st = m.forward_rows(x)
    out = []
    for li, s in enumerate(st):
        N, T, r, d = s.shape
        z = s.reshape(-1, r, d).float()
        ent = {"layer": li}
        if r > 1:
            zc = z - z.mean(1, keepdim=True)
            sv = torch.linalg.svdvals(zc)
            lam = sv ** 2
            ent["row_eff_rank"] = round(float(
                ((lam.sum(-1) ** 2) / (lam ** 2).sum(-1).clamp_min(1e-30)).mean()), 3)
            zn = zc / zc.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            c = torch.matmul(zn, zn.transpose(-1, -2)).abs()
            ent["row_abs_cos"] = round(float(
                (c.sum() - c.diagonal(dim1=-2, dim2=-1).sum())
                / (c.shape[0] * r * (r - 1))), 4)
        out.append(ent)
    m.train()
    return out


def train(kind, r, blocks, tokens, vocab, seed=0, batch=16, block=128,
          lr=1.5e-3, qk_norm=True):
    pl = corpora.load_poems(0)
    tr_p, va_p = pl[:-1000], pl[-1000:]
    stoi, itos = corpora.build_char_vocab(tr_p, max_vocab=vocab)
    tr = corpora.encode_stream(tr_p, stoi)
    va = corpora.encode_stream(va_p, stoi)
    torch.manual_seed(seed)
    random.seed(seed)
    m = build(kind, len(itos), r, blocks, qk_norm=qk_norm)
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
    ranks = layer_ranks(m, torch.randint(0, len(itos), (batch, block), device=DEV))
    rec = {"kind": kind, "r": r, "blocks": blocks, "params": npar, "steps": steps,
           "tokens_seen": steps * batch * block, "batch": batch, "block": block,
           "vocab": len(itos), "train_loss": round(runl / steps, 4),
           "val_loss": round(vl, 4), "ppl": round(math.exp(min(vl, 20)), 3),
           "top1": round(a1, 4), "top5": round(a5, 4),
           "secs": round(time.time() - t0, 1), "layers": ranks}
    del m
    torch.cuda.empty_cache()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", default="cross,old")
    ap.add_argument("--r-list", default="1,4,8")
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=1200000)
    ap.add_argument("--vocab", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--qk-norm", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "cross_attn.jsonl"))
    args = ap.parse_args()
    print(f"device={DEV} tokens={args.tokens} batch={args.batch} "
          f"blocks={args.blocks} qk_norm={args.qk_norm}", flush=True)
    print(f"{'实现':>7}{'r':>3}{'参数量':>11}{'tok:par':>8}{'train':>9}{'val':>9}"
          f"{'ppl':>9}{'top1':>8}{'top5':>8}{'末层行秩':>9}{'末层余弦':>9}{'秒':>7}",
          flush=True)
    for kind in args.kinds.split(","):
        for r in [int(z) for z in args.r_list.split(",")]:
            rec = train(kind, r, args.blocks, args.tokens, args.vocab,
                        batch=args.batch, qk_norm=bool(args.qk_norm))
            L = rec["layers"]
            pr = L[-1].get("row_eff_rank") if L else None
            cs = L[-1].get("row_abs_cos") if L else None
            print(f"{kind:>7}{r:>3}{rec['params']:>11,}"
                  f"{rec['tokens_seen']/rec['params']:>8.1f}"
                  f"{rec['train_loss']:>9.4f}{rec['val_loss']:>9.4f}"
                  f"{rec['ppl']:>9.2f}{rec['top1']*100:>7.2f}%"
                  f"{rec['top5']*100:>7.2f}%{str(pr):>9}{str(cs):>9}"
                  f"{rec['secs']:>7.0f}", flush=True)
            print(f"        逐层行有效秩: {[z.get('row_eff_rank') for z in L]}",
                  flush=True)
            with open(args.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
