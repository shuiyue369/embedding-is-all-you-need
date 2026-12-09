# -*- coding: utf-8 -*-
"""在大语料（THUCNews）上做深度对照训练，带过拟合早停。

与 train_long.py 的区别：
  · 语料可切（--corpus poetry|thuc），THUCNews 用 corpora_thuc
  · 深度可到 2/3/5，便于验证"5 block 才学得会"的假设
  · 记录每层的行有效秩（只对矩阵版）

用法：
  # 普通 transformer，5 block
  python train_thuc.py --kind std --blocks 5 --tokens 60000000
  # 矩阵版，5 block
  python train_thuc.py --kind mat --mlp 3d --r 4 --blocks 5 --tokens 60000000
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
sys.path.insert(0, os.path.join(ROOT, "models"))
sys.path.insert(0, HERE)
import corpora  # 诗歌语料
import corpora_thuc  # THUCNews
from rowmodel_final import MatrixTransformerWide, StdTransformer  # noqa

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def no_decay(n):
    return ("g1" in n or "g2" in n or n.endswith(".gf") or "row_emb" in n
            or "bias" in n or "ln" in n or "norm" in n)


def lr_at(s, steps, base):
    warm = max(50, int(steps * 0.02))
    if s < warm:
        return base * (s + 1) / warm
    q = (s - warm) / max(1, steps - warm)
    return base * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * q)))


@torch.no_grad()
def ev(m, ids, block, batch, nb=8, seed=12345):
    m.eval()
    tot, n, c1, c5 = 0.0, 0, 0, 0
    for x, y in make_batches(ids, block, batch, nb, seed=seed):
        x, y = x.to(DEV), y.to(DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda")):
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
def layer_ranks(m, ids):
    if not hasattr(m, "forward_rows"):
        return []
    m.eval()
    st = m.forward_rows(ids.to(DEV))
    out = []
    for li, s in enumerate(st):
        N, T, r, d = s.shape
        e = {"layer": li}
        if r > 1:
            z = s.reshape(-1, r, d).float()
            zc = z - z.mean(1, keepdim=True)
            lam = torch.linalg.svdvals(zc) ** 2
            e["row_eff_rank"] = round(float(
                ((lam.sum(-1) ** 2) / (lam ** 2).sum(-1).clamp_min(1e-30)).mean()), 3)
            zn = zc / zc.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            c = torch.matmul(zn, zn.transpose(-1, -2)).abs()
            e["row_abs_cos"] = round(float(
                (c.sum() - c.diagonal(dim1=-2, dim2=-1).sum())
                / (c.shape[0] * r * (r - 1))), 4)
        out.append(e)
    m.train()
    return out


def make_batches(ids, block, batch, steps, seed=0):
    if CORPUS == "thuc":
        return corpora_thuc.make_lm_batches(ids, block, batch, steps, seed=seed)
    return corpora.make_lm_batches(ids, block, batch, steps, seed=seed)


def load_data(corpus, vocab):
    if corpus == "thuc":
        docs = corpora_thuc.load_thucnews()
        tr_p, va_p = docs[:-800], docs[-800:]
        stoi, itos = corpora_thuc.build_char_vocab(tr_p, max_vocab=vocab)
        tr = corpora_thuc.encode_stream(tr_p, stoi)
        va = corpora_thuc.encode_stream(va_p, stoi)
        return tr, va, len(itos)
    pl = corpora.load_poems(0)
    tr_p, va_p = pl[:-1000], pl[-1000:]
    stoi, itos = corpora.build_char_vocab(tr_p, max_vocab=vocab)
    return (corpora.encode_stream(tr_p, stoi),
            corpora.encode_stream(va_p, stoi), len(itos))


CORPUS = "thuc"


def main():
    global CORPUS
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="thuc", choices=["poetry", "thuc"])
    ap.add_argument("--kind", default="std", choices=["std", "mat"])
    ap.add_argument("--r", type=int, default=4)
    ap.add_argument("--mlp", default="3d", choices=["base", "3d", "3dlin"])
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--tokens", type=int, default=60000000)
    ap.add_argument("--vocab", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "train_thuc.jsonl"))
    args = ap.parse_args()
    CORPUS = args.corpus

    tr, va, V = load_data(args.corpus, args.vocab)
    unk = float((va == 1).sum()) / len(va) * 100
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if args.kind == "std":
        m = StdTransformer(V, d=args.d, n_blocks=args.blocks, causal=True).to(DEV)
    else:
        m = MatrixTransformerWide(V, d=args.d, r=args.r, n_blocks=args.blocks,
                                  mlp=args.mlp, causal=True).to(DEV)
    npar = sum(p.numel() for p in m.parameters())
    steps = max(50, args.tokens // (args.batch * args.block))
    tag = f"{args.corpus}_{args.kind}{args.blocks}" + \
          (f"_r{args.r}_{args.mlp}" if args.kind == "mat" else "")
    print(f"device={DEV} tag={tag} vocab={V}(<unk> {unk:.2f}%) params={npar:,} "
          f"steps={steps} tokens={steps*args.batch*args.block:,} "
          f"遍数≈{steps*args.batch*args.block/len(tr):.2f}", flush=True)
    print(f"{'step':>7}{'tokens':>12}{'train':>9}{'val':>9}{'ppl':>9}"
          f"{'top1':>8}{'top5':>8}{'分':>6}", flush=True)
    decay, ndecay = [], []
    for n, p in m.named_parameters():
        (ndecay if (no_decay(n) or p.ndim <= 1) else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                             {"params": ndecay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95))
    g = make_batches(tr, args.block, args.batch, steps, seed=args.seed + 1)
    m.train()
    t0 = time.time()
    runl = 0.0
    best = float("inf")
    bad = 0
    for i, (x, y) in enumerate(g):
        x, y = x.to(DEV), y.to(DEV)
        for gg in opt.param_groups:
            gg["lr"] = lr_at(i, steps, args.lr)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda")):
            o = m(x)
            loss = F.cross_entropy(o.reshape(-1, o.shape[-1]), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        runl += loss.item()
        if (i + 1) % args.eval_every == 0 or (i + 1) == steps:
            trl = runl / (i + 1)
            vl, a1, a5 = ev(m, va, args.block, args.batch)
            rec = {"tag": tag, "corpus": args.corpus, "kind": args.kind,
                   "blocks": args.blocks, "d": args.d,
                   "r": args.r if args.kind == "mat" else 1, "mlp": args.mlp,
                   "step": i + 1, "tokens": (i + 1) * args.batch * args.block,
                   "train_loss": round(trl, 4), "val_loss": round(vl, 4),
                   "ppl": round(math.exp(min(vl, 20)), 3),
                   "top1": round(a1, 4), "top5": round(a5, 4),
                   "epochs": round((i + 1) * args.batch * args.block / len(tr), 3),
                   "secs": round(time.time() - t0, 1), "params": npar,
                   "vocab": V, "unk_pct": round(unk, 2)}
            with open(args.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            flag = ""
            if vl < best - 1e-4:
                best = vl
                bad = 0
            else:
                bad += 1
                flag = f" (未改善 {bad}/{args.patience})"
            print(f"{i+1:>7}{rec['tokens']:>12,}{trl:>9.4f}{vl:>9.4f}"
                  f"{rec['ppl']:>9.2f}{a1*100:>7.2f}%{a5*100:>7.2f}%"
                  f"{rec['secs']/60:>6.1f}{flag}", flush=True)
            if bad >= args.patience:
                print(f"\n早停：val 连续 {args.patience} 次未改善（best={best:.4f}）",
                      flush=True)
                break
    # 收尾：逐层行有效秩
    ranks = layer_ranks(m, torch.randint(0, V, (args.batch, args.block)))
    print(f"\n最佳 val_loss = {best:.4f}  ppl = {math.exp(min(best,20)):.2f}",
          flush=True)
    if ranks and ranks[0].get("row_eff_rank") is not None:
        print("逐层行有效秩:", [z.get("row_eff_rank") for z in ranks], flush=True)
    with open(args.out.replace(".jsonl", f"_{tag}_ranks.json"), "w",
              encoding="utf-8") as f:
        json.dump(ranks, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
