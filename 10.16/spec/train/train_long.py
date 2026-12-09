# -*- coding: utf-8 -*-
"""长训练 + 过拟合监控（词表 2000）。

要点：
  · vocab = 2000（不是 1000）
  · 训练过程中定期测 train/val 损失，**一旦 val 连续多个检查点不再改善就停**（早停）
  · 每次检查点写一条 jsonl，含 step / tokens / train_loss / val_loss / top1 / top5
  · 记录"语料重复遍数"，用于判断是否背数据

用法：
  python train_long.py --kind std --tokens 60000000 --vocab 2000
  python train_long.py --kind mat --mlp 3d --r 4 --tokens 60000000 --vocab 2000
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
ROOT = os.path.dirname(os.path.dirname(HERE))          # 工作区根
sys.path.insert(0, os.path.join(ROOT, "人工队", "models"))
sys.path.insert(0, HERE)
import corpora  # noqa
from rowmodel_final import MatrixTransformerWide, StdTransformer  # noqa

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def no_decay(n):
    return ("g1" in n or "g2" in n or n.endswith(".gf") or "row_emb" in n
            or "bias" in n or "ln" in n)


def lr_at(s, steps, base):
    warm = max(20, int(steps * 0.02))          # 长训练时 warmup 缩短到 2%
    if s < warm:
        return base * (s + 1) / warm
    q = (s - warm) / max(1, steps - warm)
    return base * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * q)))


@torch.no_grad()
def ev(m, ids, block, batch, nb=8, seed=12345):
    """固定 seed 的验证集评估（同一批数据，可比较）"""
    m.eval()
    tot, n, c1, c5 = 0.0, 0, 0, 0
    for x, y in corpora.make_lm_batches(ids, block, batch, nb, seed=seed):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="std", choices=["std", "mat"])
    ap.add_argument("--r", type=int, default=4)
    ap.add_argument("--mlp", default="base", choices=["base", "3d", "3dlin"])
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--tokens", type=int, default=60000000)
    ap.add_argument("--vocab", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--patience", type=int, default=6,
                    help="验证损失连续这么多个检查点没改善就早停")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "人工队", "results",
                                                  "train_long.jsonl"))
    args = ap.parse_args()

    pl = corpora.load_poems(0)
    tr_p, va_p = pl[:-1000], pl[-1000:]
    stoi, itos = corpora.build_char_vocab(tr_p, max_vocab=args.vocab)
    tr = corpora.encode_stream(tr_p, stoi)
    va = corpora.encode_stream(va_p, stoi)
    V = len(itos)
    unk = sum(1 for i in va if i == 1)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if args.kind == "std":
        m = StdTransformer(V, d=args.d, n_blocks=args.blocks, causal=True).to(DEV)
    else:
        m = MatrixTransformerWide(V, d=args.d, r=args.r, n_blocks=args.blocks,
                                  mlp=args.mlp, causal=True).to(DEV)
    npar = sum(p.numel() for p in m.parameters())
    steps = max(50, args.tokens // (args.batch * args.block))
    decay, ndecay = [], []
    for n, p in m.named_parameters():
        (ndecay if (no_decay(n) or p.ndim <= 1) else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                             {"params": ndecay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95))
    g = corpora.make_lm_batches(tr, args.block, args.batch, steps,
                                seed=args.seed + 1)
    tag = f"{args.kind}" + (f"_r{args.r}_{args.mlp}" if args.kind == "mat" else "")
    print(f"device={DEV} tag={tag} vocab={V}(<unk> {unk/len(va)*100:.2f}%) "
          f"params={npar:,} steps={steps} tokens={steps*args.batch*args.block:,} "
          f"epochs≈{(steps*args.batch*args.block)/len(tr):.2f}", flush=True)
    print(f"{'step':>7}{'tokens':>12}{'train':>9}{'val':>9}{'ppl':>9}"
          f"{'top1':>8}{'top5':>8}{'秒':>7}", flush=True)
    m.train()
    t0 = time.time()
    runl = 0.0
    best = float("inf")
    bad = 0
    hist = []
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
            rec = {"tag": tag, "step": i + 1, "tokens": (i + 1) * args.batch * args.block,
                   "train_loss": round(trl, 4), "val_loss": round(vl, 4),
                   "ppl": round(math.exp(min(vl, 20)), 3),
                   "top1": round(a1, 4), "top5": round(a5, 4),
                   "epochs": round((i + 1) * args.batch * args.block / len(tr), 3),
                   "secs": round(time.time() - t0, 1), "params": npar,
                   "vocab": V, "blocks": args.blocks, "d": args.d,
                   "r": args.r if args.kind == "mat" else 1, "mlp": args.mlp}
            hist.append(rec)
            with open(args.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            flag = ""
            if vl < best - 1e-4:
                best = vl
                bad = 0
            else:
                bad += 1
                flag = f"  (val 未改善 {bad}/{args.patience})"
            print(f"{i+1:>7}{rec['tokens']:>12,}{trl:>9.4f}{vl:>9.4f}"
                  f"{rec['ppl']:>9.2f}{a1*100:>7.2f}%{a5*100:>7.2f}%"
                  f"{rec['secs']:>7.0f}{flag}", flush=True)
            if bad >= args.patience:
                print(f"\n早停：val_loss 已连续 {args.patience} 个检查点未改善"
                      f"（best={best:.4f}）", flush=True)
                break
    print(f"\n完成。最佳 val_loss = {best:.4f}  ppl = {math.exp(min(best,20)):.2f}", flush=True)
    json.dump(hist, open(args.out.replace(".jsonl", f"_{tag}_hist.json"), "w",
                         encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
