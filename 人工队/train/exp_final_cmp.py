# -*- coding: utf-8 -*-
"""最终对照实验：普通 transformer block  vs  多维注意力 + 多维 MLP

  基线 : StdTransformer        单头注意力 + 标准 MLP + LayerNorm，r=1（每 token 一个 d 维向量）
  实验1: MatrixTransformerWide 跨行注意力（L 维 softmax）+ **多维 MLP(3d)** + 逐行 RMSNorm，r=4
  实验2: MatrixTransformerWide 同上但 MLP 换成逐行标准 MLP（base），r=4  <- 分离"多维MLP"的贡献
  实验3: MatrixTransformerWide 跨行注意力 + 3dlin（三维但不加激活），r=4  <- 验证激活是否必需

深度 3 block、d=256、单头、同样 token 预算、同样优化器。
指标：验证损失、**top-5 准确率**、top-1、逐层行有效秩。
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

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def no_decay(n):
    return ("g1" in n or "g2" in n or n.endswith(".gf") or "row_emb" in n
            or "bias" in n or "ln" in n)


def lr_at(s, steps, base):
    warm = max(20, int(steps * 0.06))
    if s < warm:
        return base * (s + 1) / warm
    q = (s - warm) / max(1, steps - warm)
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * q)))


@torch.no_grad()
def evaluate(m, ids, block, batch, nb=8, seed=99):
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
        k = min(5, p.shape[-1])
        c5 += (p.topk(k, -1).indices == y.reshape(-1)[:, None]).any(-1).sum().item()
    m.train()
    return tot / n, c1 / n, c5 / n


@torch.no_grad()
def layer_ranks(m, ids):
    m.eval()
    st = m.forward_rows(ids.to(DEV))
    out = []
    for li, s in enumerate(st):
        N, T, r, d = s.shape
        e = {"layer": li}
        if r > 1:
            z = s.reshape(-1, r, d).float()
            zc = z - z.mean(1, keepdim=True)
            sv = torch.linalg.svdvals(zc)
            lam = sv ** 2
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


def build(kind, vocab, d, r, blocks, mlp):
    from rowmodel_final import MatrixTransformerWide, StdTransformer
    if kind == "std":
        return StdTransformer(vocab, d=d, n_blocks=blocks, causal=True).to(DEV)
    return MatrixTransformerWide(vocab, d=d, r=r, n_blocks=blocks, mlp=mlp,
                                 causal=True).to(DEV)


def train(kind, r, mlp, blocks, tokens, vocab, d=256, seed=0, batch=16,
          block=128, lr=1.5e-3):
    pl = corpora.load_poems(0)
    tr_p, va_p = pl[:-1000], pl[-1000:]
    stoi, itos = corpora.build_char_vocab(tr_p, max_vocab=vocab)
    tr = corpora.encode_stream(tr_p, stoi)
    va = corpora.encode_stream(va_p, stoi)
    torch.manual_seed(seed)
    random.seed(seed)
    m = build(kind, len(itos), d, r, blocks, mlp)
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
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda")):
            o = m(x)
            loss = F.cross_entropy(o.reshape(-1, o.shape[-1]), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        runl += loss.item()
    vl, a1, a5 = evaluate(m, va, block, batch)
    ranks = layer_ranks(m, torch.randint(0, len(itos), (batch, block)))
    rec = {"kind": kind, "r": r, "mlp": mlp, "blocks": blocks, "d": d,
           "params": npar, "steps": steps, "tokens_seen": steps * batch * block,
           "batch": batch, "block": block, "vocab": len(itos),
           "train_loss": round(runl / steps, 4), "val_loss": round(vl, 4),
           "ppl": round(math.exp(min(vl, 20)), 3), "top1": round(a1, 4),
           "top5": round(a5, 4), "secs": round(time.time() - t0, 1),
           "layers": ranks}
    del m
    torch.cuda.empty_cache()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="std,mat3d,matbase,mat3dlin")
    ap.add_argument("--r", type=int, default=4)
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--tokens", type=int, default=5000000)
    ap.add_argument("--vocab", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "final_cmp.jsonl"))
    args = ap.parse_args()
    cfgs = {"std": ("std", 1, "base"),
            "matbase": ("mat", args.r, "base"),
            "mat3dlin": ("mat", args.r, "3dlin"),
            "mat3d": ("mat", args.r, "3d")}
    print(f"device={DEV} tokens={args.tokens} batch={args.batch} "
          f"blocks={args.blocks} d=256 单头", flush=True)
    print(f"{'配置':>10}{'r':>3}{'参数量':>11}{'tok:par':>8}{'train':>9}{'val':>9}"
          f"{'ppl':>9}{'top1':>8}{'top5':>8}{'末层行秩':>9}{'秒':>7}", flush=True)
    for w in args.which.split(","):
        kind, r, mlp = cfgs[w]
        rec = train(kind, r, mlp, args.blocks, args.tokens, args.vocab,
                    batch=args.batch)
        rec["tag"] = w
        L = rec["layers"]
        print(f"{w:>10}{rec['r']:>3}{rec['params']:>11,}"
              f"{rec['tokens_seen']/rec['params']:>8.1f}"
              f"{rec['train_loss']:>9.4f}{rec['val_loss']:>9.4f}"
              f"{rec['ppl']:>9.2f}{rec['top1']*100:>7.2f}%"
              f"{rec['top5']*100:>7.2f}%"
              f"{str(L[-1].get('row_eff_rank','-')):>9}{rec['secs']:>7.0f}",
              flush=True)
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
