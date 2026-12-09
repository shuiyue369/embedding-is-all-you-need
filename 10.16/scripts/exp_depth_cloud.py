# -*- coding: utf-8 -*-
"""深度 × r：训练完**立刻**测逐层表示云，区分两种坍缩。

  行有效秩 row_eff_rank ：每个 token 内部，r 行张成的有效维数（上限 r）
                          -> 掉到 1 = 这个 token 的 r 行变成同一个向量
  云参与比 cloud_PR      ：所有 token 的表示当点云，协方差特征值的参与比
                          -> 掉下来 = 整个表示空间被压进少数方向（真·特征坍缩）

配置：blocks ∈ {2,4} × r ∈ {4,8}，d=256，词表 1000，5M token，种子 0。
为了能测逐层表示，这里复制 exp_final_lm.run 的训练循环，但**保留模型不释放**。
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
from rowmodel_pg import RowTransformerPG  # noqa
from exp_final_lm import evaluate, lr_at, no_decay  # noqa

DEV = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def layer_stats(m, val_ids, n_batch=8, batch=32, block=128):
    m.eval()
    chunks = []
    for i, (x, _) in enumerate(corpora.make_lm_batches(val_ids, block, batch,
                                                      n_batch, seed=7)):
        x = x.to(DEV)
        chunks.append([s.float().cpu() for s in m.forward_rows(x)])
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
                ((lam.sum(-1) ** 2) / (lam ** 2).sum(-1).clamp_min(1e-30))
                .mean().item(), 3)
        flat = z.reshape(-1, r * d)
        flat = flat - flat.mean(0, keepdim=True)
        if flat.shape[0] > 8192:
            flat = flat[:8192]
        sv = torch.linalg.svdvals(flat)
        lam = sv ** 2
        ent["cloud_PR_flat"] = round(
            float((lam.sum() ** 2) / (lam ** 2).sum().clamp_min(1e-30)), 2)
        pm = z.mean(1)
        pm = pm - pm.mean(0, keepdim=True)
        sv2 = torch.linalg.svdvals(pm[:8192])
        lam2 = sv2 ** 2
        ent["cloud_PR_rowmean"] = round(
            float((lam2.sum() ** 2) / (lam2 ** 2).sum().clamp_min(1e-30)), 2)
        out.append(ent)
    m.train()
    return out


def train(r, n_blocks, tokens, vocab, seed=0, batch=32, block=128, lr=1.5e-3):
    pl = corpora.load_poems(0)
    tr_p, va_p = pl[:-1000], pl[-1000:]
    stoi, itos = corpora.build_char_vocab(tr_p, max_vocab=vocab)
    tr = corpora.encode_stream(tr_p, stoi)
    va = corpora.encode_stream(va_p, stoi)
    torch.manual_seed(seed)
    random.seed(seed)
    m = RowTransformerPG(len(itos), d=256, r=r, n_blocks=n_blocks, n_heads=4,
                         causal=True, readout="mean").to(DEV)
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
    return {"blocks": n_blocks, "r": r, "params": npar, "steps": steps,
            "tokens_seen": steps * batch * block, "val_loss": round(vl, 4),
            "ppl": round(math.exp(min(vl, 20)), 3), "top1": round(a1, 4),
            "top5": round(a5, 4), "train_loss": round(runl / steps, 4),
            "secs": round(time.time() - t0, 1), "layers": stats}, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks-list", default="2,4")
    ap.add_argument("--r-list", default="4,8")
    ap.add_argument("--tokens", type=int, default=5000000)
    ap.add_argument("--vocab", type=int, default=1000)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "depth_cloud2.json"))
    args = ap.parse_args()
    print(f"device={DEV} tokens={args.tokens}")
    print(f"{'blocks':>7}{'r':>3}{'参数量':>11}{'val':>9}{'ppl':>9}"
          f"{'top1':>8}{'top5':>8}{'秒':>7}")
    res = []
    for nb in [int(z) for z in args.blocks_list.split(",")]:
        for r in [int(z) for z in args.r_list.split(",")]:
            rec, m = train(r, nb, args.tokens, args.vocab)
            print(f"{nb:>7}{r:>3}{rec['params']:>11,}{rec['val_loss']:>9.4f}"
                  f"{rec['ppl']:>9.2f}{rec['top1']*100:>7.2f}%"
                  f"{rec['top5']*100:>7.2f}%{rec['secs']:>7.0f}", flush=True)
            print(f"        逐层 行有效秩 : "
                  f"{[z.get('row_eff_rank') for z in rec['layers']]}")
            print(f"        逐层 云PR(摊平): "
                  f"{[z['cloud_PR_flat'] for z in rec['layers']]}")
            print(f"        逐层 云PR(行均): "
                  f"{[z['cloud_PR_rowmean'] for z in rec['layers']]}", flush=True)
            res.append(rec)
            del m
            torch.cuda.empty_cache()
    json.dump(res, open(args.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
