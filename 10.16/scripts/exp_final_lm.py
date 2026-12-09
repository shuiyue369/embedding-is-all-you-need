# -*- coding: utf-8 -*-
"""最终实验 A：语言模型上 r 扫描 × 逐行 gain 开关（d=256，行共享权重，20M token）。

为什么加"逐行 gain"这个对照：
  用户的设计里行与行共享同一组 d×d 权重（[30]：每行各学一套投影会违背初衷）。
  但这样一来，"行"唯一的身份来源就是加性扰动，而每层归一化会把它压掉。
  实测（logs/_row_use2.txt, 1000 步 r=8）：
    · 逐行 QKV bias 放大 25 倍 → 几乎无变化；
    · 每行一套**乘性** gain（初始化 1.0）→ val_loss 5.14 → 4.74，同时行有效秩保持 6.1/8。
  乘性 gain 只花 r×d 个参数（r=16 时 4096 个，占总量 0.2%），
  不破坏"block 参数与 r 无关"，所以是一个值得报告的改进。

用法：python exp_final_lm.py --tokens 20000000
"""
import argparse
import json
import math
import os
import random
import sys
import time
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import corpora  # noqa
from rowmodel import RowBlock, RowTransformer  # noqa
from rowmodel_pg import RowTransformerPG  # noqa

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def no_decay(n):
    return ("g1" in n or "g2" in n or n.endswith(".gf") or "row_emb" in n
            or "bias" in n)


def lr_at(s, steps, base):
    warm = max(20, int(steps * 0.06))
    if s < warm:
        return base * (s + 1) / warm
    q = (s - warm) / max(1, steps - warm)
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * q)))


@torch.no_grad()
def evaluate(m, ids, block, batch, nb=10, seed=99):
    """返回 (平均损失, top-1 准确率, top-5 准确率)

    top-5：模型对下一个字给出的概率最高的 5 个 token 里含有正确答案即算命中。
    """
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
        pred = o.reshape(-1, o.shape[-1])
        c1 += (pred.argmax(-1) == y.reshape(-1)).sum().item()
        k = min(5, pred.shape[-1])
        topk = pred.topk(k, dim=-1).indices
        c5 += (topk == y.reshape(-1)[:, None]).any(-1).sum().item()
    m.train()
    return tot / n, c1 / n, c5 / n


@torch.no_grad()
def diag(m, ids):
    """逐层行健康度：每一层输出上，r 行的有效秩 / 行间余弦 / 逐行输出差异。"""
    m.eval()
    r, d = m.r, m.d
    states = m.forward_rows(ids)          # [(B,T,r,d)] × (blocks+1)
    out = {"per_layer": []}
    for li, x in enumerate(states):
        z = x.reshape(-1, r, d).float()
        zc = z - z.mean(1, keepdim=True)
        ent = {"layer": li, "spread": round(
            (zc.norm(dim=-1).mean() / z.mean(1, keepdim=True).norm(dim=-1)
             .mean().clamp_min(1e-9)).item(), 4)}
        if r > 1:
            zn = zc / zc.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            c = torch.matmul(zn, zn.transpose(-1, -2)).abs()
            ent["row_abs_cos"] = round(
                ((c.sum() - c.diagonal(dim1=-2, dim2=-1).sum())
                 / (c.shape[0] * r * (r - 1))).item(), 4)
            sv = torch.linalg.svdvals(zc)
            lam = sv ** 2
            ent["row_eff_rank"] = round(
                ((lam.sum(-1) ** 2) / (lam ** 2).sum(-1).clamp_min(1e-30))
                .mean().item(), 3)
            ent["row_eff_rank_norm"] = round(ent["row_eff_rank"] / r, 4)
        per = torch.einsum("brd,vd->brv", z, m.tok.weight)
        ent["row_logit_ratio"] = round(
            ((per - per.mean(1, keepdim=True)).abs().mean()
             / per.abs().mean().clamp_min(1e-9)).item(), 4)
        out["per_layer"].append(ent)
    last = out["per_layer"][-1]
    out.update({k: v for k, v in last.items() if k != "layer"})
    m.train()
    return out


def run(r, per_row_gain, tokens, vocab, poems, steps=None, batch=32, block=128,
        lr=1.5e-3, seed=0, lr_sweep=None, readout="sum", readout_row_init=0.0,
        n_blocks=2):
    pl = corpora.load_poems(poems) if poems else corpora.load_poems()
    tr_p, va_p = pl[:-1000], pl[-1000:]
    stoi, itos = corpora.build_char_vocab(tr_p, max_vocab=vocab)
    tr = corpora.encode_stream(tr_p, stoi)
    va = corpora.encode_stream(va_p, stoi)
    torch.manual_seed(seed)
    random.seed(seed)
    m = RowTransformerPG(len(itos), d=256, r=r, n_blocks=n_blocks, n_heads=4,
                         causal=True, per_row_gain=per_row_gain, readout=readout,
                         readout_row_init=readout_row_init).to(DEV)
    npar = sum(p.numel() for p in m.parameters())
    steps = steps or max(50, tokens // (batch * block))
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
    vl, vacc, vacc5 = evaluate(m, va, block, batch)
    ids = torch.randint(0, len(itos), (16, block), device=DEV)
    dg = diag(m, ids)
    rec = {"task": "poetry_lm", "r": r, "d": 256,
           "blocks": m.n_blocks, "heads_per_row": 4,
           "total_heads": 4 * r, "sem_dim": r * 256, "per_row_gain": per_row_gain,
           "readout": readout, "readout_row_init": readout_row_init,
           "vocab": len(itos), "params": npar, "steps": steps,
           "tokens_seen": steps * batch * block,
           "token_param_ratio": round(steps * batch * block / npar, 2),
           "epochs_over_data": round(steps * batch * block / max(1, len(tr)), 2),
           "lr": lr, "seed": seed, "train_loss": round(runl / steps, 4),
           "val_loss": round(vl, 4), "val_ppl": round(math.exp(min(vl, 20)), 3),
           "val_acc": round(vacc, 4), "val_acc_top5": round(vacc5, 4),
           "secs": round(time.time() - t0, 1), **dg}
    del m, opt
    torch.cuda.empty_cache()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r-list", default="1,2,4,8,16")
    ap.add_argument("--tokens", type=int, default=20000000)
    ap.add_argument("--vocab", type=int, default=1000)
    ap.add_argument("--poems", type=int, default=0)
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--per-row-gain", default="0,1",
                    help="逗号分隔，例如 '0' 只跑关闭逐行 gain 的那一档")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "lm_final.jsonl"))
    args = ap.parse_args()
    print(f"device={DEV} tokens={args.tokens} vocab={args.vocab} "
          f"blocks={args.blocks}", flush=True)
    print(f"{'r':>3}{'blocks':>7}{'逐行gain':>10}{'参数量':>11}{'tok:par':>9}"
          f"{'train':>9}{'val':>9}{'ppl':>9}{'top1':>8}{'top5':>8}"
          f"{'行余弦':>9}{'行秩':>7}{'秒':>7}")
    for r in [int(z) for z in args.r_list.split(",")]:
        for prg in [bool(int(z)) for z in args.per_row_gain.split(",")]:
            rec = run(r, prg, args.tokens, args.vocab, args.poems,
                      n_blocks=args.blocks)
            print(f"{r:>3}{rec['blocks']:>7}{str(prg):>10}{rec['params']:>11,}"
                  f"{rec['token_param_ratio']:>8.1f}:{rec['train_loss']:>9.4f}"
                  f"{rec['val_loss']:>9.4f}{rec['val_ppl']:>9.2f}"
                  f"{rec['val_acc']*100:>7.2f}%{rec['val_acc_top5']*100:>7.2f}%"
                  f"{rec.get('row_abs_cos','-'):>9}"
                  f"{rec.get('row_eff_rank','-'):>7}{rec['secs']:>7.0f}", flush=True)
            with open(args.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
