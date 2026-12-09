# -*- coding: utf-8 -*-
"""主实验 A：诗词字符级语言模型上的 r 扫描（d 固定 256，每行 4 头）。

变量只有 r：
  · d = 256（第一轮锁死）
  · 每个 token 的状态 = r × 256 的语义矩阵
  · 所有行共享同一组 d×d 线性变换  → block 参数量与 r 无关
  · 注意力逐行独立，总头数 = 4r，放缩 1/sqrt(64)
  · 位置：RoPE（作用在 d 轴上，零参数、与 r 无关）
  · 输出：每行各自投影回 token，再对 r 求和

两种 token 预算协议：
  --ratio 20      → tokens = 20 × params（用户要求的 20:1，r 越大跑得越久）
  --tokens N      → 所有 r 用同一个 token 预算（控制算力，看"给定算力时最优 r")

用法：
  python train_lm.py --r 4 --ratio 20 --tag ratio20
  python train_lm.py --r-list 1,2,4,8,12,16 --tokens 10000000 --tag eq10M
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
import torch.nn.functional as F

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import corpora  # noqa
from rowmodel import RowTransformer, param_breakdown  # noqa

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def lr_at(step, steps, base, warm_frac=0.06, min_mult=0.1):
    warm = max(20, int(steps * warm_frac))
    if step < warm:
        return base * (step + 1) / warm
    q = (step - warm) / max(1, steps - warm)
    return base * (min_mult + (1 - min_mult) * 0.5 * (1 + math.cos(math.pi * q)))


def no_decay(name):
    return (name.endswith(".g1") or name.endswith(".g2") or name.endswith(".gf")
            or name.endswith(".row_emb") or name.endswith(".bias")
            or name.endswith("tok.weight"))


def build_optimizer(model, lr, wd):
    decay, ndecay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (ndecay if (no_decay(n) or p.ndim <= 1) else decay).append(p)
    return torch.optim.AdamW([{"params": decay, "weight_decay": wd},
                              {"params": ndecay, "weight_decay": 0.0}],
                             lr=lr, betas=(0.9, 0.95))


@torch.no_grad()
def evaluate(model, ids, block, batch, nb=10, seed=999, vocab=None, loss_mask=None):
    model.eval()
    rng = random.Random(seed)
    tot, n, correct, total = 0.0, 0, 0, 0
    for x, y in corpora.make_lm_batches(ids, block, batch, nb, seed=seed):
        x, y = x.to(DEV), y.to(DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda")):
            o = model(x)
        o = o.float()
        l = F.cross_entropy(o.reshape(-1, o.shape[-1]), y.reshape(-1),
                            reduction="sum")
        tot += l.item()
        n += y.numel()
        correct += (o.argmax(-1) == y).sum().item()
        total += y.numel()
    model.train()
    return tot / n, correct / total


@torch.no_grad()
def row_diagnostics(model, ids, n_tok=4096):
    """行是否真的分化：逐 token 把 r 个 d 维向量堆起来，做 SVD 看有效秩。"""
    model.eval()
    B, T = ids.shape
    x = model.tok(ids)[:, :, None, :] + model.row_emb[None, None]
    for blk in model.blocks:
        x = blk(x, causal=model.causal)
    x = x.reshape(-1, model.r, model.d).float()
    if x.shape[0] > n_tok:
        x = x[:n_tok]
    x = x - x.mean(dim=1, keepdim=True)
    r = model.r
    out = {"row_eff_rank": None, "row_eff_rank_max": float(r),
           "row_abs_cos": None, "row_norm_cv": None}
    nrm = x.norm(dim=-1)
    out["row_norm_cv"] = round(float((nrm.std(-1) /
                                      nrm.mean(-1).clamp_min(1e-6)).mean()), 4)
    if r == 1:
        return out
    sv = torch.linalg.svdvals(x)                       # (N, min(r,d))
    lam = sv ** 2
    pr = (lam.sum(-1) ** 2) / (lam ** 2).sum(-1).clamp_min(1e-30)
    xn = x / nrm[..., None].clamp_min(1e-6)
    cos = torch.matmul(xn, xn.transpose(-1, -2)).abs()
    off = (cos.sum(dim=(-1, -2)) - cos.diagonal(dim1=-2, dim2=-1).sum(-1)) / max(1, r * (r - 1))
    out["row_eff_rank"] = round(float(pr.mean()), 3)
    out["row_abs_cos"] = round(float(off.mean()), 4)
    model.train()
    return out


def run_one(args, r, stoi, itos, train_ids, val_ids, out_dir):
    V = len(itos)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    model = RowTransformer(V, d=args.d, r=r, n_blocks=args.blocks,
                           n_heads=args.heads, mlp_ratio=args.mlp_ratio,
                           dropout=args.dropout, qk_norm=args.qk_norm,
                           causal=True, row_scale=args.row_scale,
                           readout_scale=args.readout_scale).to(DEV)
    npar = model.num_params()
    if args.tokens > 0:
        steps = args.steps
    elif args.steps > 0:
        steps = args.steps
    else:
        steps = max(50, int(round(npar * args.ratio / (args.batch * args.block))))
    tok_seen = steps * args.batch * args.block
    uniq = len(train_ids)
    tag = f"r{r:02d}_d{args.d}_b{args.blocks}_s{args.seed}"
    ck = os.path.join(out_dir, "ckpt_lm_" + tag + ".pt")
    log = os.path.join(out_dir, "log_lm_" + tag + ".txt")
    rec = {"task": "poetry_lm", "r": r, "d": args.d, "heads_per_row": args.heads,
           "total_heads": r * args.heads, "sem_dim": r * args.d,
           "blocks": args.blocks, "seed": args.seed, "params": npar,
           "steps": steps, "tokens_seen": tok_seen, "batch": args.batch,
           "block": args.block, "vocab": V,
           "token_param_ratio": round(tok_seen / npar, 2),
           "epochs_over_data": round(tok_seen / max(1, uniq), 2),
           "qk_norm": args.qk_norm, "row_scale": args.row_scale,
           "lr": args.lr, "dropout": args.dropout, "label_smoothing": args.ls,
           "arch": "row_shared_W_perrow_attn_rope_tied",
           "breakdown": param_breakdown(model)}

    fh = open(log, "a", encoding="utf-8")
    def P(*a):
        s = " ".join(str(z) for z in a)
        print(s, flush=True)
        fh.write(s + "\n")
        fh.flush()
    P(f"\n===== r={r} d={args.d} blocks={args.blocks} =====")
    P(f"params={npar:,} steps={steps} tokens={tok_seen/1e6:.2f}M "
      f"tok:par={rec['token_param_ratio']}:1 epochs={rec['epochs_over_data']} "
      f"总头数={r*args.heads}")
    P("params breakdown: " + json.dumps(rec["breakdown"]))

    opt = build_optimizer(model, args.lr, args.wd)
    gen = corpora.make_lm_batches(train_ids, args.block, args.batch, steps,
                                  seed=args.seed + 1)
    t0 = time.time()
    run = 0.0
    model.train()
    for step, (x, y) in enumerate(gen):
        x, y = x.to(DEV), y.to(DEV)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, args.lr)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda")):
            out = model(x)
            loss = F.cross_entropy(out.reshape(-1, out.shape[-1]), y.reshape(-1),
                                   label_smoothing=args.ls)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        run += loss.item()
        if (step + 1) % args.log_every == 0 or step == 0:
            P(f"  step {step+1}/{steps} loss {run/(step+1):.4f} "
              f"{time.time()-t0:.0f}s")
        if DEV == "cuda" and (step + 1) % 500 == 0:
            torch.cuda.empty_cache()
    vl, vacc = evaluate(model, val_ids, args.block, args.batch)
    nb = min(8, max(1, (len(val_ids) - args.block - 1) // args.block))
    probe = torch.tensor([val_ids[i * args.block:(i + 1) * args.block]
                          for i in range(nb)], dtype=torch.long).to(DEV)
    diag = row_diagnostics(model, probe) if nb >= 1 else {}
    rec.update({"train_loss": round(run / steps, 4), "val_loss": round(vl, 4),
                "val_ppl": round(math.exp(min(vl, 20)), 3),
                "val_acc": round(vacc, 4), "bits_per_char": round(vl / math.log(2), 4),
                "secs": round(time.time() - t0, 1), **diag})
    P("RESULT " + json.dumps(rec, ensure_ascii=False))
    torch.save({"model": model.state_dict(), "rec": rec, "stoi": stoi,
                "args": vars(args)}, ck)
    fh.close()
    del model, opt
    if DEV == "cuda":
        torch.cuda.empty_cache()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--r-list", default="1")
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4, help="每行的头数（总头数 = r × heads）")
    ap.add_argument("--mlp-ratio", type=float, default=4.0)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--qk-norm", action="store_true", default=True)
    ap.add_argument("--no-qk-norm", dest="qk_norm", action="store_false")
    ap.add_argument("--row-scale", type=float, default=0.02)
    ap.add_argument("--readout-scale", default="inv_sqrt_r",
                    choices=["inv_sqrt_r", "inv_r", "none"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--ls", type=float, default=0.0, help="label smoothing")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--block", type=int, default=128, help="序列长度")
    ap.add_argument("--steps", type=int, default=0,
                    help=">0 则直接指定步数（优先于 --ratio）")
    ap.add_argument("--ratio", type=float, default=20.0, help="tokens/params（用户要求 20:1）")
    ap.add_argument("--tokens", type=int, default=0,
                    help=">0 则所有 r 用同一 token 预算（覆盖 --ratio 与 --steps）")
    ap.add_argument("--vocab", type=int, default=1000)
    ap.add_argument("--poems", type=int, default=0, help="0=全部诗词")
    ap.add_argument("--val-poems", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "logs"))
    args = ap.parse_args()

    if args.tokens > 0:
        args.steps = max(50, args.tokens // (args.batch * args.block))
    r_list = [int(z) for z in args.r_list.split(",")]
    poems = corpora.load_poems(args.poems)
    val_p, tr_p = poems[-args.val_poems:], poems[:-args.val_poems]
    stoi, itos = corpora.build_char_vocab(tr_p, max_vocab=args.vocab)
    train_ids = corpora.encode_stream(tr_p, stoi)
    val_ids = corpora.encode_stream(val_p, stoi)
    print(f"device={DEV} poems={len(poems)} vocab={len(itos)} "
          f"train_chars={len(train_ids)/1e6:.2f}M val_chars={len(val_ids)/1e3:.0f}k "
          f"d={args.d} blocks={args.blocks} heads/row={args.heads} "
          f"batch={args.batch} block={args.block} seed={args.seed}", flush=True)
    print(f"proposal: 每个 r 的 token 预算 = "
          f"{'固定 %d' % (args.steps*args.batch*args.block) if args.tokens>0 else '20×params'}",
          flush=True)

    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    all_rec = []
    t0 = time.time()
    for r in r_list:
        all_rec.append(run_one(args, r, stoi, itos, train_ids, val_ids, out_dir))
        with open(os.path.join(ROOT, "results", "lm_sweep.jsonl"), "a",
                  encoding="utf-8") as f:
            f.write(json.dumps(all_rec[-1], ensure_ascii=False) + "\n")
    print(f"\n总耗时 {time.time()-t0:.0f}s")
    print(f"{'r':>4}{'语义维度':>10}{'参数量':>11}{'tok:par':>9}{'val_loss':>10}"
          f"{'ppl':>9}{'acc':>8}{'行有效秩':>10}{'行间余弦':>10}")
    for z in all_rec:
        print(f"{z['r']:>4}{z['sem_dim']:>10}{z['params']:>11,}"
              f"{z['token_param_ratio']:>8.1f}:{z['val_loss']:>10.4f}"
              f"{z['val_ppl']:>9.2f}{z['val_acc']*100:>7.2f}%"
              f"{(z.get('row_eff_rank') if z.get('row_eff_rank') is not None else float('nan')):>10.2f}"
              f"{(z.get('row_abs_cos') if z.get('row_abs_cos') is not None else float('nan')):>10.3f}")


if __name__ == "__main__":
    main()
