# -*- coding: utf-8 -*-
"""主实验 B：两个真实分类任务上的 r 扫描（d 固定 256，每行 4 头）。

任务：
  senti  ChnSentiCorp 酒店评论情感二分类（7,766 条，训练 6,212）
  lcqmc  LCQMC 句对匹配二分类（8,801 对，训练 6,160，两句以 <sep> 拼）

对照协议（变量只有 r）：
  · d = 256 锁死；所有行共享同一组 d×d 线性变换 → 参数量与 r 无关
  · 逐行注意力，每行 4 头，总头数 4r
  · 位置：RoPE（零参数）
  · token 预算 = ratio × 参数量（默认 20:1）
  · 选点：同时记录"验证集最优 epoch"和"最后一轮"，两个都报（上一轮的教训：
    val 只有几百条时按 val 选点等于选噪声）

用法：
  python train_cls.py --task senti --r-list 1,2,4,8,16 --ratio 20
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
from rowmodel import RowBlock, RowTransformer  # noqa

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def lr_at(step, steps, base, warm_frac=0.06, min_mult=0.1):
    warm = max(20, int(steps * warm_frac))
    if step < warm:
        return base * (step + 1) / warm
    q = (step - warm) / max(1, steps - warm)
    return base * (min_mult + (1 - min_mult) * 0.5 * (1 + math.cos(math.pi * q)))


def no_decay(name):
    return (name.endswith(".g1") or name.endswith(".g2") or name.endswith(".gf")
            or name.endswith(".row_emb") or name.endswith(".bias"))


def build_optimizer(model, lr, wd):
    decay, ndecay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (ndecay if (no_decay(n) or p.ndim <= 1) else decay).append(p)
    return torch.optim.AdamW([{"params": decay, "weight_decay": wd},
                              {"params": ndecay, "weight_decay": 0.0}],
                             lr=lr, betas=(0.9, 0.95))


def forward_all(model, ids, mask):
    """返回 (logits 总体, 每行各自 logits, 逐层池化表示)"""
    B, T = ids.shape
    r = model.r
    x = model.tok(ids)[:, :, None, :] + model.row_emb[None, None]
    m = mask[:, :, None, None].to(x.dtype)
    reps = []
    for blk in model.blocks:
        x = blk(x, causal=False)
        reps.append((x * m).sum(1) / m.sum(1).clamp_min(1.0))       # (B,r,d)
    x = RowBlock._rms(x, model.gf, model.eps)
    per_row = (x * m).sum(1) / m.sum(1).clamp_min(1.0)               # (B,r,d)
    rep = per_row.mean(dim=1)                                        # (B,d)
    logits_all = model.cls(rep)                                      # (B,C)
    logits_rows = torch.einsum("brd,cd->brc", per_row, model.cls.weight) \
        + model.cls.bias[None, None]
    return logits_all, logits_rows, per_row, reps


@torch.no_grad()
def evaluate(model, rows, stoi, block, batch):
    model.eval()
    n, correct, loss, rowwise = 0, 0, 0.0, None
    for x, m, y in corpora.make_cls_batches(rows, stoi, block, batch,
                                            shuffle=False):
        x, m, y = x.to(DEV), m.to(DEV), y.to(DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda")):
            lo, lr_, _, _ = forward_all(model, x, m)
        loss += F.cross_entropy(lo.float(), y, reduction="sum").item()
        pred = lo.argmax(-1)
        correct += (pred == y).sum().item()
        n += y.numel()
        if model.r > 1:
            pr = lr_.argmax(-1)                                       # (B,r)
            hit = (pr == y[:, None]).float().mean(0)                   # (r,)
            rowwise = hit if rowwise is None else rowwise + hit
    model.train()
    return correct / n, loss / n, (None if rowwise is None else
                                   (rowwise / max(1, n // batch)).tolist())


def run_one(args, r, task, splits, stoi, itos, out_dir):
    tr, va, te = splits
    V = len(itos)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    model = RowTransformer(V, d=args.d, r=r, n_blocks=args.blocks,
                           n_heads=args.heads, mlp_ratio=args.mlp_ratio,
                           dropout=args.dropout, qk_norm=args.qk_norm,
                           causal=False, row_scale=args.row_scale,
                           readout_scale=args.readout_scale).to(DEV)
    model.cls = torch.nn.Linear(args.d, args.n_class).to(DEV)
    torch.nn.init.zeros_(model.cls.bias)
    torch.nn.init.normal_(model.cls.weight, std=args.d ** -0.5)
    npar = sum(p.numel() for p in model.parameters())
    steps = args.steps if args.steps > 0 else max(
        30, int(round(npar * args.ratio / (args.batch * args.block))))
    tok_seen = steps * args.batch * args.block
    tag = f"{task}_r{r:02d}_d{args.d}_b{args.blocks}_s{args.seed}"
    log = os.path.join(out_dir, "log_cls_" + tag + ".txt")
    ck = os.path.join(out_dir, "ckpt_cls_" + tag + ".pt")
    fh = open(log, "a", encoding="utf-8")

    def P(*a):
        s = " ".join(str(z) for z in a)
        print(s, flush=True)
        fh.write(s + "\n")
        fh.flush()

    rec = {"task": task, "r": r, "d": args.d, "heads_per_row": args.heads,
           "total_heads": r * args.heads, "sem_dim": r * args.d,
           "blocks": args.blocks, "seed": args.seed, "params": npar,
           "steps": steps, "tokens_seen": tok_seen, "batch": args.batch,
           "block": args.block, "vocab": V, "n_train": len(tr), "n_val": len(va),
           "n_test": len(te), "token_param_ratio": round(tok_seen / npar, 2),
           "lr": args.lr, "dropout": args.dropout, "qk_norm": args.qk_norm,
           "readout_scale": args.readout_scale,
           "arch": "row_shared_W_perrow_attn_rope_tied"}
    P(f"\n===== task={task} r={r} d={args.d} blocks={args.blocks} =====")
    P(f"params={npar:,} steps={steps} tokens={tok_seen/1e6:.2f}M "
      f"tok:par={rec['token_param_ratio']}:1 train/val/test="
      f"{len(tr)}/{len(va)}/{len(te)} 总头数={r*args.heads}")

    opt = build_optimizer(model, args.lr, args.wd)
    tr_cycle = steps
    gen = corpora.make_cls_batches(tr, stoi, args.block, args.batch,
                                   shuffle=True, seed=args.seed + 7)
    it = iter(gen)
    model.train()
    t0 = time.time()
    run = 0.0
    best = (-1.0, None, -1)
    for step in range(steps):
        try:
            x, m, y = next(it)
        except StopIteration:
            it = iter(corpora.make_cls_batches(tr, stoi, args.block, args.batch,
                                              shuffle=True, seed=args.seed + 7 + step))
            x, m, y = next(it)
        x, m, y = x.to(DEV), m.to(DEV), y.to(DEV)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, tr_cycle, args.lr)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda")):
            lo, _, _, _ = forward_all(model, x, m)
            loss = F.cross_entropy(lo, y, label_smoothing=args.ls)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        run += loss.item()
        if (step + 1) % args.eval_every == 0 or step + 1 == steps:
            va_acc, va_loss, _ = evaluate(model, va, stoi, args.block, args.batch)
            P(f"  step {step+1}/{steps} train {run/(step+1):.4f} "
              f"val_acc {va_acc*100:.2f}% val_loss {va_loss:.4f} "
              f"{time.time()-t0:.0f}s")
            if va_acc > best[0]:
                best = (va_acc, {k: v.detach().cpu().clone()
                                 for k, v in model.state_dict().items()}, step + 1)

    va_acc, va_loss, _ = evaluate(model, va, stoi, args.block, args.batch)
    te_acc, te_loss, rowwise = evaluate(model, te, stoi, args.block, args.batch)
    rec.update({"val_acc_last": round(va_acc, 4), "val_loss_last": round(va_loss, 4),
                "test_acc_last": round(te_acc, 4), "test_loss_last": round(te_loss, 4),
                "best_val_acc": round(best[0], 4), "best_epoch": best[2],
                "secs": round(time.time() - t0, 1),
                "rowwise_test_acc": None if rowwise is None else
                [round(z, 4) for z in rowwise]})
    if best[1] is not None:
        cur = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best[1])
        bt_acc, bt_loss, b_row = evaluate(model, te, stoi, args.block, args.batch)
        rec.update({"test_acc_best": round(bt_acc, 4),
                    "test_loss_best": round(bt_loss, 4),
                    "rowwise_test_acc_best": None if b_row is None else
                    [round(z, 4) for z in b_row]})
        model.load_state_dict(cur)
    P("RESULT " + json.dumps(rec, ensure_ascii=False))
    save_args = dict(vars(args))
    save_args.update({"r": r, "n_class": args.n_class, "task": task,
                      "stoi": None})
    save_args.pop("stoi", None)
    torch.save({"model": model.state_dict(), "rec": rec, "stoi": stoi,
                "args": save_args}, ck)
    fh.close()
    del model, opt
    if DEV == "cuda":
        torch.cuda.empty_cache()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="senti", choices=["senti", "lcqmc"])
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--r-list", default="1")
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--mlp-ratio", type=float, default=4.0)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--qk-norm", action="store_true", default=True)
    ap.add_argument("--no-qk-norm", dest="qk_norm", action="store_false")
    ap.add_argument("--row-scale", type=float, default=0.02)
    ap.add_argument("--readout-scale", default="inv_sqrt_r",
                    choices=["inv_sqrt_r", "inv_r", "none"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--ls", type=float, default=0.0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--ratio", type=float, default=20.0)
    ap.add_argument("--vocab", type=int, default=3000)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "logs"))
    args = ap.parse_args()
    r_list = [int(z) for z in args.r_list.split(",")]
    os.makedirs(args.out_dir, exist_ok=True)

    if args.task == "senti":
        rows = corpora.load_senti()
        splits = corpora.split(rows, seed=42, frac=(0.8, 0.1, 0.1))
        args.n_class = 2
        sep = ""
    else:
        rows = corpora.load_lcqmc()
        splits = corpora.split(rows, seed=42, frac=(0.7, 0.15, 0.15))
        args.n_class = 2
        sep = "<sep>"
    stoi, itos = corpora.build_char_vocab([t for t, _ in splits[0]],
                                          max_vocab=args.vocab)
    if sep and sep not in stoi:
        stoi[sep] = len(itos)
        itos.append(sep)
    print(f"device={DEV} task={args.task} rows={len(rows)} vocab={len(itos)} "
          f"maxlen={max(len(t) for t, _ in rows)} d={args.d} "
          f"blocks={args.blocks} heads/row={args.heads} batch={args.batch} "
          f"block={args.block} seed={args.seed}", flush=True)

    all_rec = []
    for r in r_list:
        rec = run_one(args, r, args.task, splits, stoi, itos, args.out_dir)
        all_rec.append(rec)
        with open(os.path.join(ROOT, "results", "cls_sweep.jsonl"), "a",
                  encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"\n{'r':>4}{'参数量':>11}{'tok:par':>9}{'test(last)':>12}"
          f"{'test(best)':>12}{'best_ep':>9}")
    for z in all_rec:
        print(f"{z['r']:>4}{z['params']:>11,}{z['token_param_ratio']:>8.1f}:"
              f"{z['test_acc_last']*100:>11.2f}%{z['test_acc_best']*100:>11.2f}%"
              f"{z['best_epoch']:>9}")


if __name__ == "__main__":
    main()
