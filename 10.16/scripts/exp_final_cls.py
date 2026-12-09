# -*- coding: utf-8 -*-
"""最终实验 B：两个真实分类任务上的 r 扫描（d=256，行共享权重，逐行 gain）。

协议（变量只有 r 与 per_row_gain）：
  · d=256、2 block、每行 4 头、RoPE、权重绑定、token 预算固定；
  · 选点：同时报"最后一轮"和"验证集最优轮"；
  · 另外报"逐行各自的准确率"，用于看行是否分化。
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
from rowmodel_pg import RowClassifierPG  # noqa

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def lr_at(s, steps, base):
    warm = max(20, int(steps * 0.06))
    if s < warm:
        return base * (s + 1) / warm
    q = (s - warm) / max(1, steps - warm)
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * q)))


def no_decay(n):
    return ("g1" in n or "g2" in n or n.endswith(".gf") or "row_emb" in n
            or "bias" in n)


@torch.no_grad()
def evaluate(model, rows, stoi, block, batch):
    model.eval()
    n, correct, loss = 0, 0, 0.0
    row_hits = None
    for x, m, y in corpora.make_cls_batches(rows, stoi, block, batch, shuffle=False):
        x, m, y = x.to(DEV), m.to(DEV), y.to(DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, rep, per_row = model(x, m, return_states=True)
        loss += F.cross_entropy(logits.float(), y, reduction="sum").item()
        correct += (logits.argmax(-1) == y).sum().item()
        n += y.numel()
        if model.r > 1:
            W, b = model.cls.weight, model.cls.bias
            pr = torch.einsum("brd,cd->brc", per_row[-1].float(), W) + b[None, None]
            hit = (pr.argmax(-1) == y[:, None]).float().mean(0)
            row_hits = hit if row_hits is None else row_hits + hit
    model.train()
    nb = max(1, n // batch)
    return correct / n, loss / n, (None if row_hits is None else
                                   [round(z, 4) for z in (row_hits / nb).tolist()])


def run_one(args, r, prg, task, splits, stoi, out_dir):
    tr, va, te = splits
    V = len(stoi)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    model = RowClassifierPG(V, d=args.d, r=r, n_class=args.n_class,
                            per_row_gain=prg, n_blocks=args.blocks,
                            n_heads=args.heads, mlp_ratio=args.mlp_ratio,
                            dropout=args.dropout, qk_norm=args.qk_norm).to(DEV)
    npar = sum(p.numel() for p in model.parameters())
    steps = args.steps
    tok = steps * args.batch * args.block
    tag = f"{task}_r{r:02d}_pg{int(prg)}_d{args.d}_s{args.seed}"
    log = os.path.join(out_dir, "log_cls2_" + tag + ".txt")
    ck = os.path.join(out_dir, "ckpt_cls2_" + tag + ".pt")
    fh = open(log, "a", encoding="utf-8")

    def P(*a):
        s = " ".join(str(z) for z in a)
        print(s, flush=True)
        fh.write(s + "\n")
        fh.flush()

    rec = {"task": task, "r": r, "d": args.d, "heads_per_row": args.heads,
           "total_heads": r * args.heads, "sem_dim": r * args.d,
           "per_row_gain": prg, "blocks": args.blocks, "seed": args.seed,
           "params": npar, "steps": steps, "tokens_seen": tok,
           "token_param_ratio": round(tok / npar, 2), "vocab": V,
           "n_train": len(tr), "n_val": len(va), "n_test": len(te),
           "lr": args.lr, "dropout": args.dropout, "batch": args.batch,
           "block": args.block}
    P(f"\n===== {task} r={r} per_row_gain={prg} d={args.d} =====")
    P(f"params={npar:,} steps={steps} tokens={tok/1e6:.2f}M "
      f"tok:par={rec['token_param_ratio']}:1 总头数={r*args.heads}")

    decay, ndecay = [], []
    for n, p in model.named_parameters():
        (ndecay if (no_decay(n) or p.ndim <= 1) else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd},
                             {"params": ndecay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95))
    it = iter(corpora.make_cls_batches(tr, stoi, args.block, args.batch,
                                       shuffle=True, seed=args.seed + 7))
    model.train()
    t0 = time.time()
    runl = 0.0
    best = (-1.0, None, -1)
    for step in range(steps):
        try:
            x, m, y = next(it)
        except StopIteration:
            it = iter(corpora.make_cls_batches(tr, stoi, args.block, args.batch,
                                               shuffle=True,
                                               seed=args.seed + 7 + step))
            x, m, y = next(it)
        x, m, y = x.to(DEV), m.to(DEV), y.to(DEV)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, args.lr)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(x, m)
            loss = F.cross_entropy(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        runl += loss.item()
        if (step + 1) % args.eval_every == 0 or step + 1 == steps:
            va_acc, va_loss, rh = evaluate(model, va, stoi, args.block, args.batch)
            P(f"  step {step+1}/{steps} train {runl/(step+1):.4f} "
              f"val_acc {va_acc*100:.2f}% val_loss {va_loss:.4f} "
              f"逐行acc {rh} {time.time()-t0:.0f}s")
            if va_acc > best[0]:
                best = (va_acc, {k: v.detach().cpu().clone()
                                 for k, v in model.state_dict().items()}, step + 1)
    va_acc, va_loss, _ = evaluate(model, va, stoi, args.block, args.batch)
    te_acc, te_loss, rh = evaluate(model, te, stoi, args.block, args.batch)
    rec.update({"val_acc_last": round(va_acc, 4), "val_loss_last": round(va_loss, 4),
                "test_acc_last": round(te_acc, 4), "test_loss_last": round(te_loss, 4),
                "best_val_acc": round(best[0], 4), "best_epoch": best[2],
                "rowwise_test_acc": rh, "secs": round(time.time() - t0, 1)})
    if best[1] is not None:
        cur = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best[1])
        bt, bl, brh = evaluate(model, te, stoi, args.block, args.batch)
        rec.update({"test_acc_best": round(bt, 4), "test_loss_best": round(bl, 4),
                    "rowwise_test_acc_best": brh})
        model.load_state_dict(cur)
    P("RESULT " + json.dumps(rec, ensure_ascii=False))
    torch.save({"model": model.state_dict(), "rec": rec, "stoi": stoi,
                "args": {"d": args.d, "r": r, "n_class": args.n_class,
                         "blocks": args.blocks, "heads": args.heads,
                         "mlp_ratio": args.mlp_ratio, "qk_norm": args.qk_norm,
                         "per_row_gain": prg, "task": task,
                         "readout_scale": "inv_sqrt_r", "block": args.block,
                         "row_scale": 0.02}}, ck)
    fh.close()
    del model, opt
    torch.cuda.empty_cache()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="senti", choices=["senti", "lcqmc"])
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--r-list", default="1,2,4,8,16")
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--mlp-ratio", type=float, default=4.0)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--qk-norm", action="store_true", default=True)
    ap.add_argument("--no-qk-norm", dest="qk_norm", action="store_false")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--vocab", type=int, default=3000)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "logs"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "cls_final.jsonl"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    if args.task == "senti":
        rows = corpora.load_senti()
        splits = corpora.split(rows, seed=42, frac=(0.8, 0.1, 0.1))
    else:
        rows = corpora.load_lcqmc()
        splits = corpora.split(rows, seed=42, frac=(0.7, 0.15, 0.15))
    args.n_class = 2
    stoi, itos = corpora.build_char_vocab([t for t, _ in splits[0]],
                                          max_vocab=args.vocab)
    if args.task == "lcqmc" and "<sep>" not in stoi:
        stoi["<sep>"] = len(itos)
        itos.append("<sep>")
    print(f"device={DEV} task={args.task} rows={len(rows)} vocab={len(itos)} "
          f"d={args.d} blocks={args.blocks} steps={args.steps} "
          f"batch={args.batch} block={args.block}", flush=True)
    print(f"{'r':>3}{'逐行gain':>10}{'参数量':>11}{'tok:par':>9}{'test(末轮)':>12}"
          f"{'test(选优)':>12}{'val(末轮)':>11}{'best_ep':>8}{'逐行acc':>10}{'秒':>7}")
    for r in [int(z) for z in args.r_list.split(",")]:
        for prg in (False, True):
            rec = run_one(args, r, prg, args.task, splits, stoi, args.out_dir)
            print(f"{r:>3}{str(prg):>10}{rec['params']:>11,}"
                  f"{rec['token_param_ratio']:>8.2f}:{rec['test_acc_last']*100:>11.2f}%"
                  f"{rec.get('test_acc_best',0)*100:>11.2f}%"
                  f"{rec['val_acc_last']*100:>10.2f}%{rec['best_epoch']:>8}"
                  f"{str(rec.get('rowwise_test_acc'))[:9]:>10}{rec['secs']:>7.0f}",
                  flush=True)
            with open(args.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
