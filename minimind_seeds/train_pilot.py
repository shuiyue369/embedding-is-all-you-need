# -*- coding: utf-8 -*-
"""MiniMind 26M 预实验：严格 r=1 vs r=4（单阶段，docs_mini）"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

MM = os.environ.get("MM_CODE", "/root/mm26/code")
sys.path.insert(0, MM)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from smallmodel import SmallLM                 # noqa: E402
from mm26_baseline import StdMiniMind          # noqa: E402

PAD, IGN = 0, -100
STEPS, DOCS = 9908, 256
TOK_PER_STEP = DOCS * 340                       # 87,040


def perm_for(seed, epoch, n):
    ss = np.random.SeedSequence([int(seed), 1, int(epoch)])
    return np.random.default_rng(ss).permutation(n)


def lr_at(step):
    return 5e-4 * (0.1 + 0.45 * (1 + math.cos(math.pi * min(1.0, step / STEPS))))


@torch.no_grad()
def evaluate(m, val, dev, maxb=None):
    m.eval()
    ce = a1 = a5 = nb = 0
    n = len(val) if maxb is None else min(len(val), maxb * 8)
    for s in range(0, n, 8):
        ids = torch.as_tensor(np.asarray(val[s:s + 8]), dtype=torch.long).to(dev)
        lab = ids.clone()
        lab[ids == PAD] = IGN
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = m(ids[:, :-1])
        o = o.float()
        y = lab[:, 1:]
        ce += F.cross_entropy(o.reshape(-1, o.size(-1)), y.reshape(-1),
                              ignore_index=IGN, reduction="sum").item()
        valid = y != IGN
        nb += valid.sum().item()
        pred = o.argmax(-1)
        a1 += ((pred == y) & valid).sum().item()
        top5 = o.topk(5, dim=-1).indices
        a5 += ((top5 == y.unsqueeze(-1)).any(-1) & valid).sum().item()
    m.train()
    return ce / nb, a1 / nb, a5 / nb, nb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["r1", "r4"], required=True)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--micro", type=int, default=0)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--data", default="/root/mm26/data")
    ap.add_argument("--out", default="/root/mm26/runs")
    ap.add_argument("--eval-tokens", type=float, default=1e8)
    args = ap.parse_args()

    dev = "cuda"
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    os.makedirs(args.out, exist_ok=True)
    tag = f"{args.arm}_s{args.seed}"
    logf = open(os.path.join(args.out, f"{tag}.jsonl"), "a")
    ck_path = os.path.join(args.out, f"{tag}_latest.pt")

    if args.arm == "r1":
        m = StdMiniMind().to(dev)
        micro = args.micro or 8
    else:
        m = SmallLM(vocab=6400, d=512, r=4, n_blocks=8, n_heads=8, n_kv=2, hd=64,
                    inter=1408, readout="res", mlp_bias=True).to(dev)
        micro = args.micro or 2
    accum = DOCS // micro
    assert accum * micro == DOCS
    npar = sum(p.numel() for p in m.parameters())
    print(f"  [{tag}] 参数 {npar:,}  micro {micro} accum {accum}  "
          f"tokens/step {TOK_PER_STEP:,}  steps {args.steps}", flush=True)
    print(f"  [{tag}] lr 5e-4 cosine 1.0->0.1 无 warmup  clip 1.0  bf16", flush=True)

    tr = np.load(os.path.join(args.data, "docs_mini.npy"), mmap_mode="r")
    va = np.load(os.path.join(args.data, "docs_mini_val.npy"))
    n_doc = len(tr)
    print(f"  [{tag}] 训练 {n_doc:,} 篇  验证 {len(va)} 篇", flush=True)

    opt = torch.optim.AdamW(m.parameters(), lr=5e-4, fused=True)
    order = perm_for(args.seed, 0, n_doc).copy()
    order_ep = 0
    pos = 0

    next_eval = args.eval_tokens
    seen = 0
    t0 = time.time()
    for step in range(args.steps):
        ep = step // 4954
        if ep != order_ep:
            order_ep = ep
            order = perm_for(args.seed, ep, n_doc).copy()
        lo = (step % 4954) * DOCS
        docs = order[lo:lo + DOCS]
        assert len(docs) == DOCS

        lr = lr_at(step)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for k in range(accum):
            idx = docs[k * micro:(k + 1) * micro]
            ids = torch.as_tensor(np.asarray(tr[idx]), dtype=torch.long).to(dev)
            lab = ids.clone()
            lab[ids == PAD] = IGN
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = m(ids[:, :-1])
                loss = F.cross_entropy(o.reshape(-1, o.size(-1)).float(),
                                       lab[:, 1:].reshape(-1), ignore_index=IGN)
            (loss / accum).backward()
            tot += loss.item()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        seen += TOK_PER_STEP

        if step % 20 == 0:
            print(f"  [{tag}] step {step:>5} loss {tot/accum:.4f} lr {lr:.3e} "
                  f"{(time.time()-t0)/(step+1):.2f}s/step "
                  f"mem {torch.cuda.max_memory_allocated()/2**30:.2f}GB "
                  f"tokens {seen:,}", flush=True)
        if seen >= next_eval or step == args.steps - 1:
            vl, t1, t5, nb = evaluate(m, va, dev)
            rec = {"step": step + 1, "tokens": step + 1, "global_tok": (step + 1) * TOK_PER_STEP,
                   "val": vl, "ppl": math.exp(vl), "top1": t1, "top5": t5,
                   "lr": lr, "sec": time.time() - t0}
            print(f"  [{tag}] step {step+1} VAL {vl:.4f} ppl {math.exp(vl):.2f} "
                  f"top1 {t1*100:.2f}% top5 {t5*100:.2f}%", flush=True)
            logf.write(json.dumps(rec) + "\n"); logf.flush()
            next_eval += args.eval_tokens
        if step % 100 == 0 or step == args.steps - 1:
            torch.save({"model": m.state_dict(), "opt": opt.state_dict(),
                        "arm": args.arm, "seed": args.seed, "step": step + 1,
                        "global_tok": (step + 1) * TOK_PER_STEP}, ck_path)

    vl, t1, t5, nb = evaluate(m, va, dev)
    wall = time.time() - t0
    print(f"  [{tag}] === 最终 val {vl:.4f} ppl {math.exp(vl):.2f} "
          f"top1 {t1*100:.2f}% top5 {t5*100:.2f}%  token {nb}  "
          f"用时 {wall/60:.1f} 分钟 ===", flush=True)
    logf.write(json.dumps({"final": True, "val": vl, "ppl": math.exp(vl),
                           "top1": t1, "top5": t5, "wall_sec": wall,
                           "global_tok": args.steps * TOK_PER_STEP}) + "\n")
    torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "arm": args.arm,
                "seed": args.seed, "step": args.steps,
                "global_tok": args.steps * TOK_PER_STEP}, os.path.join(args.out, f"{tag}_final.pt"))


if __name__ == "__main__":
    main()
