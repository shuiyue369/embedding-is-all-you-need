# -*- coding: utf-8 -*-
"""稀疏宽度模型（Sparse Width）：MiniMind 规模、同协议训练"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.environ.get("MM_CODE", "/root/mm26/code"))
from mm26_sparsewidth import SparseWidthLM     # noqa: E402

PAD, IGN = 0, -100
STEPS, DOCS = 9908, 256
TOK = DOCS * 340


def perm_for(seed, epoch, n):
    return np.random.default_rng(np.random.SeedSequence([int(seed), 1, int(epoch)])).permutation(n)


def lr_at(s):
    return 5e-4 * (0.1 + 0.45 * (1 + math.cos(math.pi * min(1.0, s / STEPS))))


@torch.no_grad()
def evaluate(m, va, dev):
    m.eval()
    ce = a1 = a5 = nb = 0
    for s in range(0, len(va), 8):
        ids = torch.as_tensor(np.asarray(va[s:s + 8]), dtype=torch.long).to(dev)
        lab = ids.clone(); lab[ids == PAD] = IGN
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = m(ids[:, :-1])
        o = o.float(); y = lab[:, 1:]
        ce += F.cross_entropy(o.reshape(-1, o.size(-1)), y.reshape(-1),
                              ignore_index=IGN, reduction="sum").item()
        valid = y != IGN; nb += valid.sum().item()
        a1 += ((o.argmax(-1) == y) & valid).sum().item()
        a5 += ((o.topk(5, -1).indices == y.unsqueeze(-1)).any(-1) & valid).sum().item()
    m.train()
    return ce / nb, a1 / nb, a5 / nb, nb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--data", default="/root/mm26/data")
    ap.add_argument("--out", default="/root/mm26/runs")
    ap.add_argument("--eval-tokens", type=float, default=1e8)
    ap.add_argument("--streams", type=int, default=4)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--smoke", type=int, default=0)
    args = ap.parse_args()

    dev = "cuda"
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    tag = f"sparse{args.streams}_s{args.seed}"
    logf = open(os.path.join(args.out, f"{tag}.jsonl"), "a")

    m = SparseWidthLM(vocab=6400, d=512, n_stream=args.streams, n_blocks=8,
                      n_heads=8, n_kv=2, hd=64, inter=1408).to(dev)
    accum = DOCS // args.micro
    print(f"  [{tag}] 参数 {m.n_params():,}  micro {args.micro} accum {accum}  "
          f"tokens/step {TOK:,}  steps {args.steps}", flush=True)

    tr = np.load(os.path.join(args.data, "docs_mini.npy"), mmap_mode="r")
    va = np.load(os.path.join(args.data, "docs_mini_val.npy"))
    print(f"  [{tag}] 训练 {len(tr):,} 验证 {len(va)}", flush=True)

    if args.compile:
        torch.backends.cuda.matmul.allow_tf32 = True
        m = torch.compile(m)
        print(f"  [{tag}] torch.compile 已启用", flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=5e-4, fused=True)
    nxt, seen, t0 = args.eval_tokens, 0, time.time()
    for step in range(args.steps):
        ep = step // 4954
        if step % 4954 == 0:
            order = perm_for(args.seed, ep, len(tr))
        docs = order[(step % 4954) * DOCS:(step % 4954) * DOCS + DOCS]
        lr = lr_at(step)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for k in range(accum):
            idx = docs[k * args.micro:(k + 1) * args.micro]
            ids = torch.as_tensor(np.asarray(tr[idx]), dtype=torch.long).to(dev)
            lab = ids.clone(); lab[ids == PAD] = IGN
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = m(ids[:, :-1])
                loss = F.cross_entropy(o.reshape(-1, o.size(-1)).float(),
                                       lab[:, 1:].reshape(-1), ignore_index=IGN)
            (loss / accum).backward()
            tot += loss.item()
        gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0).item()
        opt.step(); seen += TOK
        if step % 20 == 0:
            print(f"  [{tag}] step {step:>5} loss {tot/accum:.4f} gn {gn:.2f} lr {lr:.3e} "
                  f"{(time.time()-t0)/(step+1):.2f}s/step mem {torch.cuda.max_memory_allocated()/2**30:.2f}GB "
                  f"tokens {seen:,}", flush=True)
        if seen >= nxt or step == args.steps - 1:
            vl, t1, t5, nb = evaluate(m, va, dev)
            print(f"  [{tag}] step {step+1} VAL {vl:.4f} ppl {math.exp(vl):.2f} "
                  f"top1 {t1*100:.2f}% top5 {t5*100:.2f}%", flush=True)
            logf.write(json.dumps({"step": step + 1, "val": vl, "ppl": math.exp(vl),
                                   "top1": t1, "top5": t5}) + "\n"); logf.flush()
            nxt += args.eval_tokens
        if step % 100 == 0 or step == args.steps - 1:
            torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "step": step + 1},
                       os.path.join(args.out, f"{tag}_latest.pt"))
        if args.smoke and step + 1 >= args.smoke:
            break
    print(f"  [{tag}] 结束", flush=True)


if __name__ == "__main__":
    main()
