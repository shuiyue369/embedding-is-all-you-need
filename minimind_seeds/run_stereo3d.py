# -*- coding: utf-8 -*-
"""立体 Transformer 小跑：TinyShakespeare 字符级，只验证能否收敛"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stereo3d import StereoLM

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = r"C:\Users\34318\Desktop\embedding is all you need\matrix_param_study\data\tinyshakespeare\input.txt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--B", type=int, default=16)
    ap.add_argument("--T", type=int, default=128)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--r", type=int, default=4)
    ap.add_argument("--L", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--dev", default="cuda")
    args = ap.parse_args()

    txt = open(DATA, encoding="utf-8").read()
    chars = sorted(set(txt))
    V = len(chars)
    stoi = {c: i for i, c in enumerate(chars)}
    ids_all = np.array([stoi[c] for c in txt], dtype=np.int64)
    n_tr = int(len(ids_all) * 0.9)
    tr, va = ids_all[:n_tr], ids_all[n_tr:]
    print(f"  语料 {len(txt):,} 字符  vocab {V}  训练 {len(tr):,}  验证 {len(va):,}", flush=True)

    torch.manual_seed(0)
    m = StereoLM(V, d=args.d, r=args.r, n_blocks=args.L, n_head=4, ctx=args.T).to(args.dev)
    print(f"  立体 Transformer: d={args.d} r={args.r} L={args.L}  参数 {m.n_params():,}", flush=True)

    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, betas=(0.9, 0.95),
                            weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr,
                                                total_steps=args.steps, pct_start=0.05)
    rng = np.random.default_rng(0)

    @torch.no_grad()
    def evaluate():
        m.eval()
        tot, cnt = 0.0, 0
        for _ in range(20):
            s = rng.integers(0, len(va) - args.T - 1)
            b = torch.as_tensor(np.stack([va[s:s + args.T + 1],
                                         va[s + 1:s + args.T + 2] if s + args.T + 2 <= len(va)
                                         else va[:args.T + 1]])).long().to(args.dev)
            x, y = b[:, :-1], b[:, 1:]
            lg = m(x)
            tot += F.cross_entropy(lg.reshape(-1, V), y.reshape(-1)).item()
            cnt += 1
        m.train()
        return tot / cnt

    t0 = time.time()
    losses = []
    for step in range(args.steps):
        st = rng.integers(0, len(tr) - args.T - 1, size=args.B)
        b = torch.as_tensor(np.stack([tr[s:s + args.T + 1] for s in st])).long().to(args.dev)
        x, y = b[:, :-1], b[:, 1:]
        lg = m(x)
        loss = F.cross_entropy(lg.reshape(-1, V), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item())
        if step % 25 == 0:
            print(f"  step {step:>4} loss {loss.item():.4f} gn {gn.item():.3f} "
                  f"lr {sched.get_last_lr()[0]:.2e} {(time.time()-t0)/(step+1):.3f}s/step "
                  f"mem {torch.cuda.max_memory_allocated()/2**30:.2f}GB", flush=True)
        if step % 150 == 0 or step == args.steps - 1:
            v = evaluate()
            print(f"  step {step:>4} VAL {v:.4f} ppl {math.exp(v):.2f}", flush=True)

    first = sum(losses[:20]) / 20
    last = sum(losses[-20:]) / 20
    print(f"\n  前 20 步均值 {first:.4f}  后 20 步均值 {last:.4f}  降幅 {first-last:.4f}")
    print(f"  总用时 {(time.time()-t0)/60:.1f} 分钟  最终 val {v:.4f}")
    print(f"  收敛判定: {'CONVERGED' if last < first * 0.5 else 'NOT CONVERGED'}")


if __name__ == "__main__":
    main()
