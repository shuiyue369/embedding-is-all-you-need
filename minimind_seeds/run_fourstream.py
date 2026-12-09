# -*- coding: utf-8 -*-
"""四流玩具 vs 标准/立体：同一 TinyShakespeare 任务上的收敛对比"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fourstream import FourStreamLM          # noqa: E402
from stereo3d import StereoLM                # noqa: E402

DATA = r"C:\Users\34318\Desktop\embedding is all you need\matrix_param_study\data\tinyshakespeare\input.txt"


def get_data(T):
    txt = open(DATA, encoding="utf-8").read()
    chars = sorted(set(txt))
    stoi = {c: i for i, c in enumerate(chars)}
    ids = np.array([stoi[c] for c in txt], dtype=np.int64)
    n = int(len(ids) * 0.9)
    return ids[:n], ids[n:], len(chars), T


def run(kind, steps, T=128, B=16, d=128, r=4, L=4, lr=3e-3, dev="cuda"):
    tr, va, V, T = get_data(T)
    torch.manual_seed(0)
    if kind == "streams":
        m = FourStreamLM(V, d=d, n_stream=r, n_blocks=L, n_head=4, ctx=T)
    else:
        m = StereoLM(V, d=d, r=r, n_blocks=L, n_head=4, ctx=T)
    m = m.to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    rng = np.random.default_rng(0)

    @torch.no_grad()
    def ev():
        m.eval()
        tot = 0.0
        for _ in range(20):
            s = rng.integers(0, len(va) - T - 2)
            b = torch.as_tensor(np.stack([va[s:s + T + 1] for _ in range(1)])).long().to(dev)
            lg = m(b[:, :-1])
            tot += F.cross_entropy(lg.reshape(-1, V), b[:, 1:].reshape(-1)).item()
        m.train()
        return tot / 20

    t0 = time.time()
    ls = []
    for step in range(steps):
        st = rng.integers(0, len(tr) - T - 1, size=B)
        b = torch.as_tensor(np.stack([tr[s:s + T + 1] for s in st])).long().to(dev)
        lg = m(b[:, :-1])
        loss = F.cross_entropy(lg.reshape(-1, V), b[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step(); sched.step()
        ls.append(loss.item())
        if step % 100 == 0:
            print(f"  [{kind} r={r}] step {step:>4} loss {loss.item():.4f} gn {gn.item():.2f} "
                  f"{(time.time()-t0)/(step+1):.3f}s/step", flush=True)
    v = ev()
    print(f"  [{kind} r={r}] 参数 {m.n_params():,}  最终 VAL {v:.4f} ppl {math.exp(v):.2f}  "
          f"train 前20 {sum(ls[:20])/20:.2f} → 后20 {sum(ls[-20:])/20:.2f}  "
          f"{time.time()-t0:.0f}s", flush=True)
    return v


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--r", type=int, default=4)
    args = ap.parse_args()
    res = {}
    for kind, r in (("matrix", 1), ("matrix", args.r), ("streams", args.r)):
        res[(kind, r)] = run(kind, args.steps, r=r)
    print("\n  === 汇总 ===")
    for k, v in res.items():
        print(f"    {k[0]:<7} r={k[1]}  val {v:.4f}  ppl {math.exp(v):.2f}")
