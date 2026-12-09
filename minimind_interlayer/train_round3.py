# -*- coding: utf-8 -*-
"""MiniMind r=4 第三轮：层间注意力（多维、块压缩、α 逐步开放）

两臂：
  ctrl : 继续训练，不加层间注意力
  inter: 加层间注意力，α 从 0.01 线性升到 1.0

评测协议（两臂完全一致）：docs_mini_val.npy，文档级，ignore PAD，
token 级 CE —— 绝对值和第二轮日志不可比（其 top-k 口径不同），
但两臂之间的配对比较有效。
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
MM = r"C:\Users\34318\Desktop\embedding is all you need\10.16\实验\minimind"
sys.path.insert(0, os.path.join(MM, "code"))
sys.path.insert(0, HERE)

from smallmodel import SmallLM                    # noqa: E402
from smoke_interlayer import SmallLMInter         # noqa: E402

PAD = 0


def load_model(ckpt, inter, G=2):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = ck["model"]
    V, d = sd["tok.weight"].shape
    r = sd["row_emb"].shape[0]
    nb = len({k.split(".")[1] for k in sd if k.startswith("blocks.")})
    nh = sd["blocks.0.Wq.weight"].shape[0] // 64
    nkv = sd["blocks.0.Wk.weight"].shape[0] // 64
    inter_dim = sd["blocks.0.gate_proj.weight"].shape[0]
    base = SmallLM(vocab=V, d=d, r=r, n_blocks=nb, n_heads=nh, n_kv=nkv, hd=64,
                   inter=inter_dim, readout="res", mlp_bias=any("bg" in k for k in sd))
    base.load_state_dict(sd, strict=True)
    if inter:
        m = SmallLMInter(base, G=G)
        m.mix.alpha.data.fill_(0.01)
    else:
        m = base
    return m, V, r


@torch.no_grad()
def evaluate(m, val, dev, max_docs=200):
    m.eval()
    tot, cnt = 0.0, 0
    for s in range(0, min(len(val), max_docs), 8):
        ids = torch.as_tensor(np.asarray(val[s:s + 8]), dtype=torch.long).to(dev)
        lab = ids.clone()
        lab[ids == PAD] = -100
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = m(ids[:, :-1])
        o = o.float()
        tot += F.cross_entropy(o.reshape(-1, o.size(-1)), lab[:, 1:].reshape(-1),
                               ignore_index=-100, reduction="sum").item()
        cnt += (lab[:, 1:] != -100).sum().item()
    m.train()
    return tot / cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["ctrl", "inter"], required=True)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--B", type=int, default=4)
    ap.add_argument("--T", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--ramp", type=float, default=0.2, help="α 在前多少比例步数内升到 1")
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--outdir", default=os.path.join(HERE, "runs"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = "cuda"
    os.makedirs(args.outdir, exist_ok=True)
    tag = f"r3_{args.arm}"
    log = open(os.path.join(args.outdir, f"{tag}.jsonl"), "a")

    m, V, r = load_model(os.path.join(MM, "ckpt", "r4_aligned.pt"), args.arm == "inter")
    m = m.cuda()
    npar = sum(p.numel() for p in m.parameters())
    print(f"  [{tag}] 参数 {npar:,}  r={r}  V={V}", flush=True)

    va = np.load(os.path.join(MM, "data", "docs_mini_val.npy"), allow_pickle=True)
    tr = np.load(os.path.join(MM, "data", "docs_mini.npy"), allow_pickle=True)
    print(f"  [{tag}] 训练文档 {len(tr)}  验证文档 {len(va)}", flush=True)

    v0 = evaluate(m, va, dev)
    print(f"  [{tag}] 起点 val {v0:.4f}  ppl {math.exp(v0):.2f}", flush=True)
    log.write(json.dumps({"step": 0, "val": v0, "alpha": 0.0}) + "\n")
    log.flush()

    decay = [p for n, p in m.named_parameters() if p.dim() >= 2]
    nodecay = [p for n, p in m.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd},
                             {"params": nodecay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr,
                                                total_steps=args.steps, pct_start=0.05)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        if args.arm == "inter":
            frac = min(1.0, step / max(1.0, args.ramp * args.steps))
            m.mix.alpha.data.fill_(0.01 + (1.0 - 0.01) * frac)
        idx = rng.integers(0, len(tr), size=args.B)
        ids = torch.as_tensor(np.asarray([np.asarray(tr[i])[:args.T + 1] for i in idx]),
                              dtype=torch.long).cuda()
        if ids.shape[1] < args.T + 1:
            continue
        x, y = ids[:, :-1], ids[:, 1:].clone()
        y[x == PAD] = -100
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = m(x)
        loss = F.cross_entropy(o.float().reshape(-1, o.size(-1)), y.reshape(-1),
                               ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 20 == 0:
            print(f"  [{tag}] step {step:>4} loss {loss.item():.4f} "
                  f"lr {sched.get_last_lr()[0]:.2e} "
                  f"a={float(m.mix.alpha) if args.arm == 'inter' else 0:.3f} "
                  f"mem {torch.cuda.max_memory_allocated()/2**30:.2f}GB "
                  f"{time.time()-t0:.0f}s", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            v = evaluate(m, va, dev)
            rec = {"step": step, "val": v, "ppl": math.exp(v),
                   "alpha": float(m.mix.alpha) if args.arm == "inter" else 0.0,
                   "sec": time.time() - t0}
            print(f"  [{tag}] step {step:>4} VAL {v:.4f} ppl {math.exp(v):.2f}", flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            torch.save({"model": m.state_dict(), "step": step, "arm": args.arm},
                       os.path.join(args.outdir, f"{tag}.pt"))
    print(f"  [{tag}] 完成 {args.steps} 步 {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
