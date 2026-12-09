# -*- coding: utf-8 -*-
"""内视注意力 · 训练脚本（顺序切片，纯 intro 臂）"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

from data import build_index
from model import GPT2Intro

STEP_TOKENS = 524288
T = 1024


def lr_at(step, total, peak, warm, floor):
    if step < warm:
        return peak * (step + 1) / warm
    t = (step - warm) / max(1, total - warm)
    return floor + (peak - floor) * 0.5 * (1 + math.cos(math.pi * t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/root/data/fineweb10B")
    ap.add_argument("--val-file", default="fineweb_val_000000.bin")
    ap.add_argument("--steps", type=int, default=1908)
    ap.add_argument("--micro", type=int, default=1)
    ap.add_argument("--accum", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--peak-lr", type=float, default=6e-4)
    ap.add_argument("--floor-lr", type=float, default=6e-5)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--out", default="/root/exp/intro/results/intro.jsonl")
    ap.add_argument("--ckpt", default="/root/exp/intro/ckpt/intro.pt")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    accum = args.accum or (STEP_TOKENS // T // args.micro)
    assert accum * args.micro * T == STEP_TOKENS, "micro×accum×T 必须等于 524288"
    total_tokens = args.steps * STEP_TOKENS

    dev = "cuda:0"
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    tr, va, man = build_index(args.data_dir, total_tokens, 10 * 1024 * 1024, T, args.val_file)
    man.update(steps=args.steps, micro=args.micro, accum=accum, chunk=args.chunk,
               peak_lr=args.peak_lr, floor_lr=args.floor_lr, warmup=args.warmup,
               seed=args.seed, arm="intro")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    os.makedirs(os.path.dirname(args.ckpt), exist_ok=True)
    json.dump(man, open(os.path.join(os.path.dirname(args.out), "manifest.json"), "w"), indent=1)

    print(f"  语料 {args.data_dir}  分片 {len(man['shards'])} 个  可用 {tr.total:,} token")
    print(f"  训练 {total_tokens:,} token = {args.steps} 步 × {STEP_TOKENS:,}")
    print(f"  验证 {man['val_tokens']:,} token（{man['val_file']}，与训练不重叠）")

    model = GPT2Intro(chunk=args.chunk).to(dev)
    npar = model.n_params()
    print(f"  参数 {npar:,}（标准 GPT-2 124,439,808，增量 {npar-124439808:,}）", flush=True)

    decay, nodecay = [], []
    for n, p in model.named_parameters():
        (decay if p.dim() >= 2 else nodecay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd},
                             {"params": nodecay, "weight_decay": 0.0}],
                            lr=args.peak_lr, betas=(0.9, 0.95), eps=1e-8, fused=True)

    start = 0
    if args.resume and os.path.exists(args.ckpt):
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        start = ck["step"]
        print(f"  [resume] 从 step {start} 继续（token 偏移 {start*STEP_TOKENS:,}）", flush=True)

    mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=dev), diagonal=1)
    eval_bins = va.get(0, 10 * 1024 * 1024, T)          # (9765, 1024) 固定验证
    val_x = torch.tensor(eval_bins, dtype=torch.long)
    del eval_bins

    def evaluate():
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for i in range(0, val_x.shape[0], 8):
                b = val_x[i:i + 8].to(dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = model(b, mask)
                loss = torch.nn.functional.cross_entropy(
                    lg[:, :-1].float().reshape(-1, lg.size(-1)), b[:, 1:].reshape(-1),
                    reduction="sum")
                tot += loss.item(); n += b.shape[0] * (T - 1)
        model.train()
        return tot / n

    def save(step):
        for old in (f"{args.ckpt}.{step-200}", f"{args.ckpt}.{step-300}"):
            if os.path.exists(old):
                os.remove(old)
        prev = f"{args.ckpt}.{step-100}"
        if os.path.exists(args.ckpt):
            os.rename(args.ckpt, prev)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "step": step, "manifest": man}, args.ckpt + ".tmp")
        os.rename(args.ckpt + ".tmp", args.ckpt)

    model.train()
    t0 = time.time()
    tok_done = start * STEP_TOKENS
    for step in range(start, args.steps):
        lr = lr_at(step, args.steps, args.peak_lr, args.warmup, args.floor_lr)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        s = 0.0
        for a in range(accum):
            off = tok_done + a * args.micro * T
            b = torch.tensor(tr.get(off, args.micro * T, T), dtype=torch.long, device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(b, mask)
            loss = torch.nn.functional.cross_entropy(
                lg[:, :-1].float().reshape(-1, lg.size(-1)), b[:, 1:].reshape(-1),
                reduction="sum")
            (loss / (accum * args.micro * (T - 1))).backward()
            s += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        opt.step()
        tok_done += STEP_TOKENS

        if step % 10 == 0:
            el = time.time() - t0
            print(f"  step {step:>6}/{args.steps}  loss {s/(accum*args.micro*(T-1)):.4f}  "
                  f"lr {lr:.2e}  {el/(step-start+1):.2f}s/step  "
                  f"{STEP_TOKENS*(step-start+1)/el/1000:.0f}k tok/s  "
                  f"{tok_done/1e9:.3f}B tok", flush=True)

        if (step + 1) % args.eval_every == 0 or step == args.steps - 1:
            v = evaluate()
            rec = {"step": step + 1, "tokens": tok_done, "val_loss": v,
                   "val_ppl": math.exp(v), "train_loss": s / (accum * args.micro * (T - 1)),
                   "lr": lr, "sec_per_step": (time.time() - t0) / (step - start + 1)}
            print(f"       [eval] val {v:.4f}  ppl {math.exp(v):.2f}", flush=True)
            with open(args.out, "a") as f:
                f.write(json.dumps(rec) + "\n")
        if (step + 1) % args.save_every == 0 or step == args.steps - 1:
            save(step + 1)

    print(f"  完成：{args.steps} 步，{tok_done:,} token，用时 {(time.time()-t0)/3600:.2f} 小时")


if __name__ == "__main__":
    main()
