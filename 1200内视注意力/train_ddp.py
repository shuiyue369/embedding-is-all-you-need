# -*- coding: utf-8 -*-
"""内视注意力 · DDP 训练（2 卡）"""
import argparse
import json
import math
import os
import time

import torch
import torch.distributed as dist

from data import build_index
from model_f import GPT2IntroF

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
    ap.add_argument("--steps", type=int, default=190)
    ap.add_argument("--micro", type=int, default=4, help="每卡每 micro-batch 的序列数")
    ap.add_argument("--accum", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--peak-lr", type=float, default=6e-4)
    ap.add_argument("--floor-lr", type=float, default=6e-5)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--out", default="/root/exp/intro/results/intro.jsonl")
    ap.add_argument("--ckpt", default="/root/exp/intro/ckpt/intro.pt")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    dev = f"cuda:{local}"
    MAIN = rank == 0

    seq_per_step = STEP_TOKENS // T                       # 512 条序列
    assert seq_per_step % (args.micro * world) == 0
    accum = args.accum or (seq_per_step // (args.micro * world))
    per_rank_tokens = args.micro * T                       # 每次 micro 的 token

    total_tokens = args.steps * STEP_TOKENS
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    tr, va, man = build_index(args.data_dir, total_tokens, 10 * 1024 * 1024, T, args.val_file)
    man.update(steps=args.steps, micro=args.micro, accum=accum, world=world,
               chunk=args.chunk, peak_lr=args.peak_lr, seed=args.seed, arm="intro")
    if MAIN:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        os.makedirs(os.path.dirname(args.ckpt), exist_ok=True)
        json.dump(man, open(os.path.join(os.path.dirname(args.out), "manifest.json"), "w"), indent=1)
        print(f"  语料 {args.data_dir} 分片 {len(man['shards'])} 可用 {tr.total:,} token")
        print(f"  训练 {total_tokens:,} token = {args.steps} 步 × {STEP_TOKENS:,}")
        print(f"  验证 {man['val_tokens']:,}（{man['val_file']}，不重叠）")
        print(f"  双卡 DDP：每卡 micri={args.micro} × accum={accum} × {world} 卡 = {seq_per_step} 序列/步")

    model = GPT2IntroF(chunk=args.chunk).to(dev)
    if MAIN:
        print(f"  参数 {model.n_params():,}（GPT-2 124,439,808，+{model.n_params()-124439808:,}）", flush=True)
    ddp = torch.nn.parallel.DistributedDataParallel(
        model, device_ids=[local], find_unused_parameters=True)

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
        if MAIN:
            print(f"  [resume] step {start}（token {start*STEP_TOKENS:,}）", flush=True)

    mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=dev), diagonal=1)
    vb = va.get(0, 10 * 1024 * 1024, T)
    val_x = torch.tensor(vb, dtype=torch.long)
    del vb

    def evaluate():
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for i in range(rank * 4, val_x.shape[0], 8 * world):
                b = val_x[i:i + 4].to(dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = model(b, mask)
                tot += torch.nn.functional.cross_entropy(
                    lg[:, :-1].float().reshape(-1, lg.size(-1)), b[:, 1:].reshape(-1),
                    reduction="sum").item()
                n += b.shape[0] * (T - 1)
        t = torch.tensor([tot, n], device=dev)
        dist.all_reduce(t)
        model.train()
        return (t[0] / t[1]).item()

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
            # 每卡读不同区段：rank 偏移 + accum 内偏移
            off = tok_done + (a * world + rank) * per_rank_tokens
            b = torch.tensor(tr.get(off, per_rank_tokens, T), dtype=torch.long, device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = ddp(b, mask)
            loss = torch.nn.functional.cross_entropy(
                lg[:, :-1].float().reshape(-1, lg.size(-1)), b[:, 1:].reshape(-1),
                reduction="sum")
            (loss / (seq_per_step * (T - 1))).backward()
            s += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        opt.step()
        tok_done += STEP_TOKENS

        if step % 5 == 0 and MAIN:
            el = time.time() - t0
            st = step - start + 1
            print(f"  step {step:>5}/{args.steps}  loss {s/(seq_per_step*(T-1)):.4f}  "
                  f"lr {lr:.2e}  {el/st:.2f}s/step  {STEP_TOKENS*st/el/1000:.0f}k tok/s  "
                  f"{tok_done/1e9:.3f}B  mem {torch.cuda.max_memory_allocated()/2**30:.1f}GB",
                  flush=True)

        if (step + 1) % args.eval_every == 0 or step == args.steps - 1:
            v = evaluate()
            if MAIN:
                rec = {"step": step + 1, "tokens": tok_done, "val_loss": v,
                       "val_ppl": math.exp(v), "lr": lr,
                       "sec_per_step": (time.time() - t0) / (step - start + 1),
                       "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30}
                print(f"       [eval] val {v:.4f}  ppl {math.exp(v):.2f}", flush=True)
                os.makedirs(os.path.dirname(args.out), exist_ok=True)
                with open(args.out, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                            "step": step + 1, "manifest": man}, args.ckpt)

    if MAIN:
        print(f"  完成 {args.steps} 步 {tok_done:,} token {(time.time()-t0)/3600:.2f} 小时")


if __name__ == "__main__":
    main()
