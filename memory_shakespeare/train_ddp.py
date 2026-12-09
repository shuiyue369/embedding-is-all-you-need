# -*- coding: utf-8 -*-
"""DDP training of the ConvMemory model on sequential FineWeb slices.

Launch:
  torchrun --nproc_per_node=2 train_ddp.py --total_tokens 10e9 ...
"""
import argparse
import json
import math
import os
import time
from contextlib import nullcontext

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import bf16_compress_hook
from torch.nn.parallel import DistributedDataParallel as DDP

from data import FinewebData, SequentialFineweb
from model import build_model

MEM_ARGS = dict(vocab_size=50257, block_size=1024, n=24, m=2520, stride=39,
                n_layer=12, n_head=12, latent_mult=4, d_attn=672)


def get_lr(step, lr, min_lr, warmup, total):
    if step < warmup:
        return lr * (step + 1) / max(1, warmup)
    if step >= total:
        return min_lr
    ratio = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (lr - min_lr) * (1 + math.cos(math.pi * ratio))


@torch.no_grad()
def evaluate(model, source, device, iters, batch, gen):
    model.eval()
    total, count = 0.0, 0
    for _ in range(iters):
        x, y = source.sample(gen, batch)
        if x is None:
            break
        x, y = x.to(device), y.to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        loss = F.cross_entropy(logits.float().reshape(-1, 50257), y.reshape(-1))
        total += loss.item()
        count += 1
    model.train()
    return total / max(1, count)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="/root/data/fineweb10B")
    ap.add_argument("--run_name", default="convmem_124m")
    ap.add_argument("--out_dir", default="/root/convmem/runs")
    ap.add_argument("--batch", type=int, default=4, help="sequences per rank per step")
    ap.add_argument("--block", type=int, default=1024)
    ap.add_argument("--total_tokens", type=float, default=10e9)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--min_lr", type=float, default=6e-5)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--log_interval", type=int, default=50)
    ap.add_argument("--eval_interval", type=int, default=5000)
    ap.add_argument("--eval_iters", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--save_every", type=int, default=2000)
    ap.add_argument("--save_at", default="",
                    help="comma separated token marks to checkpoint, e.g. 2e8,5e8,1e9")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--m", type=int, default=2520)
    ap.add_argument("--stride", type=int, default=39)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--d_attn", type=int, default=672)
    ap.add_argument("--latent", type=int, default=4)
    ap.add_argument("--latent_layers", type=int, default=2)
    ap.add_argument("--channels", type=int, default=1)
    ap.add_argument("--accum", type=int, default=1,
                    help="micro-batches accumulated per optimizer step (allreduce once)")
    args = ap.parse_args()

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    torch.manual_seed(args.seed)

    out_dir = os.path.join(args.out_dir, args.run_name)
    if rank == 0:
        os.makedirs(out_dir, exist_ok=True)
        print(json.dumps({k: v for k, v in vars(args).items()}, indent=1), flush=True)

    cfg = dict(vocab_size=50257, block_size=args.block, n=args.n, m=args.m,
               stride=args.stride, n_layer=args.layers, n_head=args.heads,
               latent_mult=args.latent, d_attn=args.d_attn, n_channel=args.channels,
               latent_layers=args.latent_layers)
    model, model_cfg = build_model("memory", model_seed=args.seed, **cfg)
    model = model.to(device)
    model.use_checkpoint = False
    n_params = sum(p.numel() for p in model.parameters())
    if rank == 0:
        print("params:", n_params, "| s:", model_cfg.s, "| r:", model_cfg.r, flush=True)
    # conv2d needs grad for the param tensors under DDP
    model = DDP(model, device_ids=[local], gradient_as_bucket_view=True)
    model.register_comm_hook(state=None, hook=bf16_compress_hook)

    tokens_per_step = world * args.batch * args.block * args.accum
    total_steps = int(args.total_tokens / tokens_per_step)
    if rank == 0:
        print("tokens/step: %d | total steps: %d" % (tokens_per_step, total_steps), flush=True)

    train_src = SequentialFineweb(args.data_dir, args.block, rank=rank, world_size=world)
    val_src = FinewebData(args.data_dir, args.block, val=True)
    val_gen = torch.Generator().manual_seed(2025)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95),
                                  eps=1e-8, fused=True)
    save_marks = {}
    if args.save_at:
        for tok in args.save_at.split(","):
            tok = float(tok.strip())
            save_marks[int(round(tok / tokens_per_step))] = tok
    start_step = 0
    ckpt_path = os.path.join(out_dir, "last.pt")
    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.module.load_state_dict(ck["model"])
        if "optimizer" in ck:
            optimizer.load_state_dict(ck["optimizer"])
        start_step = ck["step"]
        train_src.pos = start_step * tokens_per_step + rank * args.batch * args.block
        if rank == 0:
            print("resumed from step %d (pos %d)" % (start_step, train_src.pos), flush=True)
    t0 = time.time()
    best = float("inf")
    log = open(os.path.join(out_dir, "train_log.csv"), "a") if rank == 0 else None
    metrics = open(os.path.join(out_dir, "metrics.jsonl"), "a") if rank == 0 else None

    for step in range(start_step, total_steps):
        lr = get_lr(step, args.lr, args.min_lr, args.warmup, total_steps)
        for g in optimizer.param_groups:
            g["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        loss_value = 0.0
        exhausted = False
        for micro in range(args.accum):
            batch = train_src.sample(args.batch)
            if batch is None:                 # end of the stream: one epoch done
                exhausted = True
                break
            x, y = batch[0].to(device), batch[1].to(device)
            ctx = model.no_sync() if micro < args.accum - 1 else nullcontext()
            with ctx:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(x)
                    loss = F.cross_entropy(logits.float().reshape(-1, 50257), y.reshape(-1))
                (loss / args.accum).backward()
            loss_value += loss.item() / args.accum
        if exhausted:
            if rank == 0:
                print("stream exhausted at step %d" % step, flush=True)
            break
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if rank == 0 and step in save_marks:
            mark = save_marks[step]
            path = os.path.join(out_dir, "ckpt_%dB.pt" % int(round(mark / 1e9 if mark >= 1e9 else mark / 1e6)))
            name = "ckpt_%d%s.pt" % (int(mark / 1e9) if mark >= 1e9 else int(mark / 1e6),
                                     "B" if mark >= 1e9 else "M")
            path = os.path.join(out_dir, name)
            torch.save({"model": model.module.state_dict(), "optimizer": optimizer.state_dict(),
                        "cfg": vars(model_cfg), "step": step, "tokens": step * tokens_per_step},
                       path)
            print("saved checkpoint %s at step %d" % (name, step), flush=True)

        if rank == 0 and step > 0 and step % args.save_every == 0:
            torch.save({"model": model.module.state_dict(), "optimizer": optimizer.state_dict(),
                        "step": step, "cfg": vars(model_cfg)}, ckpt_path)
            print("saved checkpoint at step %d" % step, flush=True)

        if rank == 0 and step % args.log_interval == 0:
            el = time.time() - t0
            print("step %6d | loss %.4f | lr %.2e | %.1fs | %.0f tok/s"
                  % (step, loss_value, lr, el, (step - start_step + 1) * tokens_per_step / max(el, 1e-9)),
                  flush=True)
            log.write("%d,%.6f,%.6e,%.1f\n" % (step, loss_value, lr, el))
            log.flush()

        if step > 0 and step % args.eval_interval == 0:
            vl = evaluate(model.module, val_src, device, args.eval_iters, args.batch, val_gen)
            if rank == 0:
                print("EVAL step %6d | val %.4f | ppl %.2f" % (step, vl, math.exp(min(vl, 20))),
                      flush=True)
                metrics.write(json.dumps({"step": step, "val_loss": vl,
                                          "tokens": step * tokens_per_step}) + "\n")
                metrics.flush()
                if vl < best:
                    best = vl
                    torch.save({"model": model.module.state_dict(), "cfg": vars(model_cfg),
                                "step": step, "val_loss": vl}, os.path.join(out_dir, "best.pt"))
        dist.barrier() if False else None

    if rank == 0:
        torch.save({"model": model.module.state_dict(), "optimizer": optimizer.state_dict(),
                    "cfg": vars(model_cfg), "step": total_steps, "val_loss": best},
                   os.path.join(out_dir, "last.pt"))
        print("done in %.0f s" % (time.time() - t0), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
