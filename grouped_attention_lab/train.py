"""Train a char-level GPT on tiny Shakespeare, standard vs grouped attention."""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import GPT, build_layer_types


def load_data(path, device):
    text = open(path, "r", encoding="utf-8").read()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(data))
    train, val = data[:n].to(device), data[n:].to(device)
    return train, val, len(chars)


def get_batch(data, batch_size, seq_len, gen, device, offset):
    ix = torch.randint(0, len(data) - seq_len - 1, (batch_size,), generator=gen)
    x = data[ix.to(device, non_blocking=True)[:, None] + offset]
    y = data[ix.to(device, non_blocking=True)[:, None] + offset + 1]
    return x, y


def make_val_batches(val, batch_size, seq_len, n_batches, device, seed=12345):
    gen = torch.Generator().manual_seed(seed)
    offs = torch.arange(seq_len, device=device)
    batches = []
    for _ in range(n_batches):
        ix = torch.randint(0, len(val) - seq_len - 1, (batch_size,), generator=gen)
        ix = ix.to(device)
        batches.append((val[ix[:, None] + offs], val[ix[:, None] + offs + 1]))
    return batches


def lr_at(step, total, base_lr, min_lr, warmup):
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    t = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * t))


@torch.no_grad()
def evaluate(model, batches, amp):
    model.eval()
    losses = []
    for x, y in batches:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--attn", default="full", choices=["full", "gha"])
    ap.add_argument("--coarse", default="token", choices=["token", "summary"])
    ap.add_argument("--layer-mode", default=None,
                    help="full | gha | alternate | firstK | lastK (default: from attn)")
    ap.add_argument("--group-size", type=int, default=5)
    ap.add_argument("--local-groups", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seq-len", type=int, default=640)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layer", type=int, default=6)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--eval-interval", type=int, default=200)
    ap.add_argument("--eval-batches", type=int, default=24)
    ap.add_argument("--data", default="data/input.txt")
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--no-amp", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = "cuda"
    torch.set_float32_matmul_precision("high")
    amp = not args.no_amp

    train, val, vocab = load_data(args.data, device)
    offset = torch.arange(args.seq_len, device=device)
    data_gen = torch.Generator().manual_seed(10_000 + args.seed)
    val_batches = make_val_batches(val, args.batch_size, args.seq_len,
                                   args.eval_batches, device)

    if args.layer_mode:
        layer_types = build_layer_types(args.n_layer, args.layer_mode)
    else:
        layer_types = build_layer_types(args.n_layer, args.attn)
    model = GPT(vocab, d_model=args.d_model, n_layer=args.n_layer,
                n_head=args.n_head, seq_len=args.seq_len, layer_types=layer_types,
                group_size=args.group_size, local_groups=args.local_groups,
                coarse_mode=args.coarse, dropout=args.dropout).to(device)
    opt = model.configure_optimizers(args.lr, args.weight_decay)

    n_params = model.num_params()
    attn_pairs = model.attention_pairs(args.seq_len)
    flops_per_token = model.flops_per_token(args.seq_len)
    print(f"[{args.name} s{args.seed}] params={n_params} pairs={attn_pairs} "
          f"flops/tok={flops_per_token:.0f}", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f"{args.name}_s{args.seed}.json")

    train_curve, val_curve = [], []
    step_times = []
    peak_mem = 0.0
    t_start = time.perf_counter()
    model.train()
    for step in range(args.steps):
        lr = lr_at(step, args.steps, args.lr, args.min_lr, args.warmup)
        for pg in opt.param_groups:
            pg["lr"] = lr

        x, y = get_batch(train, args.batch_size, args.seq_len, data_gen, device, offset)

        ev0 = ev1 = None
        if 100 <= step < 200:
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            _, loss = model(x, y)
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        if ev1 is not None:
            ev1.record()
            torch.cuda.synchronize()
            step_times.append(ev0.elapsed_time(ev1))

        if step % 50 == 0:
            train_curve.append({"step": step, "loss": loss.item(), "lr": lr})

        if step > 0 and (step % args.eval_interval == 0 or step == args.steps - 1):
            v = evaluate(model, val_batches, amp)
            val_curve.append({"step": step, "loss": v})
            print(f"  step {step:5d} train {loss.item():.4f} val {v:.4f} "
                  f"lr {lr:.2e} mem {torch.cuda.max_memory_allocated()/2**20:.0f}MiB", flush=True)

        if step % 200 == 0:
            peak_mem = max(peak_mem, torch.cuda.max_memory_allocated() / 2**20)

    total_time = time.perf_counter() - t_start
    final_val = evaluate(model, val_batches, amp)
    val_curve.append({"step": args.steps, "loss": final_val})
    best = min(val_curve, key=lambda d: d["loss"])
    median_step = sorted(step_times)[len(step_times) // 2] if step_times else total_time / args.steps * 1000
    tokens_per_step = args.batch_size * args.seq_len

    result = {
        "name": args.name,
        "seed": args.seed,
        "config": vars(args),
        "layer_types": layer_types,
        "params": n_params,
        "vocab_size": vocab,
        "steps": args.steps,
        "tokens_seen": args.steps * tokens_per_step,
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "best_val": best["loss"],
        "best_val_step": best["step"],
        "final_val": final_val,
        "val_curve": val_curve,
        "train_curve": train_curve,
        "total_time_s": total_time,
        "step_time_ms_median": median_step,
        "tokens_per_s": tokens_per_step / (median_step / 1000),
        "peak_mem_mib": peak_mem,
        "attention_pairs": attn_pairs,
        "flops_per_token": flops_per_token,
        "flops_total_fwd_est": flops_per_token * args.steps * tokens_per_step,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"DONE {args.name} s{args.seed}: best={best['loss']:.4f} final={final_val:.4f} "
          f"time={total_time:.1f}s step={median_step:.1f}ms tok/s={tokens_per_step/(median_step/1000):.0f} "
          f"mem={peak_mem:.0f}MiB", flush=True)


if __name__ == "__main__":
    main()
