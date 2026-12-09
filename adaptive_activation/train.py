"""在 tiny shakespeare (char-level) 上从零训练 4 层 / d=128 的 GPT。

与 nanoGPT 的差别只有：MLP 激活函数由 --act / config 决定，其余超参与结构保持一致。
默认针对 4GB 显卡配置：bf16 autocast + batch 32 x grad_accum 2（等效 batch 64）。

用法：
    <venv>\Scripts\python.exe train.py --config configs/small_fourier.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import time
from contextlib import nullcontext

import numpy as np
import torch

from model import GPT, GPTConfig

HERE = os.path.dirname(os.path.abspath(__file__))


# --------------------------------------------------------------------------- #
#  learning-rate schedule (nanoGPT: warmup + cosine decay)
# --------------------------------------------------------------------------- #
def get_lr(it: int, warmup: int, max_iters: int, lr: float, min_lr: float) -> float:
    if it < warmup:
        return lr * (it + 1) / max(1, warmup)
    if it > max_iters:
        return min_lr
    ratio = (it - warmup) / max(1, max_iters - warmup)
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return min_lr + coeff * (lr - min_lr)


# --------------------------------------------------------------------------- #
#  data
# --------------------------------------------------------------------------- #
def load_tokens(path: str) -> np.ndarray:
    return np.memmap(path, dtype=np.uint16, mode="r")


def get_batch(data: np.ndarray, block_size: int, batch_size: int, device: torch.device):
    ix = np.random.randint(0, len(data) - block_size - 1, size=batch_size)
    x = torch.stack([torch.from_numpy(data[i : i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + block_size].astype(np.int64)) for i in ix])
    if device.type == "cuda":
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, datasets, eval_iters, batch_size, block_size, device, ctx):
    out = {}
    model.eval()
    for split, data in datasets.items():
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(data, block_size, batch_size, device)
            with ctx:
                _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


# --------------------------------------------------------------------------- #
#  config plumbing
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=os.path.join(HERE, "configs", "small_fourier.json"))
    p.add_argument("--out_dir", default=None)
    p.add_argument("--max_iters", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--grad_accum", type=int, default=None)
    p.add_argument("--eval_interval", type=int, default=None)
    p.add_argument("--eval_iters", type=int, default=None)
    p.add_argument("--dtype", default=None, choices=["auto", "float32", "bf16", "fp16"])
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--act", default=None)
    p.add_argument("--n_layer", type=int, default=None)
    p.add_argument("--n_head", type=int, default=None)
    p.add_argument("--n_embd", type=int, default=None)
    p.add_argument("--block_size", type=int, default=None)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--tag", default=None, help="output dir suffix")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        raw = json.load(f)

    model_kwargs = raw["model"]
    train_kwargs = raw["train"]

    # CLI overrides
    for k in ("n_layer", "n_head", "n_embd", "block_size", "act"):
        v = getattr(args, k)
        if v is not None:
            model_kwargs[k] = v
    if args.act is not None and "act_kwargs" not in model_kwargs:
        model_kwargs["act_kwargs"] = {}
    for k in ("max_iters", "batch_size", "grad_accum", "eval_interval", "eval_iters", "dtype", "seed"):
        v = getattr(args, k)
        if v is not None:
            train_kwargs[k] = v

    cfg = GPTConfig(**model_kwargs)

    # ------------------------------------------------------------------ device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(train_kwargs["seed"])
    np.random.seed(train_kwargs["seed"])
    if device.type == "cuda":
        torch.cuda.manual_seed_all(train_kwargs["seed"])
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    dtype = train_kwargs["dtype"]
    if dtype == "auto":
        dtype = "bf16" if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else (
            "fp16" if device.type == "cuda" else "float32"
        )
    ptdtype = {"float32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[dtype]
    ctx = nullcontext() if dtype == "float32" else torch.autocast(device_type=device.type, dtype=ptdtype)
    scaler = torch.cuda.amp.GradScaler(enabled=(dtype == "fp16"))

    # ------------------------------------------------------------------- data
    data_dir = os.path.join(HERE, "data")
    train_data = load_tokens(os.path.join(data_dir, "train.bin"))
    val_data = load_tokens(os.path.join(data_dir, "val.bin"))
    with open(os.path.join(data_dir, "meta.pkl"), "rb") as f:
        meta = pickle.load(f)
    assert meta["vocab_size"] == cfg.vocab_size, (
        f"vocab mismatch: meta={meta['vocab_size']} config={cfg.vocab_size}")
    datasets = {"train": train_data, "val": val_data}

    # ------------------------------------------------------------------ model
    model = GPT(cfg).to(device)
    raw_model = model
    if args.compile and device.type == "cuda":
        model = torch.compile(model)
    print(f"activation      : {cfg.act} {cfg.act_kwargs}")
    print(f"layers/dim/head : {cfg.n_layer}/{cfg.n_embd}/{cfg.n_head}")
    print(f"params total    : {raw_model.num_parameters():,}")
    print(f"params non-emb  : {raw_model.num_parameters(non_embedding=True):,}")
    print(f"activation params: {raw_model.activation_params():,}")
    print(f"device/dtype    : {device} / {dtype}")
    print(f"block/batch     : {cfg.block_size} x {train_kwargs['batch_size']} x {train_kwargs['grad_accum']} "
          f"= {cfg.block_size * train_kwargs['batch_size'] * train_kwargs['grad_accum']:,} tokens/step")

    # -------------------------------------------------------------- optimizer
    # 相位是角度，不做 weight decay（衰减会把所有相位拉向 0，即纯余弦基）
    decay, no_decay = [], []
    for n, p in raw_model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() >= 2 and n.split(".")[-1] not in ("phase", "coef", "dc", "gain"):
            decay.append(p)
        else:
            no_decay.append(p)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": train_kwargs["weight_decay"]},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=train_kwargs["lr"],
        betas=(train_kwargs["beta1"], train_kwargs["beta2"]),
    )

    # ------------------------------------------------------------------ output
    run_name = args.tag or os.path.splitext(os.path.basename(args.config))[0]
    out_dir = args.out_dir or os.path.join(HERE, "out", run_name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump({"model": model_kwargs, "train": train_kwargs}, f, indent=2, ensure_ascii=False)
    log_path = os.path.join(out_dir, "log.csv")
    log_f = open(log_path, "w", encoding="utf-8", newline="")
    log_f.write("iter,train_loss,val_loss,lr,tokens,elapsed_s\n")

    # ------------------------------------------------------------------ loop
    batch_size = train_kwargs["batch_size"]
    grad_accum = train_kwargs["grad_accum"]
    block_size = cfg.block_size
    max_iters = train_kwargs["max_iters"]
    tokens_per_iter = batch_size * grad_accum * block_size

    print(f"out_dir         : {out_dir}")
    print(f"tokens / iter   : {tokens_per_iter:,}")
    print("-" * 82)

    best_val = float("inf")
    t0 = time.time()
    losses = {"train": float("nan"), "val": float("nan")}
    model.train()

    for it in range(max_iters + 1):
        lr = get_lr(it, train_kwargs["warmup_iters"], max_iters, train_kwargs["lr"], train_kwargs["min_lr"])
        for g in optimizer.param_groups:
            g["lr"] = lr

        if it % train_kwargs["eval_interval"] == 0 or it == max_iters:
            losses = estimate_loss(model, datasets, train_kwargs["eval_iters"], batch_size,
                                   block_size, device, ctx)
            elapsed = time.time() - t0
            print(f"iter {it:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} "
                  f"| lr {lr:.2e} | {elapsed:6.1f}s")
            log_f.write(f"{it},{losses['train']:.6f},{losses['val']:.6f},{lr:.3e},"
                        f"{it * tokens_per_iter},{elapsed:.2f}\n")
            log_f.flush()
            if losses["val"] < best_val:
                best_val = losses["val"]
                torch.save(
                    {"model": raw_model.state_dict(), "config": model_kwargs,
                     "iter": it, "best_val": best_val, "train": train_kwargs},
                    os.path.join(out_dir, "ckpt.pt"),
                )
            if it == max_iters:
                break

        # gradient accumulation
        optimizer.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            x, y = get_batch(train_data, block_size, batch_size, device)
            with ctx:
                _, loss = model(x, y)
                loss = loss / grad_accum
            scaler.scale(loss).backward()
        if train_kwargs["grad_clip"] > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), train_kwargs["grad_clip"])
        scaler.step(optimizer)
        scaler.update()

        if it % 50 == 0:
            elapsed = time.time() - t0
            print(f"  it {it:5d} | loss {loss.item() * grad_accum:.4f} | "
                  f"{tokens_per_iter * (it + 1) / max(elapsed, 1e-9):,.0f} tok/s")

    log_f.close()
    print("-" * 82)
    print(f"done. best val loss = {best_val:.4f}  ({(time.time() - t0) / 60:.2f} min)")
    print(f"checkpoint: {os.path.join(out_dir, 'ckpt.pt')}")


if __name__ == "__main__":
    main()
