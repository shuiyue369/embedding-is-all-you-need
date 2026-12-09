# -*- coding: utf-8 -*-
"""Train BaselineGPT or MemoryGPT on TinyShakespeare with an identical budget."""

import argparse
import json
import math
import os
import time
from dataclasses import asdict

import torch
from torch.nn import functional as F

from data import (ByteTokenizer, CharTokenizer, FinewebData, Gpt2Tokenizer,
                   load_byte_dataset, load_byte_pair, load_dataset, make_batch,
                   sample_starts)
from model import (
    BASELINE_PARAMS,
    BLOCK_SIZE,
    EXPECTED_PARAMS,
    VOCAB_SIZE,
    build_model,
    baseline_param_breakdown,
    count_params,
    memory_param_breakdown,
)

EFFECTIVE_BATCH = 12
DATA_SEED = 1337
VALIDATION_SEED = 2025
MODEL_SEED = 1337


def get_lr(step, base_lr, min_lr, warmup_steps, decay_steps):
    if step < warmup_steps:
        return base_lr * (step + 1) / (warmup_steps + 1)
    ratio = (step - warmup_steps) / max(1, decay_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return min_lr + coeff * (base_lr - min_lr)


def make_optimizer(model, lr, weight_decay, betas, eps, fused=False, capturable=False):
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=eps,
                             fused=fused if torch.cuda.is_available() else False,
                             capturable=capturable)


@torch.no_grad()
def evaluate(model, model_type, val_ids, val_starts, device, use_amp, vocab,
             source=None, gen=None, iters=20):
    """Average loss over 20 groups x 12 sequences (equal weight per sequence)."""
    model.eval()
    total = 0.0
    count = 0
    n_groups = iters if source is not None else val_starts.shape[0]
    for g in range(n_groups):
        if source is not None:
            x, y = source.sample(gen, EFFECTIVE_BATCH)
        else:
            starts = val_starts[g]
            x, y = make_batch(val_ids, starts, BLOCK_SIZE)
        x, y = x.to(device), y.to(device)
        n_seq = x.shape[0]
        if model_type == "baseline":
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(x)
            loss = F.cross_entropy(logits.float().reshape(-1, vocab), y.reshape(-1))
            total += loss.item() * n_seq
            count += n_seq
        else:
            for i in range(n_seq):
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    logits = model(x[i:i + 1])
                loss = F.cross_entropy(
                    logits.float().reshape(-1, vocab), y[i:i + 1].reshape(-1)
                )
                total += loss.item()
                count += 1
    model.train()
    return total / count


def save_checkpoint(path, model, optimizer, model_type, model_cfg, train_cfg,
                    step, best_val, tokenizer):
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "model_type": model_type,
            "model_config": asdict(model_cfg) if hasattr(model_cfg, "__dataclass_fields__") else model_cfg,
            "train_config": train_cfg,
            "step": step,
            "best_val_loss": best_val,
            "chars": tokenizer.chars,
            "tokenizer": tokenizer.to_json(),
        },
        path,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_type", choices=["baseline", "memory"], required=True)
    ap.add_argument("--data_path", default="data/tinyshakespeare/input.txt")
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--max_steps", type=int, default=2000)
    ap.add_argument("--eval_interval", type=int, default=250)
    ap.add_argument("--eval_iters", type=int, default=20)
    ap.add_argument("--log_interval", type=int, default=1)
    # optional overrides, used only for exploratory parameter-allocation runs
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--n_channel", type=int, default=None)
    ap.add_argument("--latent_mult", type=int, default=None)
    ap.add_argument("--latent_layers", type=int, default=None)
    ap.add_argument("--write_bias", type=str, default=None,
                    choices=["none", "demean", "plain"])
    ap.add_argument("--m", type=int, default=None)
    ap.add_argument("--stride", type=int, default=None)
    ap.add_argument("--num_layers", type=int, default=None)
    ap.add_argument("--block_size", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--n_head", type=int, default=None)
    ap.add_argument("--d_attn", type=int, default=None,
                    help="attention inner width (residual stays n*n)")
    ap.add_argument("--mlp_hidden", type=int, default=None)
    ap.add_argument("--n_embd", type=int, default=None)
    ap.add_argument("--fineweb_dir", default=None,
                    help="GPT-2 BPE FineWeb shard directory (uint16, vocab 50257)")
    ap.add_argument("--train_file", default=None, help="raw byte file for training")
    ap.add_argument("--val_file", default=None, help="raw byte file for validation")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min_lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--micro_batch", type=int, default=1)
    ap.add_argument("--fused_adam", action="store_true")
    ap.add_argument("--cuda_graph", action="store_true",
                    help="capture the whole step in a CUDA graph (bf16, no grad scaler)")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--no_checkpoint", action="store_true")
    ap.add_argument("--seed", type=int, default=1337,
                    help="model init seed and data-order seed (validation seed stays 2025)")
    ap.add_argument("--byte_level", action="store_true")
    ap.add_argument("--train_bytes", type=int, default=20000000)
    ap.add_argument("--val_offset", type=int, default=90000000)
    ap.add_argument("--val_bytes", type=int, default=5000000)
    args = ap.parse_args()

    global BLOCK_SIZE, EFFECTIVE_BATCH
    if args.block_size is not None:
        BLOCK_SIZE = args.block_size
    if args.batch_size is not None:
        EFFECTIVE_BATCH = args.batch_size

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device.startswith("cuda"):
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    use_amp = device.startswith("cuda")

    torch.manual_seed(args.seed)
    fineweb_train = fineweb_val = None
    if args.fineweb_dir:
        fineweb_train = FinewebData(args.fineweb_dir, BLOCK_SIZE)
        fineweb_val = FinewebData(args.fineweb_dir, BLOCK_SIZE, val=True)
        vocab = 50257
        tokenizer = Gpt2Tokenizer()
        train_ids = val_ids = None
    elif args.train_file and args.val_file:
        tokenizer, train_ids, val_ids = load_byte_pair(args.train_file, args.val_file)
        vocab = tokenizer.vocab_size
        print("byte pair: train %d bytes, val %d bytes, vocab %d"
              % (len(train_ids), len(val_ids), vocab))
    elif args.byte_level:
        tokenizer, train_ids, val_ids = load_byte_dataset(
            args.data_path, args.train_bytes, args.val_offset, args.val_bytes)
        vocab = tokenizer.vocab_size
        print("byte-level data: train %d bytes, val %d bytes, vocab %d"
              % (len(train_ids), len(val_ids), vocab))
    else:
        tokenizer, train_ids, val_ids = load_dataset(args.data_path, block_size=BLOCK_SIZE)
        vocab = tokenizer.vocab_size
        if vocab != VOCAB_SIZE:
            raise SystemExit(
                "vocab_size is %d, expected %d; parameter alignment is invalid, stopping."
                % (vocab, VOCAB_SIZE)
            )

    overrides = {"vocab_size": vocab, "block_size": BLOCK_SIZE}
    if args.n is not None:
        overrides["n"] = args.n
    if args.m is not None:
        overrides["m"] = args.m
    if args.n_channel is not None:
        overrides["n_channel"] = args.n_channel
    if args.latent_mult is not None:
        overrides["latent_mult"] = args.latent_mult
    if args.d_attn is not None:
        overrides["d_attn"] = args.d_attn
    if args.latent_layers is not None:
        overrides["latent_layers"] = args.latent_layers
    if args.write_bias is not None:
        overrides["write_bias"] = args.write_bias
    if args.stride is not None:
        overrides["stride"] = args.stride
    if args.num_layers is not None:
        overrides["n_layer"] = args.num_layers
    if args.n_head is not None:
        overrides["n_head"] = args.n_head
    if args.mlp_hidden is not None:
        overrides["mlp_hidden"] = args.mlp_hidden
    if args.n_embd is not None:
        if args.model_type != "baseline":
            raise SystemExit("--n_embd only applies to --model_type baseline")
        overrides["n_embd"] = args.n_embd
    model, model_cfg = build_model(args.model_type, model_seed=args.seed, **overrides)
    model = model.to(device)
    if args.no_checkpoint and hasattr(model, "use_checkpoint"):
        model.use_checkpoint = False
    if args.compile:
        model = torch.compile(model)
    n_params = count_params(model)
    breakdown = (
        baseline_param_breakdown(model) if args.model_type == "baseline"
        else memory_param_breakdown(model)
    )
    tuned = {k for k in overrides if k != "vocab_size"}
    default_vocab = overrides.get("vocab_size", VOCAB_SIZE) == VOCAB_SIZE
    if not tuned and default_vocab:
        assert n_params == EXPECTED_PARAMS[args.model_type], (n_params, EXPECTED_PARAMS[args.model_type])
    else:
        print("EXPLORATORY CONFIG: parameter assertion skipped (params=%d, defaults expect %d)"
              % (n_params, EXPECTED_PARAMS[args.model_type]))

    train_cfg = {
        "model_type": args.model_type,
        "data_path": os.path.abspath(args.data_path),
        "block_size": BLOCK_SIZE,
        "effective_batch_size": EFFECTIVE_BATCH,
        "max_steps": args.max_steps,
        "optimizer": "AdamW",
        "learning_rate": 1e-3,
        "min_lr": 1e-4,
        "beta1": 0.9,
        "beta2": 0.99,
        "eps": 1e-8,
        "weight_decay": 0.1,
        "grad_clip": 1.0,
        "warmup_steps": 100,
        "lr_decay_steps": 2000,
        "dropout": 0.0,
        "eval_interval": args.eval_interval,
        "eval_iters": args.eval_iters,
        "log_interval": args.log_interval,
        "model_seed": args.seed,
        "data_seed": args.seed,
        "validation_seed": VALIDATION_SEED,
        "device": device,
        "amp": "fp16" if use_amp else "off",
    }

    out_dir = os.path.join("runs", args.run_name)
    os.makedirs(out_dir, exist_ok=True)
    model_cfg_dict = asdict(model_cfg)
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump({"model_config": model_cfg_dict, "train_config": train_cfg,
                   "n_params": n_params, "param_breakdown": breakdown}, f, indent=2)
    with open(os.path.join(out_dir, "tokenizer.json"), "w", encoding="utf-8") as f:
        json.dump(tokenizer.to_json(), f, ensure_ascii=False)

    print("device:", device, "| amp:", use_amp)
    print("model:", args.model_type, "| params:", n_params, "| breakdown:", breakdown)
    print("parameter gap vs BaselineGPT: %d (%.3f%%)"
          % (BASELINE_PARAMS - n_params, 100.0 * (BASELINE_PARAMS - n_params) / BASELINE_PARAMS))
    n_train = fineweb_train.n_tokens if fineweb_train is not None else len(train_ids)
    n_val = fineweb_val.n_tokens if fineweb_val is not None else len(val_ids)
    print("vocab:", vocab, "| train tokens:", n_train, "| val tokens:", n_val)
    print("config:", json.dumps(model_cfg_dict))

    lr_tensor = torch.tensor(args.lr, device=device) if args.cuda_graph else None
    optimizer = make_optimizer(
        model, lr_tensor if args.cuda_graph else 1e-3, 0.1, (0.9, 0.99), 1e-8,
        fused=args.fused_adam, capturable=args.cuda_graph,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and not args.cuda_graph)
    graph = None
    graph_loss = None
    if args.cuda_graph:
        x_static = torch.zeros(EFFECTIVE_BATCH, BLOCK_SIZE, dtype=torch.long, device=device)
        y_static = torch.zeros_like(x_static)

    train_gen = torch.Generator().manual_seed(args.seed)
    val_gen = torch.Generator().manual_seed(VALIDATION_SEED)
    val_starts = None
    if fineweb_val is None:
        val_starts = torch.stack([
            sample_starts(len(val_ids), BLOCK_SIZE, EFFECTIVE_BATCH, val_gen)
            for _ in range(args.eval_iters)
        ])

    metrics_path = os.path.join(out_dir, "metrics.jsonl")
    metrics_file = open(metrics_path, "w", encoding="utf-8")
    steplog_file = open(os.path.join(out_dir, "train_log.csv"), "w", encoding="utf-8")
    steplog_file.write("step,loss,lr,elapsed_s\n")
    best_val = float("inf")
    t_start = time.time()
    interval_losses = []
    tokens_seen = 0

    amp_dtype = torch.bfloat16 if args.cuda_graph else torch.float16

    def _step_impl(xb, yb):
        """One optimisation step on (xb, yb); returns the loss as a tensor."""
        optimizer.zero_grad(set_to_none=True)
        if args.model_type == "baseline":
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(xb)
                loss = F.cross_entropy(logits.float().reshape(-1, vocab), yb.reshape(-1))
            if args.cuda_graph:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            else:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            return loss.detach()
        total = None
        mb = max(1, args.micro_batch)
        for start in range(0, EFFECTIVE_BATCH, mb):
            end = min(start + mb, EFFECTIVE_BATCH)
            n = end - start
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(xb[start:end])
                loss_i = F.cross_entropy(logits.float().reshape(-1, vocab),
                                         yb[start:end].reshape(-1))
            scaled = loss_i * (n / EFFECTIVE_BATCH)
            if args.cuda_graph:
                scaled.backward()
            else:
                scaler.scale(scaled).backward()
            total = scaled.detach() if total is None else total + scaled.detach()
        if args.cuda_graph:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        else:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        return total

    for step in range(args.max_steps):
        lr = get_lr(step, args.lr, args.min_lr, args.warmup, args.max_steps)
        if args.cuda_graph:
            lr_tensor.fill_(lr)
        else:
            for group in optimizer.param_groups:
                group["lr"] = lr

        if fineweb_train is not None:
            x, y = fineweb_train.sample(train_gen, EFFECTIVE_BATCH)
        else:
            starts = sample_starts(len(train_ids), BLOCK_SIZE, EFFECTIVE_BATCH, train_gen)
            x, y = make_batch(train_ids, starts, BLOCK_SIZE)
        x, y = x.to(device), y.to(device)
        tokens_seen += x.numel()

        try:
            if args.cuda_graph:
                if graph is None:
                    x_static.copy_(x)
                    y_static.copy_(y)
                    for _ in range(3):
                        _step_impl(x_static, y_static)
                    torch.cuda.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        graph_loss = _step_impl(x_static, y_static)
                    torch.cuda.synchronize()
                    graph.replay()
                    torch.cuda.synchronize()
                else:
                    x_static.copy_(x)
                    y_static.copy_(y)
                    graph.replay()
                loss_value = float(graph_loss.item())
            else:
                loss_value = float(_step_impl(x, y).item())
        except torch.cuda.OutOfMemoryError:
            if device.startswith("cuda"):
                print("CUDA OOM at step %d | peak allocated %.0f MB | peak reserved %.0f MB"
                      % (step, torch.cuda.max_memory_allocated() / 2**20,
                         torch.cuda.max_memory_reserved() / 2**20))
            print("Refusing to silently change batch size, block size, m or layer count.")
            print("Lower the offending quantity manually and rerun.")
            raise

        interval_losses.append(loss_value)
        steplog_file.write("%d,%.6f,%.6e,%.1f\n" % (step, loss_value, lr, time.time() - t_start))
        steplog_file.flush()

        if args.log_interval and step % args.log_interval == 0:
            elapsed = time.time() - t_start
            print("step %4d | loss %.4f | lr %.2e | %.1fs | %.0f tok/s"
                  % (step, loss_value, lr, elapsed,
                     tokens_seen / max(elapsed, 1e-9)))

        if step % args.eval_interval == 0 or step == args.max_steps - 1:
            val_loss = evaluate(model, args.model_type, val_ids, val_starts, device,
                                use_amp, vocab, source=fineweb_val, gen=val_gen,
                                iters=args.eval_iters)
            train_loss = sum(interval_losses) / len(interval_losses)
            interval_losses = []
            peak_alloc = (torch.cuda.max_memory_allocated() / 2**20
                          if device.startswith("cuda") else 0.0)
            peak_res = (torch.cuda.max_memory_reserved() / 2**20
                        if device.startswith("cuda") else 0.0)
            rec = {
                "step": step,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_ppl": math.exp(min(val_loss, 50.0)),
                "lr": lr,
                "tokens_seen": tokens_seen,
                "elapsed_s": time.time() - t_start,
                "peak_alloc_mb": peak_alloc,
                "peak_reserved_mb": peak_res,
            }
            metrics_file.write(json.dumps(rec) + "\n")
            metrics_file.flush()
            print("EVAL step %4d | train %.4f | val %.4f | ppl %.2f | %.1fs"
                  % (step, train_loss, val_loss, rec["val_ppl"], rec["elapsed_s"]))
            if val_loss < best_val:
                best_val = val_loss
                save_checkpoint(os.path.join(out_dir, "best.pt"), model, optimizer,
                                args.model_type, model_cfg, train_cfg, step, best_val,
                                tokenizer)
                print("  saved best.pt (val %.4f)" % best_val)

    save_checkpoint(os.path.join(out_dir, "last.pt"), model, optimizer, args.model_type,
                    model_cfg, train_cfg, args.max_steps - 1, best_val, tokenizer)
    metrics_file.close()
    steplog_file.close()

    peak_alloc = torch.cuda.max_memory_allocated() / 2**20 if device.startswith("cuda") else 0.0
    peak_res = torch.cuda.max_memory_reserved() / 2**20 if device.startswith("cuda") else 0.0
    print("done in %.1fs | best val %.4f | peak alloc %.0f MB | peak reserved %.0f MB"
          % (time.time() - t_start, best_val, peak_alloc, peak_res))
    print("artifacts:", out_dir)


if __name__ == "__main__":
    main()
