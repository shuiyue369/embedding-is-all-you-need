# -*- coding: utf-8 -*-
"""Train / resume / check / batch-scan for the three MiniMind comparison models."""
from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import os
import random
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from data import PreparedData, load_tokenizer, verify
from model import (
    MODEL_TYPES,
    ModelConfig,
    build_model,
    check_model,
    count_params,
    mac_per_sequence,
    param_table,
)

DEFAULT_THRESHOLDS = [6.0, 5.5, 5.0, 4.8, 4.6, 4.4]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_torch_save(obj: Any, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_json(obj: Any, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def autocast_context(device: torch.device, dtype: Optional[torch.dtype]):
    if device.type == "cuda" and dtype is not None:
        return torch.autocast(device_type="cuda", dtype=dtype)
    return contextlib.nullcontext()


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def peak_mem_mb(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    return torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)


def make_grad_scaler(enabled: bool):
    if not enabled:
        return None
    return torch.amp.GradScaler("cuda", enabled=True)


class CosineScheduler:
    def __init__(self, max_steps: int, warmup_steps: int, base_lr: float, min_lr: float):
        self.max_steps = int(max_steps)
        self.warmup_steps = int(warmup_steps)
        self.base_lr = float(base_lr)
        self.min_lr = float(min_lr)

    def get_lr(self, step: int) -> float:
        """1-based optimizer step."""
        if self.warmup_steps > 0 and step <= self.warmup_steps:
            return self.base_lr * float(step) / float(self.warmup_steps)
        if self.max_steps <= self.warmup_steps:
            return self.min_lr
        progress = (step - self.warmup_steps) / float(max(1, self.max_steps - self.warmup_steps))
        progress = min(1.0, max(0.0, progress))
        return self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1.0 + math.cos(math.pi * progress))

    def state_dict(self) -> Dict[str, Any]:
        return {
            "max_steps": self.max_steps,
            "warmup_steps": self.warmup_steps,
            "base_lr": self.base_lr,
            "min_lr": self.min_lr,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.max_steps = int(state["max_steps"])
        self.warmup_steps = int(state["warmup_steps"])
        self.base_lr = float(state["base_lr"])
        self.min_lr = float(state["min_lr"])


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="MiniMind 200M-token comparison: baseline vs semantic conv pyramids",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model", choices=MODEL_TYPES, default="transformer_baseline")
    p.add_argument("--data_path", default="./dataset/pretrain_t2t.jsonl")
    p.add_argument("--tokenizer_path", default="./data/tokenizer.json")
    p.add_argument("--prepared_dir", default="./data/prepared")
    p.add_argument("--out_dir", default="./runs")
    p.add_argument("--run_name", default="")

    p.add_argument("--d_model", type=int, default=1024)
    p.add_argument("--num_layers", type=int, default=12)
    p.add_argument("--context_length", type=int, default=1024)
    p.add_argument("--head_dim", type=int, default=64)
    p.add_argument("--rope_theta", type=float, default=10000.0)

    p.add_argument("--target_train_tokens", type=int, default=200_000_000)
    p.add_argument("--effective_sequences", type=int, default=16)
    p.add_argument("--micro_batch_size", type=int, default=4)
    p.add_argument("--grad_accumulation", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min_lr", type=float, default=3e-5)
    p.add_argument("--warmup_steps", type=int, default=500)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16")

    p.add_argument("--eval_interval", type=int, default=500)
    p.add_argument("--eval_blocks", type=int, default=512)
    p.add_argument("--eval_batch_size", type=int, default=4)
    p.add_argument("--save_interval", type=int, default=1000)
    p.add_argument("--log_interval", type=int, default=20)
    p.add_argument("--gen_tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--prompt", default="人工智能的未来是")

    p.add_argument("--smoke", action="store_true")
    p.add_argument("--smoke_steps", type=int, default=20)
    p.add_argument("--check", action="store_true")
    p.add_argument("--check_all", action="store_true")
    p.add_argument("--resume", default="")
    p.add_argument("--skip_hash", action="store_true")
    p.add_argument("--skip_checks", action="store_true")
    p.add_argument("--activation_checkpoint", action="store_true")
    p.add_argument("--no_fused_adamw", action="store_true")
    p.add_argument("--batch_scan", default="", help="comma separated micro batch sizes, e.g. 4,8,16")
    p.add_argument("--grad_check", action="store_true", help="3 training steps then verify conv/expand grads are nonzero")
    p.add_argument("--scan_steps", type=int, default=10)
    p.add_argument("--thresholds", default=",".join(str(x) for x in DEFAULT_THRESHOLDS))
    return p


def parse_thresholds(s: str) -> List[float]:
    return [float(x) for x in s.split(",") if x.strip()]


def budget_from_args(args: argparse.Namespace) -> Tuple[int, int, int, int]:
    tokens_per_step = args.effective_sequences * args.context_length
    if args.smoke:
        max_steps = int(args.smoke_steps)
        actual = max_steps * tokens_per_step
        return max_steps, actual, 0, tokens_per_step
    max_steps = int(args.target_train_tokens) // tokens_per_step
    actual = max_steps * tokens_per_step
    remainder = int(args.target_train_tokens) - actual
    if max_steps < 1:
        raise SystemExit("target_train_tokens is smaller than one optimizer step")
    return max_steps, actual, remainder, tokens_per_step


def validate_microbatch(args: argparse.Namespace) -> int:
    if args.micro_batch_size < 1 or args.effective_sequences % args.micro_batch_size != 0:
        raise SystemExit("effective_sequences must be divisible by micro_batch_size")
    expected_grad = args.effective_sequences // args.micro_batch_size
    if args.grad_accumulation != expected_grad:
        raise SystemExit(
            f"micro_batch_size={args.micro_batch_size} requires grad_accumulation={expected_grad}; "
            f"got {args.grad_accumulation}. This keeps exactly {args.effective_sequences} sequences/step."
        )
    return expected_grad


def layers_for_model(model_type: str, default_layers: int) -> int:
    if model_type == "semantic_conv_d8_deep24":
        return 24
    if model_type == "semantic_conv_d8_iso_param":
        return 12
    if model_type == "semantic_conv_d8_gradual8":
        return 8
    if model_type in ("conv_compress_transformer", "mlp_compress_transformer"):
        return 8
    if model_type == "conv_compress_transformer12":
        return 12
    if model_type in ("semantic_conv_d8_multichannel", "semantic_conv_d8_multichannel_minimal",
                      "conv_compression_transformer"):
        return 12
    return int(default_layers)


def build_model_cfg(args: argparse.Namespace, vocab_size: int) -> ModelConfig:
    return ModelConfig(
        model_type=args.model,
        vocab_size=vocab_size,
        d_model=args.d_model,
        num_layers=layers_for_model(args.model, args.num_layers),
        context_length=args.context_length,
        head_dim=args.head_dim,
        rope_theta=args.rope_theta,
        conv_kernel_size=3,
    )


def print_model_table(model, mcfg: ModelConfig, mac: Dict) -> None:
    print("=" * 106, flush=True)
    print(f"model={mcfg.model_type}  d_model={mcfg.d_model}  layers={mcfg.num_layers}  "
          f"context={mcfg.context_length}  vocab={mcfg.vocab_size}  "
          f"b={mcfg.bottleneck}", flush=True)
    print("-" * 106, flush=True)
    print(f"{'layer':>5} {'d':>5} {'m':>3} {'C_conv':>7} {'D_l':>6} {'d_out':>6} "
          f"{'heads':>6} {'ffn':>6} {'params':>13} {'MACs/seq':>15}", flush=True)
    for row, macrow in zip(param_table(model, mcfg), mac["blocks"]):
        print(f"{row['layer']:>5} {row['d_in']:>5} {row['m']:>3} {row['conv_channels']:>7} "
              f"{row['d_conv']:>6} {row['d_out']:>6} {row['heads']:>6} "
              f"{row['ffn_hidden']:>6} {row['params']:>13,} {macrow['total']:>15,}", flush=True)
    emb = count_params(model.tok_emb) + count_params(model.norm_f)
    head = int(model.out_weight.numel())
    total = count_params(model)
    print("-" * 106, flush=True)
    print(f"embedding+finalnorm: {emb:,}   readout({model.out_weight.shape[1]}): {head:,}   "
          f"total: {total:,}", flush=True)
    print(f"forward MAC/sequence: {mac['total_per_sequence']:,}  "
          f"({mac['per_token']:,}/token)  readout MAC: {mac['readout']:,}", flush=True)
    print("=" * 106, flush=True)


def make_optimizer(model, args, device):
    decay, nodecay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() >= 2:
            decay.append(p)
        else:
            nodecay.append(p)
    kwargs = dict(lr=args.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=args.weight_decay)
    opt = None
    if device.type == "cuda" and not args.no_fused_adamw:
        try:
            opt = torch.optim.AdamW(
                [{"params": decay, "weight_decay": args.weight_decay},
                 {"params": nodecay, "weight_decay": 0.0}],
                lr=args.lr, betas=(0.9, 0.95), eps=1e-8, fused=True,
            )
            print("[optim] fused AdamW enabled", flush=True)
        except (TypeError, RuntimeError) as exc:
            print(f"[optim] fused AdamW unavailable ({exc}); using standard AdamW", flush=True)
    if opt is None:
        opt = torch.optim.AdamW(
            [{"params": decay, "weight_decay": args.weight_decay},
             {"params": nodecay, "weight_decay": 0.0}],
            lr=args.lr, betas=(0.9, 0.95), eps=1e-8,
        )
    return opt


def optimizer_to(opt, device: torch.device) -> None:
    for state in opt.state.values():
        for k, v in state.items():
            if torch.is_tensor(v):
                state[k] = v.to(device)


def evaluate(model, batches, device, amp_dtype) -> float:
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for x, y in batches:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with autocast_context(device, amp_dtype):
                _, loss = model(x, y)
            n = y.numel()
            total_loss += float(loss.detach()) * n
            total_tokens += n
    if was_training:
        model.train()
    return total_loss / max(1, total_tokens)


def train_step(model, data: PreparedData, step: int, args, device, amp_dtype, optimizer, scaler,
               pure_seconds: float) -> Tuple[float, float, float, int]:
    micro_batches = data.train_micro_batches(
        step - 1, sequences=args.effective_sequences, micro_batch_size=args.micro_batch_size
    )
    optimizer.zero_grad(set_to_none=True)
    sync(device)
    t0 = time.perf_counter()
    loss_sum = 0.0
    for x, y in micro_batches:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with autocast_context(device, amp_dtype):
            _, loss = model(x, y)
        loss_sum += float(loss.detach())
        scaled = loss / args.grad_accumulation
        if scaler is not None:
            scaler.scale(scaled).backward()
        else:
            scaled.backward()
    if scaler is not None:
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
    else:
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
    sync(device)
    dt = time.perf_counter() - t0
    return loss_sum / args.grad_accumulation, float(grad_norm), pure_seconds + dt, len(micro_batches)


@torch.no_grad()
def generate_sample(model, tokenizer, prompt: str, max_new_tokens: int, context_length: int,
                    device: torch.device, amp_dtype, temperature: float, top_k: int, seed: int) -> str:
    model.eval()
    ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    if not ids:
        ids = [0]
    idx = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
    gen = torch.Generator(device=device.type)
    gen.manual_seed(seed)
    eos = tokenizer.token_to_id("<|endoftext|>")
    for _ in range(max_new_tokens):
        cond = idx[:, -context_length:]
        with autocast_context(device, amp_dtype):
            logits, _ = model(cond)
        logits = logits[:, -1, :].float() / max(temperature, 1e-5)
        if top_k and top_k < logits.shape[-1]:
            kth = torch.topk(logits, top_k, dim=-1).values[:, -1:]
            logits = logits.masked_fill(logits < kth, float("-inf"))
        probs = F.softmax(logits, dim=-1)
        nxt = torch.multinomial(probs, num_samples=1, generator=gen)
        idx = torch.cat([idx, nxt], dim=1)
        if eos is not None and int(nxt.item()) == int(eos):
            break
    return tokenizer.decode(idx[0].tolist(), skip_special_tokens=False)


def thresholds_from_metrics(metrics: List[Dict], thresholds: List[float], mac_per_seq: int,
                            context_length: int) -> List[Dict[str, Any]]:
    out = []
    eval_rows = [r for r in metrics if r.get("val_loss") is not None]
    for thr in thresholds:
        hit = next((r for r in eval_rows if r["val_loss"] <= thr), None)
        if hit is None:
            out.append({"threshold": thr, "reached": False})
        else:
            tokens = int(hit["tokens_seen"])
            out.append({
                "threshold": thr,
                "reached": True,
                "step": int(hit["step"]),
                "tokens": tokens,
                "mac": (tokens // max(1, context_length)) * mac_per_seq,
                "pure_train_sec": float(hit["pure_train_sec"]),
                "e2e_sec": float(hit["e2e_sec"]),
            })
    return out


def save_checkpoint(path: Path, model, optimizer, scaler, scheduler, args, mcfg, step, tokens_seen,
                    best_val, best_step, pure_seconds, e2e_seconds, peak_mem, config) -> None:
    ckpt = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scaler_state": scaler.state_dict() if scaler is not None else None,
        "scheduler_state": scheduler.state_dict(),
        "model_config": asdict(mcfg),
        "config": config,
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "next_block": int(step * args.effective_sequences),
        "best_val": float(best_val),
        "val_loss": float(best_val),
        "best_step": int(best_step),
        "pure_train_sec": float(pure_seconds),
        "e2e_sec": float(e2e_seconds),
        "peak_mem_mb": float(peak_mem),
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
        "micro_batch_size": int(args.micro_batch_size),
        "grad_accumulation": int(args.grad_accumulation),
        "activation_checkpoint": bool(args.activation_checkpoint),
    }
    atomic_torch_save(ckpt, path)


def load_metrics_until(path: Path, step: int) -> List[Dict]:
    if not path.is_file():
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if int(row.get("step", -1)) <= step:
                rows.append(row)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    return rows


def run_check(args: argparse.Namespace, device: torch.device) -> None:
    meta = verify(args.prepared_dir, full_hash=not args.skip_hash)
    models = MODEL_TYPES if args.check_all else (args.model,)
    for mt in models:
        cfg = ModelConfig(model_type=mt, vocab_size=int(meta["vocab_size"]),
                          d_model=args.d_model, num_layers=layers_for_model(mt, args.num_layers),
                          context_length=args.context_length, head_dim=args.head_dim,
                          rope_theta=args.rope_theta)
        print(f"\n[check] {mt} params={count_params(build_model(cfg)):,}", flush=True)
        check_model(cfg, device)
        mac = mac_per_sequence(cfg)
        print(f"[check] {mt} MAC/seq={mac['total_per_sequence']:,}", flush=True)
    print("\n[check] ALL PASSED", flush=True)


def batch_scan(args: argparse.Namespace, device: torch.device, mcfg: ModelConfig,
               data: PreparedData, out_dir: Path) -> None:
    sizes = [int(x) for x in args.batch_scan.split(",") if x.strip()]
    print(f"[scan] micro sizes {sizes}, effective sequences={args.effective_sequences}, "
          f"steps per size={args.scan_steps}", flush=True)
    results = []
    for micro in sizes:
        if args.effective_sequences % micro != 0:
            print(f"[scan] skip micro={micro}: does not divide {args.effective_sequences}", flush=True)
            continue
        grad = args.effective_sequences // micro
        args.micro_batch_size = micro
        args.grad_accumulation = grad
        model = build_model(mcfg, activation_checkpoint=args.activation_checkpoint).to(device)
        opt = make_optimizer(model, args, device)
        scaler = make_grad_scaler(device.type == "cuda" and args.dtype == "fp16")
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        model.train()
        try:
            # warmup
            for step in range(1, 3):
                train_step(model, data, step, args, device,
                           torch.bfloat16 if args.dtype == "bf16" else torch.float16,
                           opt, scaler, 0.0)
            sync(device)
            t0 = time.perf_counter()
            for step in range(3, 3 + args.scan_steps):
                train_step(model, data, step, args, device,
                           torch.bfloat16 if args.dtype == "bf16" else torch.float16,
                           opt, scaler, 0.0)
            sync(device)
            dt = time.perf_counter() - t0
            tokens = args.scan_steps * args.effective_sequences * args.context_length
            mem = peak_mem_mb(device)
            tps = tokens / dt
            results.append({"micro_batch_size": micro, "grad_accumulation": grad,
                            "tokens_per_sec": tps, "peak_mem_mb": mem, "ok": True})
            print(f"[scan] micro={micro:2d} grad={grad:2d}  {tps:,.0f} tok/s  peak {mem:,.0f} MB", flush=True)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            results.append({"micro_batch_size": micro, "grad_accumulation": grad,
                            "ok": False, "error": "OOM"})
            print(f"[scan] micro={micro:2d} grad={grad:2d}  OOM", flush=True)
        del model, opt, scaler
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    atomic_json({"model": mcfg.model_type, "results": results, "scan_steps": args.scan_steps},
                out_dir / "batch_scan.json")
    print(f"[scan] wrote {out_dir / 'batch_scan.json'}", flush=True)


def run_grad_check(args: argparse.Namespace, device: torch.device, mcfg: ModelConfig,
                   data: PreparedData) -> None:
    model = build_model(mcfg, activation_checkpoint=False).to(device)
    opt = make_optimizer(model, args, device)
    amp = torch.bfloat16 if (device.type == "cuda" and args.dtype == "bf16") else None
    model.train()
    for step in range(1, 4):
        x, y = data.train_micro_batches(step - 1, sequences=16, micro_batch_size=4)[0]
        x, y = x.to(device), y.to(device)
        opt.zero_grad(set_to_none=True)
        with autocast_context(device, amp):
            _, loss = model(x, y)
        loss.backward()
        opt.step()
    # Fresh backward for the actual gradient check.
    x, y = data.train_micro_batches(3, sequences=16, micro_batch_size=4)[0]
    x, y = x.to(device), y.to(device)
    model.zero_grad(set_to_none=True)
    with autocast_context(device, amp):
        _, loss = model(x, y)
    loss.backward()
    print(f"[grad-check] loss={float(loss.detach()):.4f}", flush=True)
    bad = []
    for i, block in enumerate(model.blocks):
        def norm(p):
            return 0.0 if p.grad is None else float(p.grad.detach().float().pow(2).sum().sqrt())
        if hasattr(block, "vconv"):
            conv_weight = block.vconv.conv.weight
        elif hasattr(block, "conv"):
            conv_weight = block.conv.weight
        elif hasattr(block, "dwconv"):
            conv_weight = block.dwconv.weight
        else:
            conv_weight = block.shrink.weight
        cg = norm(conv_weight)
        has_expand = hasattr(block, "expand")
        eg = norm(block.expand.weight) if has_expand else None
        eg_text = f"{eg:.6f}" if eg is not None else "N/A"
        m_text = getattr(block, "m", getattr(block, "heads", 1))
        print(f"[grad-check] layer {i:2d} m={m_text} conv_grad={cg:.6f} expand_grad={eg_text}", flush=True)
        ok_grad = cg > 0.0 and math.isfinite(cg)
        if eg is not None:
            ok_grad = ok_grad and eg > 0.0 and math.isfinite(eg)
        if not ok_grad:
            bad.append(i)
    if bad:
        raise AssertionError(f"zero/non-finite conv (or expand) gradients at layers {bad}")
    print(f"[grad-check] PASS: all {len(model.blocks)} conv kernels and expand matrices have nonzero grads", flush=True)
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    validate_microbatch(args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    amp_dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16

    if args.check or args.check_all:
        run_check(args, device)
        return

    data = PreparedData(args.prepared_dir, args.context_length, verify_hashes=not args.skip_hash)
    mcfg = build_model_cfg(args, data.vocab_size)

    if args.grad_check:
        run_grad_check(args, device, mcfg, data)
        return

    if args.batch_scan:
        scan_dir = Path(args.out_dir) / f"batch_scan_{args.model}"
        scan_dir.mkdir(parents=True, exist_ok=True)
        batch_scan(args, device, mcfg, data, scan_dir)
        return

    max_steps, actual_tokens, remainder, tokens_per_step = budget_from_args(args)
    if max_steps * args.effective_sequences > data.meta["train_blocks"]:
        raise SystemExit(
            f"budget needs {max_steps * args.effective_sequences:,} blocks, "
            f"only {data.meta['train_blocks']:,} exist"
        )

    resume_ckpt = None
    if args.resume:
        resume_path = Path(args.resume)
        if resume_path.is_dir():
            resume_path = resume_path / "resume.pt"
        if not resume_path.is_file():
            raise SystemExit(f"resume checkpoint not found: {resume_path}")
        resume_ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        run_dir = resume_path.resolve().parent
        run_name = resume_ckpt["config"]["run_name"]
        max_steps = int(resume_ckpt["config"]["train_config"]["max_steps"])
        if args.smoke and args.smoke_steps > max_steps:
            max_steps = int(args.smoke_steps)
        actual_tokens = max_steps * tokens_per_step
        if resume_ckpt["config"]["data_checksums"] != data.checksums:
            raise SystemExit("data checksums differ from the checkpoint; refusing to resume")
        if resume_ckpt["model_config"]["model_type"] != mcfg.model_type:
            raise SystemExit("model_type differs from checkpoint")
        print(f"[resume] {resume_path} step={resume_ckpt['step']} tokens={resume_ckpt['tokens_seen']:,}", flush=True)
    else:
        run_name = args.run_name or (f"smoke_{args.model}" if args.smoke else args.model)
        run_dir = Path(args.out_dir) / run_name
        if run_dir.exists() and any(run_dir.iterdir()):
            raise SystemExit(f"run dir exists: {run_dir}; use a new --run_name or --resume")
        run_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_checks:
        print("[check] pre-training correctness checks ...", flush=True)
        check_model(mcfg, device)

    model = build_model(mcfg, activation_checkpoint=args.activation_checkpoint).to(device)
    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt["model_state"])
    model.train()
    mac = mac_per_sequence(mcfg)
    print_model_table(model, mcfg, mac)
    print(f"[budget] target={args.target_train_tokens:,} max_steps={max_steps:,} "
          f"tokens/step={tokens_per_step:,} actual={actual_tokens:,} remainder={remainder:,}", flush=True)
    print(f"[budget] forward MAC/step={mac['total_per_sequence'] * args.effective_sequences:,} "
          f"total={mac['total_per_sequence'] * (actual_tokens // args.context_length):,}", flush=True)

    opt = make_optimizer(model, args, device)
    scheduler = CosineScheduler(max_steps, args.warmup_steps, args.lr, args.min_lr)
    scaler = make_grad_scaler(device.type == "cuda" and args.dtype == "fp16")

    config = {
        "run_name": run_name,
        "model_config": asdict(mcfg),
        "train_config": {
            "data_path": args.data_path,
            "tokenizer_path": args.tokenizer_path,
            "prepared_dir": args.prepared_dir,
            "out_dir": args.out_dir,
            "target_train_tokens": actual_tokens if args.smoke else args.target_train_tokens,
            "actual_train_tokens": actual_tokens,
            "remainder_tokens": remainder,
            "max_steps": max_steps,
            "tokens_per_step": tokens_per_step,
            "effective_sequences": args.effective_sequences,
            "micro_batch_size": args.micro_batch_size,
            "grad_accumulation": args.grad_accumulation,
            "context_length": args.context_length,
            "lr": args.lr,
            "min_lr": args.min_lr,
            "warmup_steps": args.warmup_steps,
            "weight_decay": args.weight_decay,
            "grad_clip": args.grad_clip,
            "seed": args.seed,
            "dtype": args.dtype,
            "eval_interval": args.eval_interval,
            "eval_blocks": args.eval_blocks,
            "eval_batch_size": args.eval_batch_size,
            "save_interval": args.save_interval,
            "smoke": args.smoke,
            "activation_checkpoint": args.activation_checkpoint,
        },
        "data_checksums": data.checksums,
        "data_meta": data.meta,
        "torch_version": torch.__version__,
        "cuda": torch.version.cuda,
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    config_path = run_dir / "config.json"
    if resume_ckpt is None:
        atomic_json(config, config_path)
        metrics_rows: List[Dict] = []
        step = 0
        tokens_seen = 0
        best_val = float("inf")
        best_step = 0
        pure_seconds = 0.0
        e2e_seconds = 0.0
        peak_mem = 0.0
        metrics_path = run_dir / "metrics.jsonl"
        metrics_path.write_text("", encoding="utf-8")
    else:
        config = resume_ckpt["config"]
        step = int(resume_ckpt["step"])
        tokens_seen = int(resume_ckpt["tokens_seen"])
        best_val = float(resume_ckpt["best_val"])
        best_step = int(resume_ckpt["best_step"])
        pure_seconds = float(resume_ckpt["pure_train_sec"])
        e2e_seconds = float(resume_ckpt["e2e_sec"])
        peak_mem = float(resume_ckpt["peak_mem_mb"])
        metrics_path = run_dir / "metrics.jsonl"
        metrics_rows = load_metrics_until(metrics_path, step)
        opt.load_state_dict(resume_ckpt["optimizer_state"])
        optimizer_to(opt, device)
        scheduler.load_state_dict(resume_ckpt["scheduler_state"])
        if scaler is not None and resume_ckpt.get("scaler_state") is not None:
            scaler.load_state_dict(resume_ckpt["scaler_state"])
        random.setstate(resume_ckpt["rng"]["python"])
        np.random.set_state(resume_ckpt["rng"]["numpy"])
        torch.set_rng_state(resume_ckpt["rng"]["torch"])
        if device.type == "cuda" and resume_ckpt["rng"].get("cuda"):
            torch.cuda.set_rng_state_all(resume_ckpt["rng"]["cuda"])
        print(f"[resume] restored step={step} tokens={tokens_seen:,} best_val={best_val:.4f} "
              f"metrics_rows={len(metrics_rows)}", flush=True)

    peak = peak_mem
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    metrics_f = open(metrics_path, "a", encoding="utf-8")
    val_batches = data.val_batches(args.eval_blocks, args.eval_batch_size)
    session_start = time.perf_counter()

    def log_row(row: Dict) -> None:
        metrics_rows.append(row)
        metrics_f.write(json.dumps(row, ensure_ascii=False) + "\n")
        metrics_f.flush()

    if step == 0:
        val0 = evaluate(model, val_batches, device, amp_dtype)
        e2e_now = e2e_seconds + (time.perf_counter() - session_start)
        row = {
            "step": 0, "tokens_seen": 0, "train_loss": None, "val_loss": val0,
            "val_ppl": math.exp(val0) if val0 < 50 else float("inf"),
            "lr": 0.0, "grad_norm": None, "pure_train_sec": 0.0, "e2e_sec": e2e_now,
            "pure_tokens_per_sec": None, "e2e_tokens_per_sec": None,
            "peak_mem_mb": peak_mem_mb(device), "micro_batches": 0,
            "micro_batch_size": args.micro_batch_size, "grad_accumulation": args.grad_accumulation,
        }
        log_row(row)
        best_val, best_step = val0, 0
        save_checkpoint(run_dir / "best.pt", model, opt, scaler, scheduler, args, mcfg, 0, 0,
                        best_val, best_step, 0.0, e2e_now, peak_mem_mb(device), config)
        print(f"step     0 | val {val0:.4f} | ppl {math.exp(val0):.2f}", flush=True)

    save_interval = min(args.save_interval, max_steps) if args.smoke else args.save_interval
    for step in range(step + 1, max_steps + 1):
        lr = scheduler.get_lr(step)
        for group in opt.param_groups:
            group["lr"] = lr
        train_loss, grad_norm, pure_seconds, n_micro = train_step(
            model, data, step, args, device, amp_dtype, opt, scaler, pure_seconds
        )
        tokens_seen = step * tokens_per_step
        peak = max(peak_mem, peak_mem_mb(device))
        val_loss = None
        val_ppl = None
        if step % args.eval_interval == 0 or step == max_steps:
            val_loss = evaluate(model, val_batches, device, amp_dtype)
            val_ppl = math.exp(val_loss) if val_loss < 50 else float("inf")
            if val_loss < best_val - 1e-9:
                best_val, best_step = val_loss, step
                save_checkpoint(run_dir / "best.pt", model, opt, scaler, scheduler, args, mcfg, step,
                                tokens_seen, best_val, best_step, pure_seconds,
                                e2e_seconds + (time.perf_counter() - session_start), peak, config)
                print(f"[best] step {step} val {best_val:.4f}", flush=True)
        e2e_now = e2e_seconds + (time.perf_counter() - session_start)
        row = {
            "step": step, "tokens_seen": tokens_seen, "train_loss": train_loss,
            "val_loss": val_loss, "val_ppl": val_ppl, "lr": lr, "grad_norm": grad_norm,
            "pure_train_sec": pure_seconds, "e2e_sec": e2e_now,
            "pure_tokens_per_sec": tokens_seen / max(1e-9, pure_seconds),
            "e2e_tokens_per_sec": tokens_seen / max(1e-9, e2e_now),
            "peak_mem_mb": peak, "micro_batches": n_micro,
            "micro_batch_size": args.micro_batch_size, "grad_accumulation": args.grad_accumulation,
        }
        log_row(row)
        if step % args.log_interval == 0 or val_loss is not None:
            vt = f"{val_loss:.4f}" if val_loss is not None else "  -   "
            print(f"step {step:5d} | train {train_loss:.4f} | val {vt} | lr {lr:.2e} | "
                  f"{row['pure_tokens_per_sec']:,.0f} tok/s | pure {pure_seconds:7.1f}s | "
                  f"e2e {e2e_now:7.1f}s | mem {peak:,.0f}MB", flush=True)
        if step % save_interval == 0 or step == max_steps:
            save_checkpoint(run_dir / "resume.pt", model, opt, scaler, scheduler, args, mcfg, step,
                            tokens_seen, best_val, best_step, pure_seconds, e2e_now, peak, config)
            print(f"[resume] saved step {step}", flush=True)

    final_val = evaluate(model, val_batches, device, amp_dtype)
    e2e_final = e2e_seconds + (time.perf_counter() - session_start)
    save_checkpoint(run_dir / "final.pt", model, opt, scaler, scheduler, args, mcfg, max_steps,
                    tokens_seen, best_val, best_step, pure_seconds, e2e_final, peak, config)
    save_checkpoint(run_dir / "resume.pt", model, opt, scaler, scheduler, args, mcfg, max_steps,
                    tokens_seen, best_val, best_step, pure_seconds, e2e_final, peak, config)
    metrics_f.close()

    # Generate from the best checkpoint, same prompt for all models.
    best_ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state"])
    tok, _ = load_tokenizer(args.tokenizer_path)
    sample = generate_sample(model, tok, args.prompt, args.gen_tokens, args.context_length,
                             device, amp_dtype, args.temperature, args.top_k, args.seed + 7)
    best_val_for_sample = float(best_ckpt.get("val_loss", best_ckpt.get("best_val", float("nan"))))
    (run_dir / "samples.txt").write_text(
        f"prompt: {args.prompt!r}\nmodel: {mcfg.model_type}\n"
        f"best_step: {best_ckpt['step']} best_val: {best_val_for_sample:.6f}\n"
        f"temperature: {args.temperature} top_k: {args.top_k} max_new_tokens: {args.gen_tokens}\n"
        f"{'-'*70}\n{sample}\n",
        encoding="utf-8",
    )

    mac_total = (tokens_seen // args.context_length) * mac["total_per_sequence"]
    summary = {
        "run": run_name,
        "model": mcfg.model_type,
        "params_total": count_params(model),
        "params_table": param_table(model, mcfg),
        "mac_per_sequence": mac["total_per_sequence"],
        "mac_per_token": mac["per_token"],
        "mac_per_step": mac["total_per_sequence"] * args.effective_sequences,
        "mac_total_forward": mac_total,
        "mac_total_forward_3x_estimate": 3 * mac_total,
        "best_val_loss": best_val,
        "best_step": best_step,
        "final_val_loss": final_val,
        "final_val_ppl": math.exp(final_val) if final_val < 50 else float("inf"),
        "tokens_seen": tokens_seen,
        "steps": max_steps,
        "max_steps": max_steps,
        "target_train_tokens": actual_tokens if args.smoke else args.target_train_tokens,
        "actual_train_tokens": actual_tokens,
        "remainder_tokens": remainder,
        "pure_train_sec": pure_seconds,
        "e2e_sec": e2e_final,
        "pure_tokens_per_sec": tokens_seen / max(1e-9, pure_seconds),
        "e2e_tokens_per_sec": tokens_seen / max(1e-9, e2e_final),
        "peak_mem_mb": peak,
        "micro_batch_size": args.micro_batch_size,
        "grad_accumulation": args.grad_accumulation,
        "activation_checkpoint": bool(args.activation_checkpoint),
        "data_checksums": data.checksums,
        "vocab_size": data.vocab_size,
        "thresholds": thresholds_from_metrics(metrics_rows, parse_thresholds(args.thresholds),
                                               mac["total_per_sequence"], args.context_length),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    atomic_json(summary, run_dir / "run_summary.json")
    print(f"[done] {run_name} best={best_val:.4f}@{best_step} final={final_val:.4f} "
          f"pure={pure_seconds:.1f}s e2e={e2e_final:.1f}s peak={peak:.0f}MB", flush=True)
    print(f"[sample]\n{sample[:500]}", flush=True)


if __name__ == "__main__":
    main()
