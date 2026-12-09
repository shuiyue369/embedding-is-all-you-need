# -*- coding: utf-8 -*-
"""Train a char-level nanoGPT on Tiny Shakespeare (single GPU, ~4 GB).

Usage (from this directory):
  python train.py --config configs/base_4l128.py
  python train.py --config configs/base_4l128.py --max-iters 30 --eval-interval 30   # smoke
  python train.py --config configs/std_12l256.py --bench 30                          # speed probe
"""

import argparse
import json
import math
import os
import pickle
import runpy
import time
from dataclasses import dataclass, fields, asdict

import numpy as np
import torch

# the embedded python310 build has a static sys.path; make local imports work
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model import GPT, GPTConfig

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA = os.path.join(BASE_DIR, "..", "matrix_param_study", "data", "tinyshakespeare")


@dataclass
class Config:
    # data / io
    data_dir: str = DEFAULT_DATA
    out_dir: str = os.path.join(BASE_DIR, "runs", "default")
    # model
    n_layer: int = 12
    n_head: int = 8
    n_embd: int = 256
    block_size: int = 256
    dropout: float = 0.0
    bias: bool = False
    tie_weights: bool = True
    attn_layers: int = -1
    mlp_only_mult: int = 4
    mlp_only_depth: int = 1
    # 4.1 self-observation
    self_obs: str = "none"
    so_hidden: int = 16
    so_dist_scale: float = 2.0
    so_alpha_bound: float = 1.0
    so_local_w: int = 8
    so_stats_bf16: bool = False
    so_detach_stats: bool = False
    # optimisation
    batch_size: int = 64
    grad_accum: int = 4
    max_iters: int = 3000
    stop_at: int = 0             # >0: stop early but keep the max_iters LR schedule
    eval_interval: int = 250
    eval_iters: int = 100
    log_interval: int = 25
    lr: float = 1e-3
    min_lr: float = 1e-4
    warmup_iters: int = 100
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.99
    grad_clip: float = 1.0
    seed: int = 1337
    device: str = "auto"
    dtype: str = "bf16"          # bf16 | fp32
    compile: bool = False
    bench: int = 0               # >0: run this many iters as a speed probe, then exit
    resume: bool = False


def _abs(p):
    return p if os.path.isabs(p) else os.path.join(BASE_DIR, p)


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default=None)
    defaults = Config()
    for f in fields(Config):
        default = getattr(defaults, f.name)
        flag = "--" + f.name.replace("_", "-")
        if isinstance(default, bool):
            p.add_argument(flag, action=argparse.BooleanOptionalAction, default=None)
        else:
            p.add_argument(flag, type=type(default), default=None)
    return p


def load_config(args):
    cfg = Config()
    if args.config:
        ns = runpy.run_path(args.config)
        overrides = dict(ns["CONFIG"])
        for k, v in overrides.items():
            if k not in {f.name for f in fields(Config)}:
                raise ValueError("unknown config key: %s" % k)
            setattr(cfg, k, v)
    for f in fields(Config):
        v = getattr(args, f.name)
        if v is not None:
            setattr(cfg, f.name, v)
    return cfg


def pick_device(name):
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def get_lr(it, cfg):
    if it < cfg.warmup_iters:
        return cfg.lr * (it + 1) / max(1, cfg.warmup_iters)
    if it >= cfg.max_iters:
        return cfg.min_lr
    ratio = (it - cfg.warmup_iters) / max(1, cfg.max_iters - cfg.warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return cfg.min_lr + coeff * (cfg.lr - cfg.min_lr)


def main():
    args = build_parser().parse_args()
    cfg = load_config(args)
    cfg.data_dir = _abs(cfg.data_dir)
    cfg.out_dir = _abs(cfg.out_dir)
    os.makedirs(cfg.out_dir, exist_ok=True)

    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    device = pick_device(cfg.device)
    print("device:", device)
    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        print("gpu: %s | mem %.1f GB" % (torch.cuda.get_device_name(0), props.total_memory / 2**30))
    print("dtype:", cfg.dtype, "| compile:", cfg.compile)

    with open(os.path.join(cfg.data_dir, "meta.pkl"), "rb") as f:
        meta = pickle.load(f)
    vocab_size = int(meta["vocab_size"])
    train_data = np.memmap(os.path.join(cfg.data_dir, "train.bin"), dtype=np.uint16, mode="r")
    val_data = np.memmap(os.path.join(cfg.data_dir, "val.bin"), dtype=np.uint16, mode="r")
    print("data: train %d, val %d, vocab %d" % (len(train_data), len(val_data), vocab_size))

    def get_batch(split):
        data = train_data if split == "train" else val_data
        ix = torch.randint(len(data) - cfg.block_size, (cfg.batch_size,))
        x = torch.stack([torch.from_numpy(data[i:i + cfg.block_size].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + cfg.block_size].astype(np.int64)) for i in ix])
        if device == "cuda":
            return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
        return x.to(device), y.to(device)

    gcfg = GPTConfig(
        block_size=cfg.block_size, vocab_size=vocab_size,
        n_layer=cfg.n_layer, n_head=cfg.n_head, n_embd=cfg.n_embd,
        dropout=cfg.dropout, bias=cfg.bias, tie_weights=cfg.tie_weights,
        attn_layers=cfg.attn_layers,
        mlp_only_mult=cfg.mlp_only_mult,
        mlp_only_depth=cfg.mlp_only_depth,
        self_obs=cfg.self_obs,
        so_hidden=cfg.so_hidden,
        so_dist_scale=cfg.so_dist_scale,
        so_alpha_bound=cfg.so_alpha_bound,
        so_local_w=cfg.so_local_w,
        so_stats_bf16=cfg.so_stats_bf16,
        so_detach_stats=cfg.so_detach_stats,
    )
    model = GPT(gcfg).to(device)
    n_params = model.num_parameters()
    print("model: layers %d | attn layers %d | mlp layers %d (mlp-only %d, hidden %dx x %d)" % (
        cfg.n_layer, gcfg.n_attn_layers, gcfg.n_mlp_layers, gcfg.n_mlp_only_layers,
        cfg.mlp_only_mult, cfg.mlp_only_depth))
    print("params: {:,d} ({:.2f}M) | breakdown {}".format(n_params, n_params / 1e6, model.param_breakdown()))
    print("tokens/iter: %d" % (cfg.batch_size * cfg.grad_accum * cfg.block_size))

    decay_ids = {id(p) for p in model.parameters() if p.requires_grad}
    no_decay = [p for n, p in model.named_parameters() if p.requires_grad and n.endswith("weight") and p.dim() == 1]
    nd_ids = {id(p) for p in no_decay}
    decay = [p for n, p in model.named_parameters() if p.requires_grad and id(p) not in nd_ids]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg.lr, betas=(cfg.beta1, cfg.beta2), eps=1e-8,
    )

    use_amp = (cfg.dtype == "bf16" and device == "cuda")
    amp_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16) if use_amp else None

    start_iter, best_val = 0, float("inf")
    ckpt_path = os.path.join(cfg.out_dir, "ckpt.pt")
    if cfg.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        start_iter = int(ck["iter"]) + 1
        best_val = float(ck.get("best_val", best_val))
        print("resumed at iter %d" % start_iter)

    @torch.no_grad()
    def estimate_loss():
        out = {}
        model.eval()
        for split in ("train", "val"):
            losses = torch.zeros(cfg.eval_iters)
            for k in range(cfg.eval_iters):
                xb, yb = get_batch(split)
                with (amp_ctx if amp_ctx else torch.no_grad()):
                    _, loss = model(xb, yb)
                losses[k] = loss.item()
            out[split] = losses.mean().item()
        model.train()
        return out

    def save_ckpt(path, it, val):
        torch.save({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "model_config": asdict(gcfg),
            "train_config": {k: v for k, v in asdict(cfg).items()},
            "iter": it,
            "best_val": val,
        }, path)

    log_path = os.path.join(cfg.out_dir, "log.csv")
    log_file = open(log_path, "a", encoding="utf-8")
    if log_file.tell() == 0:
        log_file.write("iter,train_loss,val_loss,lr,elapsed_s,tok_s,peak_mem_gb")
        log_file.write(chr(10))

    with open(os.path.join(cfg.out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump({"model": asdict(gcfg), "train": {k: v for k, v in asdict(cfg).items()},
                   "n_params": n_params, "breakdown": model.param_breakdown()}, f, indent=2)

    print("out_dir:", cfg.out_dir)

    def collect_diagnostics(tag):
        """One fixed val batch; store per-row alpha/entropy for the analysis script."""
        if cfg.self_obs == "none":
            return
        for block in model.transformer.h:
            block.attn._collect = True
        model.eval()
        with torch.no_grad():
            xb, _ = get_batch("val")
            with (amp_ctx if amp_ctx else torch.no_grad()):
                model(xb)
        summary = []
        for li, block in enumerate(model.transformer.h):
            m = block.attn
            d = m.last_diag
            if not d:
                continue
            np.savez(
                os.path.join(cfg.out_dir, "diag_%s_L%d.npz" % (tag, li)),
                alpha=d["alpha"].numpy(), entropy=d["entropy"].numpy(),
                feats_mean=d["feats_mean"].numpy(),
                beta_mean=(d["beta_mean"].numpy() if "beta_mean" in d else np.zeros((m.n_head, 1))),
            )
            summary.append({
                "layer": li,
                "alpha_mean": float(d["alpha"].mean()),
                "alpha_std": float(d["alpha"].std()),
                "alpha_min": float(d["alpha"].min()),
                "alpha_max": float(d["alpha"].max()),
                "entropy_mean": float(d["entropy"].mean()),
                "entropy_std": float(d["entropy"].std()),
                "beta_mean": (float(d["beta_mean"].mean()) if "beta_mean" in d else 0.0),
                "heads": [{
                    "alpha_mean": float(d["alpha"][:, h].mean()),
                    "entropy_mean": float(d["entropy"][:, h].mean()),
                    "feats_mean": [float(v) for v in d["feats_mean"][h]],
                } for h in range(m.n_head)],
            })
            m._collect = False
        with open(os.path.join(cfg.out_dir, "diag_%s.json" % tag), "w", encoding="utf-8") as f:
            json.dump({"iter": tag, "self_obs": cfg.self_obs, "layers": summary}, f, indent=2)

    collect_diagnostics("init")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    model.train()
    t_start = time.time()
    final_iter = start_iter
    running = 0.0
    last_tok_s = 0.0
    peak_gb = 0.0
    for it in range(start_iter, cfg.max_iters):
        final_iter = it
        lr = get_lr(it, cfg)
        for g in optimizer.param_groups:
            g["lr"] = lr

        if it % cfg.eval_interval == 0 or it == cfg.max_iters - 1:
            losses = estimate_loss()
            dt = time.time() - t_start
            print("iter %5d | train %.4f | val %.4f | lr %.2e | %.1fs" % (it, losses["train"], losses["val"], lr, dt))
            log_file.write("%d,%.6f,%.6f,%.6e,%.1f,%.0f,%.2f" % (
                it, losses["train"], losses["val"], lr, dt, last_tok_s, peak_gb))
            log_file.write(chr(10))
            log_file.flush()
            if losses["val"] < best_val:
                best_val = losses["val"]
                save_ckpt(ckpt_path, it, best_val)
                print("  saved ckpt (best val %.4f)" % best_val)

        optimizer.zero_grad(set_to_none=True)
        t0 = time.time()
        for _ in range(cfg.grad_accum):
            xb, yb = get_batch("train")
            if amp_ctx:
                with amp_ctx:
                    _, loss = model(xb, yb)
            else:
                _, loss = model(xb, yb)
            (loss / cfg.grad_accum).backward()
        if cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()

        running = 0.9 * running + 0.1 * loss.item() if it > 0 else loss.item()
        if it % cfg.log_interval == 0:
            dt = max(1e-9, time.time() - t0)
            last_tok_s = cfg.batch_size * cfg.grad_accum * cfg.block_size / dt
            if device == "cuda":
                peak_gb = torch.cuda.max_memory_allocated() / 2**30
            print("  step %5d | loss %.4f (ema %.4f) | lr %.2e | %.0f tok/s | peak %.2f GB" % (
                it, loss.item(), running, lr, last_tok_s, peak_gb))

        if cfg.stop_at and (it + 1) >= cfg.stop_at:
            break
        if cfg.bench and (it + 1) >= cfg.bench:
            break

    losses = estimate_loss()
    print("final: train %.4f | val %.4f | best val %.4f" % (losses["train"], losses["val"], best_val))
    log_file.write("%d,%.6f,%.6f,%.6e,%.1f,%.0f,%.2f" % (
        final_iter, losses["train"], losses["val"], get_lr(final_iter, cfg), time.time() - t_start, last_tok_s, peak_gb))
    log_file.write(chr(10))
    log_file.close()
    collect_diagnostics("final")
    save_ckpt(os.path.join(cfg.out_dir, "last.pt"), final_iter, best_val)
    print("done in %.1fs" % (time.time() - t_start))


if __name__ == "__main__":
    main()
