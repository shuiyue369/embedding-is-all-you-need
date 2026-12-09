# -*- coding: utf-8 -*-
"""
训练脚本（nanoGPT 风格，单卡）。

用法（在本目录下）：
  python train.py --config configs/matrix_4l128.py
  python train.py --config configs/scalar_4l128.py
  python train.py --config configs/matrix_4l128.py --max-iters 50 --eval-interval 25   # 冒烟

所有超参都在 configs/*.py 的 CONFIG 字典里，命令行同名参数可覆盖。
"""

import argparse
import math
import os
import pickle
import runpy
import time
from dataclasses import dataclass, fields, asdict

import numpy as np
import torch

from model import GPT, GPTConfig, MatrixLayerNorm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


@dataclass
class Config:
    # ---- data / io
    data_dir: str = "data/tinyshakespeare"
    out_dir: str = "runs/default"
    # ---- model
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    block_size: int = 256
    dropout: float = 0.0
    bias: bool = False
    matrix: bool = True
    init: str = "iid"            # iid | schur
    init_std: float = 0.02       # matrix 模式下是目标 det 标准差；scalar 模式下是权重标准差
    readout_scale: str = "sqrt_d"  # sqrt_d | none
    # ---- optimisation
    batch_size: int = 64
    grad_accum: int = 1
    max_iters: int = 3000
    eval_interval: int = 250
    eval_iters: int = 100
    log_interval: int = 10
    lr: float = 1e-3
    min_lr: float = 1e-4
    warmup_iters: int = 100
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.99
    grad_clip: float = 1.0
    seed: int = 1337
    device: str = "auto"
    resume: bool = False
    always_save: bool = False


def _abs(p: str) -> str:
    return p if os.path.isabs(p) else os.path.join(BASE_DIR, p)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train a 2x2-matrix-parameter GPT on Tiny Shakespeare")
    p.add_argument("--config", type=str, default=None, help="python file defining CONFIG = {...}")
    defaults = Config()
    for f in fields(Config):
        default = getattr(defaults, f.name)
        flag = "--" + f.name.replace("_", "-")
        if isinstance(default, bool):
            p.add_argument(flag, action=argparse.BooleanOptionalAction, default=None)
        else:
            p.add_argument(flag, type=type(default), default=None)
    return p


def load_config(args) -> Config:
    cfg = Config()
    if args.config:
        ns = runpy.run_path(args.config)
        overrides = dict(ns["CONFIG"])
        unknown = set(overrides) - {f.name for f in fields(Config)}
        if unknown:
            raise ValueError("unknown config keys: %s" % sorted(unknown))
        for k, v in overrides.items():
            setattr(cfg, k, v)
    for f in fields(Config):
        v = getattr(args, f.name)
        if v is not None:
            setattr(cfg, f.name, v)
    return cfg


def pick_device(name: str) -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def get_lr(it: int, cfg: Config) -> float:
    if it < cfg.warmup_iters:
        return cfg.lr * (it + 1) / max(1, cfg.warmup_iters)
    if it >= cfg.max_iters:
        return cfg.min_lr
    ratio = (it - cfg.warmup_iters) / max(1, cfg.max_iters - cfg.warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return cfg.min_lr + coeff * (cfg.lr - cfg.min_lr)


def main() -> None:
    args = build_parser().parse_args()
    cfg = load_config(args)
    cfg.data_dir = _abs(cfg.data_dir)
    cfg.out_dir = _abs(cfg.out_dir)
    os.makedirs(cfg.out_dir, exist_ok=True)

    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    device = pick_device(cfg.device)
    print("device:", device)
    if device == "cuda":
        print("gpu:", torch.cuda.get_device_name(0),
              "| mem %.1f GB" % (torch.cuda.get_device_properties(0).total_memory / 2**30))

    # ---- data -------------------------------------------------------------
    meta_path = os.path.join(cfg.data_dir, "meta.pkl")
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    vocab_size = int(meta["vocab_size"])
    train_data = np.memmap(os.path.join(cfg.data_dir, "train.bin"), dtype=np.uint16, mode="r")
    val_data = np.memmap(os.path.join(cfg.data_dir, "val.bin"), dtype=np.uint16, mode="r")
    print("data: train %d tokens, val %d tokens, vocab %d" % (len(train_data), len(val_data), vocab_size))

    def get_batch(split):
        data = train_data if split == "train" else val_data
        ix = torch.randint(len(data) - cfg.block_size, (cfg.batch_size,))
        x = torch.stack([torch.from_numpy(data[i:i + cfg.block_size].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + cfg.block_size].astype(np.int64)) for i in ix])
        if device == "cuda":
            x = x.pin_memory().to(device, non_blocking=True)
            y = y.pin_memory().to(device, non_blocking=True)
        else:
            x, y = x.to(device), y.to(device)
        return x, y

    # ---- model ------------------------------------------------------------
    gptconf = GPTConfig(
        block_size=cfg.block_size, vocab_size=vocab_size,
        n_layer=cfg.n_layer, n_head=cfg.n_head, n_embd=cfg.n_embd,
        dropout=cfg.dropout, bias=cfg.bias,
        matrix=cfg.matrix, init=cfg.init, init_std=cfg.init_std,
        readout_scale=cfg.readout_scale,
    )
    model = GPT(gptconf).to(device)
    n_params = model.num_parameters()
    print("model: {} | params {:,d} ({:.2f}M)".format(
        "2x2-matrix" if cfg.matrix else "scalar", n_params, n_params / 1e6))
    print("tokens/iter: %d" % (cfg.batch_size * cfg.grad_accum * cfg.block_size))

    # ---- optimiser --------------------------------------------------------
    no_decay_ids = set()
    for m in model.modules():
        if isinstance(m, (MatrixLayerNorm, torch.nn.LayerNorm)):
            for p in m.parameters():
                no_decay_ids.add(id(p))
    decay, no_decay = [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        (no_decay if id(p) in no_decay_ids else decay).append(p)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg.lr, betas=(cfg.beta1, cfg.beta2), eps=1e-8,
    )

    start_iter, best_val = 0, float("inf")
    ckpt_path = os.path.join(cfg.out_dir, "ckpt.pt")
    if cfg.resume and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_iter = int(ckpt["iter"]) + 1
        best_val = float(ckpt.get("best_val", best_val))
        print("resumed from %s at iter %d" % (ckpt_path, start_iter))

    # ---- eval / logging helpers ------------------------------------------
    @torch.no_grad()
    def estimate_loss():
        out = {}
        model.eval()
        for split in ("train", "val"):
            losses = torch.zeros(cfg.eval_iters)
            for k in range(cfg.eval_iters):
                xb, yb = get_batch(split)
                _, loss = model(xb, yb)
                losses[k] = loss.item()
            out[split] = losses.mean().item()
        model.train()
        return out

    def save_ckpt(path, it, val):
        torch.save({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "model_config": vars(gptconf),
            "train_config": asdict(cfg),
            "iter": it,
            "best_val": val,
        }, path)

    log_path = os.path.join(cfg.out_dir, "log.csv")
    log_file = open(log_path, "a", encoding="utf-8")
    if log_file.tell() == 0:
        log_file.write("iter,train_loss,val_loss,lr,elapsed_s\n")

    print("out_dir:", cfg.out_dir)
    if cfg.matrix:
        print("matrix init=%s, readout_scale=%s" % (cfg.init, cfg.readout_scale))

    # ---- train ------------------------------------------------------------
    model.train()
    t_start = time.time()
    for it in range(start_iter, cfg.max_iters):
        lr = get_lr(it, cfg)
        for g in optimizer.param_groups:
            g["lr"] = lr

        if it % cfg.eval_interval == 0:
            losses = estimate_loss()
            dt = time.time() - t_start
            print("iter %5d | train %.4f | val %.4f | lr %.2e | %.1fs"
                  % (it, losses["train"], losses["val"], lr, dt))
            log_file.write("%d,%.6f,%.6f,%.6e,%.1f\n" % (it, losses["train"], losses["val"], lr, dt))
            log_file.flush()
            if losses["val"] < best_val or cfg.always_save:
                best_val = min(best_val, losses["val"])
                save_ckpt(ckpt_path, it, best_val)
                print("  saved checkpoint (best val %.4f)" % best_val)

        optimizer.zero_grad(set_to_none=True)
        t0 = time.time()
        for _ in range(cfg.grad_accum):
            xb, yb = get_batch("train")
            _, loss = model(xb, yb)
            (loss / cfg.grad_accum).backward()
        if cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()

        if it % cfg.log_interval == 0:
            tok_s = cfg.batch_size * cfg.grad_accum * cfg.block_size / max(1e-9, time.time() - t0)
            print("  step %5d | loss %.4f | lr %.2e | %.0f tok/s"
                  % (it, loss.item(), lr, tok_s))

    # ---- final ------------------------------------------------------------
    losses = estimate_loss()
    print("final: train %.4f | val %.4f | best val %.4f" % (losses["train"], losses["val"], best_val))
    log_file.write("%d,%.6f,%.6f,%.6e,%.1f\n" % (cfg.max_iters, losses["train"], losses["val"],
                                                 cfg.min_lr, time.time() - t_start))
    log_file.close()
    save_ckpt(os.path.join(cfg.out_dir, "last.pt"), cfg.max_iters, best_val)
    if losses["val"] <= best_val:
        best_val = losses["val"]
        save_ckpt(ckpt_path, cfg.max_iters, best_val)
        print("  saved final checkpoint (val %.4f)" % best_val)
    print("done in %.1fs" % (time.time() - t_start))


if __name__ == "__main__":
    main()
