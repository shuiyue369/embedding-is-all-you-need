"""单个训练任务的执行核心（被 worker.py 调用，不保存 checkpoint）。"""

from __future__ import annotations

import math
import os
import pickle
import time

import numpy as np
import torch

from model import GPT, GPTConfig

HERE = os.path.dirname(os.path.abspath(__file__))

BLOCK, BATCH, ACCUM = 256, 32, 2
EVAL_EVERY, EVAL_ITERS = 250, 50

_meta = pickle.load(open(os.path.join(HERE, "data", "meta.pkl"), "rb"))
VOCAB = _meta["vocab_size"]
_train = np.memmap(os.path.join(HERE, "data", "train.bin"), dtype=np.uint16, mode="r")
_val = np.memmap(os.path.join(HERE, "data", "val.bin"), dtype=np.uint16, mode="r")


def get_batch(data, bs):
    ix = np.random.randint(0, len(data) - BLOCK - 1, size=bs)
    x = torch.stack([torch.from_numpy(data[i:i + BLOCK].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + BLOCK].astype(np.int64)) for i in ix])
    return x.pin_memory().to("cuda", non_blocking=True), y.pin_memory().to("cuda", non_blocking=True)


def lr_at(it, warmup, total, lr):
    min_lr = lr * 0.1
    if it < warmup:
        return lr * (it + 1) / warmup
    if it > total:
        return min_lr
    r = (it - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (1 + math.cos(math.pi * r)) * (lr - min_lr)


@torch.no_grad()
def evaluate(model, data):
    model.eval()
    ls = []
    for _ in range(EVAL_ITERS):
        x, y = get_batch(data, BATCH)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        ls.append(loss.item())
    model.train()
    return float(np.mean(ls))


def run_task(task: dict) -> dict:
    act, lr, seed = task["act"], float(task["lr"]), int(task["seed"])
    steps, warmup = int(task["steps"]), int(task["warmup"])
    phase = task["phase"]

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if task.get("act_kwargs") is not None:
        act_kwargs = dict(task["act_kwargs"])
    elif act.startswith("fourier_"):
        act_kwargs = {"n_terms": 8, "half_period": math.pi, "per_channel": True}
    else:
        act_kwargs = {}
    cfg = GPTConfig(block_size=BLOCK, vocab_size=VOCAB, n_layer=4, n_head=4, n_embd=128,
                    dropout=0.0, bias=False, act=act, act_kwargs=act_kwargs,
                    act_per_block=task.get("act_per_block"))
    model = GPT(cfg).cuda().train()

    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (decay if p.dim() >= 2 and n.split(".")[-1] not in ("phase", "coef", "dc", "gain")
         else no_decay).append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.99))

    best, diverged, t0 = float("inf"), False, time.time()
    for it in range(steps + 1):
        cur = lr_at(it, warmup, steps, lr)
        for g in opt.param_groups:
            g["lr"] = cur

        if it % EVAL_EVERY == 0 or it == steps:
            v = evaluate(model, _val)
            if not math.isfinite(v) or v > 8.0:
                diverged, best = True, (v if math.isfinite(v) else float("inf"))
                break
            best = min(best, v)
            if it == steps:
                break

        opt.zero_grad(set_to_none=True)
        bad = False
        for _ in range(ACCUM):
            x, y = get_batch(_train, BATCH)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(x, y)
                loss = loss / ACCUM
            if not torch.isfinite(loss):
                bad = True
                break
            loss.backward()
        if bad:
            diverged, best = True, float("inf")
            break
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    # 训练后在验证集上统计 pre-activation 分布（有多少落到样条区间外）
    preact = None
    if task.get("keep_stats"):
        captured = []
        hooks = [b.mlp.act.register_forward_pre_hook(
            lambda m, i, c=captured: c.append(i[0].detach())) for b in model.transformer.h]
        with torch.no_grad():
            xb, _ = get_batch(_val, 4)
            model(xb)
        for h in hooks:
            h.remove()
        preact = []
        for t in captured:
            flat = t.flatten().float()
            if flat.numel() > 200_000:
                flat = flat[torch.randperm(flat.numel(), device=flat.device)[:200_000]]
            q = torch.quantile(flat, torch.tensor([0.5, 0.95, 0.99], device=flat.device))
            preact.append({"p50": float(q[0]), "p95": float(q[1]), "p99": float(q[2]),
                           "frac_out": float((flat.abs() > 3.0).float().mean())})

    acts = None
    if task.get("keep_act"):
        acts = [{"cls": type(b.mlp.act).__name__,
                 "params": {n: p.detach().cpu().clone() for n, p in b.mlp.act.named_parameters()}}
                for b in model.transformer.h]

    del model
    torch.cuda.empty_cache()
    out = {
        "run_id": f"{phase}|{act}|{lr:g}|{seed}|{steps}",
        "phase": phase, "act": act, "lr": lr, "seed": seed, "steps": steps,
        "warmup": warmup, "best_val": best, "diverged": int(diverged),
        "seconds": round(time.time() - t0, 1),
    }
    if preact is not None:
        out["preact"] = preact
    if acts is not None:
        d = os.path.join(HERE, "results", "acts")
        os.makedirs(d, exist_ok=True)
        torch.save(acts, os.path.join(d, out["run_id"].replace("|", "_") + ".pt"))
    return out
