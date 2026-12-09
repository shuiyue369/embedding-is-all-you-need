"""通宵超参搜索调度器（固定 8 项傅里叶激活）。

阶段
  A  LR 阶梯探针（600 步）：一直往上加，直到发散
  B  对最大稳定 LR 的前三名做完整 3000 步，选出最优 LR
  C  6 种初始基底 x 3 seeds @ 最优 LR
  D  6 种基底 x 2 seeds @ 次优 LR（检查基底与 LR 的交互）
  E  全局最优 (act, lr) 补到 5 seeds
  F  若还有预算：最优配置换 warmup / 更长步数

不保存任何 checkpoint，只把结果累加进 results/sweep.csv，可断点续跑。
"""

from __future__ import annotations

import csv
import math
import os
import pickle
import time

import numpy as np
import torch

from model import GPT, GPTConfig

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
CSV_PATH = os.path.join(RESULTS, "sweep.csv")
FIELDS = ["run_id", "phase", "act", "lr", "seed", "steps", "warmup",
          "best_val", "final_val", "diverged", "seconds"]

BLOCK = 256
BATCH = 32
ACCUM = 2
EVAL_EVERY = 250
EVAL_ITERS = 50

T_START = time.time()
BUDGET_S = float(os.environ.get("SWEEP_BUDGET_H", "6.0")) * 3600

_meta = pickle.load(open(os.path.join(HERE, "data", "meta.pkl"), "rb"))
VOCAB = _meta["vocab_size"]
_train = np.memmap(os.path.join(HERE, "data", "train.bin"), dtype=np.uint16, mode="r")
_val = np.memmap(os.path.join(HERE, "data", "val.bin"), dtype=np.uint16, mode="r")


def get_batch(data, bs, device):
    ix = np.random.randint(0, len(data) - BLOCK - 1, size=bs)
    x = torch.stack([torch.from_numpy(data[i:i + BLOCK].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + BLOCK].astype(np.int64)) for i in ix])
    return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)


def lr_at(it, warmup, total, lr, min_lr):
    if it < warmup:
        return lr * (it + 1) / warmup
    if it > total:
        return min_lr
    r = (it - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (1 + math.cos(math.pi * r)) * (lr - min_lr)


@torch.no_grad()
def evaluate(model, data, device):
    model.eval()
    losses = []
    for _ in range(EVAL_ITERS):
        x, y = get_batch(data, BATCH, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def run_one(act: str, lr: float, seed: int, steps: int, warmup: int, phase: str) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    cfg = GPTConfig(block_size=BLOCK, vocab_size=VOCAB, n_layer=4, n_head=4, n_embd=128,
                    dropout=0.0, bias=False, act=act,
                    act_kwargs={"n_terms": 8, "half_period": math.pi, "per_channel": True})
    model = GPT(cfg).cuda().train()

    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (decay if p.dim() >= 2 and not n.endswith("phase") else no_decay).append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.99))

    best, diverged, t0 = float("inf"), False, time.time()
    for it in range(steps + 1):
        cur = lr_at(it, warmup, steps, lr, lr * 0.1)
        for g in opt.param_groups:
            g["lr"] = cur

        if it % EVAL_EVERY == 0 or it == steps:
            v = evaluate(model, _val, "cuda")
            if not math.isfinite(v) or v > 8.0:
                diverged = True
                best = v if math.isfinite(v) else float("inf")
                break
            best = min(best, v)
            if it == steps:
                break

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        bad = False
        for _ in range(ACCUM):
            x, y = get_batch(_train, BATCH, "cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(x, y)
                loss = loss / ACCUM
            if not torch.isfinite(loss):
                bad = True
                break
            loss.backward()
            step_loss += loss.item()
        if bad:
            diverged = True
            best = float("inf")
            break
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    del model
    torch.cuda.empty_cache()

    row = {
        "run_id": f"{phase}|{act}|{lr:g}|{seed}|{steps}",
        "phase": phase, "act": act, "lr": lr, "seed": seed, "steps": steps,
        "warmup": warmup, "best_val": best, "final_val": best,
        "diverged": int(diverged), "seconds": round(time.time() - t0, 1),
    }
    print(f"{phase:6s} {act:12s} lr={lr:<8.2e} seed={seed} steps={steps:<5d} "
          f"best={best:8.4f} div={int(diverged)} {row['seconds']:6.0f}s", flush=True)
    return row


def load_done() -> set:
    if not os.path.exists(CSV_PATH):
        return set()
    with open(CSV_PATH, encoding="utf-8") as f:
        return {r["run_id"] for r in csv.DictReader(f)}


def append(row: dict) -> None:
    os.makedirs(RESULTS, exist_ok=True)
    new = not os.path.exists(CSV_PATH)
    with open(CSV_PATH, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def budget_left() -> float:
    return BUDGET_S - (time.time() - T_START)


def main() -> None:
    done = load_done()

    def call(act, lr, seed, steps, warmup, phase):
        rid = f"{phase}|{act}|{lr:g}|{seed}|{steps}"
        if rid in done:
            print(f"skip {rid}", flush=True)
            return None
        row = run_one(act, lr, seed, steps, warmup, phase)
        append(row)
        done.add(rid)
        return row

    # ---------------------------------------------------------------- stage A
    ladder = [1e-3, 1.5e-3, 2.2e-3, 3.2e-3, 4.6e-3, 6.6e-3, 9.5e-3, 1.35e-2, 1.9e-2, 2.7e-2]
    for lr in ladder:
        if budget_left() < 900:
            break
        call("fourier_tanh", lr, 1337, 600, 100, "A")
    while budget_left() > 1200:
        rows = [r for r in csv.DictReader(open(CSV_PATH, encoding="utf-8")) if r["phase"] == "A"]
        top = max((float(r["lr"]) for r in rows), default=0.0)
        top_ok = any(abs(float(r["lr"]) - top) < 1e-9 and int(r["diverged"]) == 0
                     and float(r["best_val"]) < 3.5 for r in rows)
        if not top_ok or top >= 0.2:
            break
        call("fourier_tanh", round(top * 1.45, 6), 1337, 600, 100, "A")

    # ---------------------------------------------------------------- stage B
    rows = [r for r in csv.DictReader(open(CSV_PATH, encoding="utf-8")) if r["phase"] == "A"]
    ok = sorted({float(r["lr"]) for r in rows if int(r["diverged"]) == 0 and float(r["best_val"]) < 3.5})
    if not ok:
        ok = [1e-3]
    cands = ok[-3:]
    for lr in cands:
        if budget_left() < 1800:
            break
        call("fourier_tanh", lr, 1337, 3000, 100, "B")

    rows = [r for r in csv.DictReader(open(CSV_PATH, encoding="utf-8")) if r["phase"] == "B"]
    good = [r for r in rows if int(r["diverged"]) == 0]
    best_lr = min((float(r["lr"]) for r in good), key=lambda l: -1 * 0) if good else 1e-3
    if good:
        best_lr = float(min(good, key=lambda r: float(r["best_val"]))["lr"])
    second_lr = next((l for l in reversed(cands) if l != best_lr), best_lr)
    print(f"\n>>> best_lr={best_lr:g}  second_lr={second_lr:g}\n", flush=True)

    # ---------------------------------------------------------------- stage C
    ACTS = ["fourier_tanh", "fourier_gelu", "fourier_relu",
            "fourier_sigmoid", "fourier_silu", "fourier_leaky_relu"]
    for act in ACTS:
        for seed in (1337, 1338, 1339):
            if budget_left() < 900:
                break
            call(act, best_lr, seed, 3000, 100, "C")

    # ---------------------------------------------------------------- stage D
    for act in ACTS:
        for seed in (1337, 1338):
            if budget_left() < 900:
                break
            call(act, second_lr, seed, 3000, 100, "D")

    # ---------------------------------------------------------------- stage E
    rows = [r for r in csv.DictReader(open(CSV_PATH, encoding="utf-8")) if r["phase"] == "C"]
    if rows:
        agg = {}
        for r in rows:
            if int(r["diverged"]):
                continue
            agg.setdefault(r["act"], []).append(float(r["best_val"]))
        if agg:
            best_act = min(agg, key=lambda a: float(np.mean(agg[a])))
            print(f"\n>>> best_act={best_act}\n", flush=True)
            for seed in (1340, 1341, 1342):
                if budget_left() < 900:
                    break
                call(best_act, best_lr, seed, 3000, 100, "E")

    print(f"\ndone. total {(time.time() - T_START) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
