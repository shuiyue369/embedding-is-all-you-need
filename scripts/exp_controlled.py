# -*- coding: utf-8 -*-
"""等预算对照实验：【只改表示形状，让总参数与 block 预算都对齐】

动机（见 REVIEW.md §3.2）：
  原项目的 std vs matrix 只对齐了"总参数"，实际 std 把 65% 预算给 block、
  matrix 只把 16% 给 block。所以"矩阵 vs 向量"这个变量被
  "block 容量差 4 倍" 严重污染。

本脚本构造三个【总参数相同、且 block 参数也相近】的模型：
  A_std128    : 标准 128 维 block，与历史基线同构（参照点）
  C_std_deep  : 标准 128 维 block，但加大 d_ff + 加 block，把预算花在 block 上
  B_mat16x64  : 16x64 矩阵 block（单矩阵 X·W），也加 block 把预算花在 block 上
然后只比较 C_std_deep 与 B_mat16x64 —— 这两者才是干净的"向量 vs 矩阵"对照。

用法:
  python exp_controlled.py --task senti --train-limit 2000 --seeds 0,1,2
  python exp_controlled.py --task lcqmc --train-limit 2000 --seeds 0,1,2
"""
import argparse
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cls_understanding import (CLSModel, TASKS, build_vocab, encode,  # noqa
                               BiStandardBlock, BiMatrixBlock, make_norm)

DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- 可控模型
class StdModel(nn.Module):
    """标准向量 block，d 与 mlp_ratio 可调（原 CLSModel 的 std 路径把 d 写死 128）。"""

    def __init__(self, vocab_size, n_classes, d=128, n_heads=4, mlp_ratio=4.0,
                 emb_rank=64, dropout=0.1, max_len=136, n_blocks=2):
        super().__init__()
        self.model_type = "std"
        self.d = d
        self.emb_u = nn.Embedding(vocab_size, emb_rank)
        self.emb_v = nn.Linear(emb_rank, d, bias=False)
        self.blocks = nn.ModuleList(
            [BiStandardBlock(d, n_heads=n_heads, mlp_ratio=mlp_ratio,
                             dropout=dropout) for _ in range(n_blocks)])
        self.ln_f = nn.LayerNorm(d)
        self.pos = nn.Embedding(max_len, d)
        self.head = nn.Linear(d, n_classes)
        nn.init.normal_(self.emb_u.weight, std=0.02)
        nn.init.normal_(self.emb_v.weight, std=emb_rank ** -0.5)
        nn.init.normal_(self.pos.weight, std=0.02)

    def forward(self, ids, pad_mask):
        B, T = ids.shape
        x = self.emb_v(self.emb_u(ids)) + self.pos(torch.arange(T, device=ids.device))[None]
        for blk in self.blocks:
            x = blk(x, pad_mask)
        x = self.ln_f(x)
        m = (~pad_mask).float()[:, :, None]
        pooled = (x * m).sum(1) / m.sum(1).clamp(min=1.0)
        return self.head(pooled)


class MatModel(nn.Module):
    """矩阵 block，shape 可调；复用项目原有的 BiMatrixBlock（linear='single'）。"""

    def __init__(self, vocab_size, n_classes, shape=(16, 64), n_heads=8,
                 emb_rank=96, dropout=0.1, max_len=136, n_blocks=2,
                 mlp_ratio=4.0, norm="slot"):
        super().__init__()
        self.model_type = "matrix"
        m, n = shape
        self.m, self.n, self.norm = m, n, norm
        delta = m * n
        self.emb_u = nn.Embedding(vocab_size, emb_rank)
        self.emb_v = nn.Linear(emb_rank, delta, bias=False)
        self.blocks = nn.ModuleList(
            [BiMatrixBlock(m, n, n_heads=n_heads, mlp_maps=1, qk_maps=1,
                           norm=norm, mlp="bilinear", dropout=dropout,
                           linear="single", mlp_ratio=mlp_ratio)
             for _ in range(n_blocks)])
        self.ln_f = make_norm(norm, m, n)
        self.pos = nn.Embedding(max_len, delta)
        self.head = nn.Linear(delta, n_classes)
        nn.init.normal_(self.emb_u.weight, std=0.02)
        nn.init.normal_(self.emb_v.weight, std=emb_rank ** -0.5)
        nn.init.normal_(self.pos.weight, std=0.02)

    def forward(self, ids, pad_mask):
        B, T = ids.shape
        x = self.emb_v(self.emb_u(ids)) + self.pos(torch.arange(T, device=ids.device))[None]
        xm = x.reshape(B, T, self.m, self.n)
        for blk in self.blocks:
            xm = blk(xm, pad_mask)
        x = self.ln_f(xm).reshape(B, T, self.m * self.n)
        m = (~pad_mask).float()[:, :, None]
        pooled = (x * m).sum(1) / m.sum(1).clamp(min=1.0)
        return self.head(pooled)


def block_params_std(d, mlp_ratio=4.0):
    return 4 * d * d + 2 * int(d * mlp_ratio) * d + 4 * d + 2 * d


def block_params_mat(n, mlp_ratio=4.0):
    hid = int(n * mlp_ratio)
    return 4 * n * n + 2 * hid * n + 2 * n


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def build(kind, V, nc, emb_rank, max_len=136, dropout=0.1):
    if kind == "A_std128":
        return StdModel(V, nc, d=128, n_heads=4, mlp_ratio=4.0,
                        emb_rank=emb_rank, dropout=dropout, max_len=max_len,
                        n_blocks=2)
    if kind == "C_std_deep":
        return StdModel(V, nc, d=128, n_heads=4, mlp_ratio=4.0,
                        emb_rank=emb_rank, dropout=dropout, max_len=max_len,
                        n_blocks=4)
    if kind == "B_mat16x64":
        return MatModel(V, nc, shape=(16, 64), n_heads=8, emb_rank=emb_rank,
                        dropout=dropout, max_len=max_len, n_blocks=3)
    raise ValueError(kind)


KINDS = ["A_std128", "C_std_deep", "B_mat16x64"]


def match_rank(kind, V, nc, target, lo=4, hi=256, max_len=136):
    """搜索 emb_rank 使总参数最接近 target。"""
    best, bestd = None, None
    for r in range(lo, hi + 1):
        p = n_params(build(kind, V, nc, r, max_len=max_len))
        d = abs(p - target)
        if bestd is None or d < bestd:
            best, bestd = r, d
    return best


# ---------------------------------------------------------------- 训练
def run_one(kind, V, nc, emb_rank, Xtr, Mtr, Ytr, Xva, Mva, Yva, Xte, Mte, Yte,
            seed, epochs, batch=32, lr=6e-4, wd=0.01, dropout=0.1,
            warmup_ratio=0.06, label_smoothing=0.0):
    torch.manual_seed(seed)
    random.seed(seed)
    model = build(kind, V, nc, emb_rank, dropout=dropout).to(DEV)
    npar = n_params(model)

    # no-decay 分组：norm gain/bias 与 embedding 不做 weight decay
    decay, no_decay = [], []
    for n_, p in model.named_parameters():
        if p.ndim <= 1 or "emb_u" in n_ or "pos" in n_:
            no_decay.append(p)
        else:
            decay.append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": wd},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=lr, betas=(0.9, 0.95))

    steps_per_epoch = max(1, len(Xtr) // batch)
    total_steps = steps_per_epoch * epochs
    warmup = max(10, int(total_steps * warmup_ratio))

    def lr_at(step):
        if step < warmup:
            return lr * (step + 1) / warmup
        p = (step - warmup) / max(1, total_steps - warmup)
        return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    def batches(X, M, Y, shuffle):
        idx = list(range(len(X)))
        if shuffle:
            random.shuffle(idx)
        for i in range(0, len(idx), batch):
            j = idx[i:i + batch]
            yield X[j].to(DEV), M[j].to(DEV), Y[j].to(DEV)

    @torch.no_grad()
    def ev(X, M, Y):
        model.eval()
        c = t = 0
        L = 0.0
        for x, m, y in batches(X, M, Y, False):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=(DEV == "cuda")):
                lg = model(x, m)
                L += F.cross_entropy(lg.float(), y).item() * len(y)
            c += (lg.argmax(-1) == y).sum().item()
            t += len(y)
        model.train()
        return L / t, c / t

    model.train()
    step = 0
    best_val, best_state, best_ep = 0.0, None, 0
    hist = []
    for ep in range(epochs):
        for x, m, y in batches(Xtr, Mtr, Ytr, True):
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=(DEV == "cuda")):
                lg = model(x, m)
                loss = F.cross_entropy(lg, y, label_smoothing=label_smoothing)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
        vl, va = ev(Xva, Mva, Yva)
        hist.append((ep + 1, round(vl, 4), round(va, 4)))
        if va >= best_val:
            best_val, best_ep = va, ep + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    # 末轮权重
    last_tl, last_ta = ev(Xte, Mte, Yte)
    last_vl, last_va = ev(Xva, Mva, Yva)
    if best_state is not None:
        model.load_state_dict(best_state)
    tl, ta = ev(Xte, Mte, Yte)
    return {"kind": kind, "seed": seed, "params": npar, "emb_rank": emb_rank,
            "best_val": round(best_val, 4), "best_epoch": best_ep,
            "test_best_acc": round(ta, 4), "test_last_acc": round(last_ta, 4),
            "val_last": round(last_va, 4), "best_val_for_last": round(last_vl, 4),
            "hist": hist}


def encode_all(vocab, rows, max_len):
    X, M = encode([t for t, _ in rows], vocab, max_len)
    Y = torch.tensor([y for _, y in rows])
    return X, M, Y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="senti")
    ap.add_argument("--train-limit", type=int, default=2000)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--kinds", default=",".join(KINDS))
    ap.add_argument("--target", type=float, default=0.0,
                    help="总参数目标（M）；0=用 A_std128 的历史口径 0.613M")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    kinds = args.kinds.split(",")
    loader = TASKS[args.task][0]
    n_classes = TASKS[args.task][1]
    train_rows, val_rows, test_rows = loader()
    if args.train_limit and len(train_rows) > args.train_limit:
        train_rows = train_rows[:args.train_limit]
    texts = []
    for t, _ in train_rows:
        texts.extend(t if isinstance(t, tuple) else [t])
    vocab = build_vocab(texts)
    V = len(vocab)

    Xtr, Mtr, Ytr = encode_all(vocab, train_rows, 128)
    Xva, Mva, Yva = encode_all(vocab, val_rows, 128)
    Xte, Mte, Yte = encode_all(vocab, test_rows, 128)

    print(f"device={DEV} task={args.task} train={len(train_rows)} "
          f"val={len(val_rows)} test={len(test_rows)} vocab={V}", flush=True)

    target = args.target * 1e6 if args.target else 0.6134e6
    ranks = {}
    print(f"\n参数对齐（目标 {target/1e6:.4f}M）")
    print(f"{'kind':<14}{'blocks':>7}{'block参数量':>12}{'emb_rank':>10}"
          f"{'总参数':>12}{'偏差':>9}")
    for k in kinds:
        r = match_rank(k, V, n_classes, target)
        ranks[k] = r
        p = n_params(build(k, V, n_classes, r))
        nb = {"A_std128": 2, "C_std_deep": 4, "B_mat16x64": 3}[k]
        bp = (block_params_std(128) if k.startswith(("A_", "C_"))
              else block_params_mat(64)) * nb
        print(f"{k:<14}{nb:>7}{bp:>12,}{r:>10}{p:>12,}"
              f"{(p-target)/target*100:>8.2f}%", flush=True)

    results = []
    for k in kinds:
        for s in seeds:
            t0 = time.time()
            r = run_one(k, V, n_classes, ranks[k], Xtr, Mtr, Ytr,
                        Xva, Mva, Yva, Xte, Mte, Yte, s, args.epochs,
                        dropout=args.dropout, wd=args.wd,
                        label_smoothing=args.label_smoothing)
            r["task"] = args.task
            r["train_limit"] = args.train_limit
            r["secs"] = round(time.time() - t0, 1)
            results.append(r)
            print(f"RESULT {json.dumps(r, ensure_ascii=False)}", flush=True)

    print("\n" + "=" * 78)
    print("汇总（test acc）")
    print("=" * 78)
    for k in kinds:
        rs = [r for r in results if r["kind"] == k]
        if not rs:
            continue
        bs = [r["test_best_acc"] * 100 for r in rs]
        ls = [r["test_last_acc"] * 100 for r in rs]
        print(f"{k:<14} best_state {sum(bs)/len(bs):6.2f}  "
              f"末轮 {sum(ls)/len(ls):6.2f}   逐 seed {[round(b,2) for b in bs]}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=1)
        print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
