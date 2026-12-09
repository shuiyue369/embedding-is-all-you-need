# -*- coding: utf-8 -*-
"""等参数 + 等 FLOPs 的向量 vs 矩阵对照（REVIEW.md P0-1 / P0-2）

关键认识（见 _design_budget.py）：
  std block 单块 197K 参数，matrix block 单块 49K —— 成本差 4 倍且粒度粗，
  所以在固定总预算下"block 预算相等"根本无解。
  正确做法：在 (参数量, MACs) 二维上寻找匹配点，让两个模型在**两个轴上都对齐**，
  此时"每个 token 的状态是 128 维向量还是 16x64 矩阵"才是唯一剩余变量。

MACs 口径（每 token）：
  A. 头部/位置   : feat * 1   (emb_v 低秩升维)
  B. 每 block    :
     std(d,H,ratio)  = 打分 d*H*(d/H) + QKV d*3d + proj d*d + MLP 2*d*(ratio*d)
                     = 16*d^2 + 2*ratio*d^2
     matrix(m,n,H,ratio) = 打分 H*m*(n/H) + 4*n^2 + MLP 2*n*(ratio*n)
                     = m*n + (4 + 2*ratio)*n^2

用法:
  python exp_matched.py --task senti --train-limit 2000 --seeds 0,1,2 --epochs 15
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
from exp_controlled import StdModel, MatModel, n_params  # noqa

DEV = "cuda" if torch.cuda.is_available() else "cpu"

D = 128          # std 语义宽度
M, N = 16, 64    # matrix 语义形状
H_STD, H_MAT = 4, 8


def macs_std(d, ratio):
    return 16 * d * d + 2 * ratio * d * d


def macs_mat(m, n, ratio):
    return m * n + (4 + 2 * ratio) * n * n


def feat_cost(feat):
    return feat          # emb_v: r x feat


def total_macs(kind, r, feat, blocks, ratio, max_len=136):
    base = feat + feat * 1          # pos 是查表(0 MAC)，只算 emb_v
    per = macs_std(128, ratio) if kind == "std" else macs_mat(M, N, ratio)
    return base + blocks * per


def build(kind, V, nc, r, blocks, ratio, dropout, max_len=136, d=D):
    if kind == "std":
        return StdModel(V, nc, d=d, n_heads=H_STD, mlp_ratio=ratio, emb_rank=r,
                        dropout=dropout, max_len=max_len, n_blocks=blocks)
    return MatModel(V, nc, shape=(M, N), n_heads=H_MAT, emb_rank=r,
                    dropout=dropout, max_len=max_len, n_blocks=blocks,
                    mlp_ratio=ratio)


def search_pair(V, nc, max_len=136):
    """在 (总参数, 每token MACs) 上找 std/matrix 最接近的配置对。"""
    stds, mats = [], []
    for blocks in (2, 3, 4, 5):
        for ratio in (2, 3, 4, 6, 8):
            for r in range(24, 129, 4):
                p = n_params(build("std", V, nc, r, blocks, ratio, 0.1, max_len))
                stds.append(dict(kind="std", r=r, blocks=blocks, ratio=ratio,
                                 params=p, macs=total_macs("std", r, D, blocks, ratio)))
    for blocks in (2, 3, 4, 6, 8):
        for ratio in (2, 3, 4, 6, 8):
            for r in range(24, 161, 4):
                p = n_params(build("matrix", V, nc, r, blocks, ratio, 0.1, max_len))
                mats.append(dict(kind="matrix", r=r, blocks=blocks, ratio=ratio,
                                 params=p, macs=total_macs("matrix", r, M * N,
                                                           blocks, ratio)))
    pairs = []
    for a in stds:
        for b in mats:
            dp = abs(a["params"] - b["params"]) / max(a["params"], 1)
            dm = abs(a["macs"] - b["macs"]) / max(a["macs"], 1)
            pairs.append((dp + dm, dp, dm, a, b))
    pairs.sort(key=lambda t: t[0])
    return pairs


def run_one(cfg, V, nc, Xtr, Mtr, Ytr, Xva, Mva, Yva, Xte, Mte, Yte, seed,
            epochs, batch=32, lr=6e-4, wd=0.01, dropout=0.1, warmup_ratio=0.06,
            label_smoothing=0.0, no_decay_fix=True):
    torch.manual_seed(seed)
    random.seed(seed)
    model = build(cfg["kind"], V, nc, cfg["r"], cfg["blocks"], cfg["ratio"],
                  dropout, d=cfg.get("d", D)).to(DEV)
    npar = n_params(model)

    if no_decay_fix:
        decay, no_decay = [], []
        for nm, p in model.named_parameters():
            if p.ndim <= 1 or "emb_u" in nm or "pos" in nm:
                no_decay.append(p)
            else:
                decay.append(p)
        groups = [{"params": decay, "weight_decay": wd},
                  {"params": no_decay, "weight_decay": 0.0}]
    else:
        groups = [{"params": list(model.parameters()), "weight_decay": wd}]
    opt = torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95))

    spe = max(1, len(Xtr) // batch)
    total_steps = spe * epochs
    warmup = max(10, int(total_steps * warmup_ratio))

    def lr_at(s):
        if s < warmup:
            return lr * (s + 1) / warmup
        p = (s - warmup) / max(1, total_steps - warmup)
        return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    def batches(X, Mk, Y, shuffle):
        idx = list(range(len(X)))
        if shuffle:
            random.shuffle(idx)
        for i in range(0, len(idx), batch):
            j = idx[i:i + batch]
            yield X[j].to(DEV), Mk[j].to(DEV), Y[j].to(DEV)

    @torch.no_grad()
    def ev(X, Mk, Y):
        model.eval()
        c = t = 0
        L = 0.0
        for x, mk, y in batches(X, Mk, Y, False):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                lg = model(x, mk)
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
        for x, mk, y in batches(Xtr, Mtr, Ytr, True):
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                lg = model(x, mk)
                loss = F.cross_entropy(lg, y, label_smoothing=label_smoothing)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
        vl, va = ev(Xva, Mva, Yva)
        hist.append([ep + 1, round(vl, 4), round(va, 4)])
        if va >= best_val:
            best_val, best_ep = va, ep + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    # 末轮权重（不载入 best_state）
    tl_last, ta_last = ev(Xte, Mte, Yte)
    vl_last, va_last = ev(Xva, Mva, Yva)
    tl_best = ta_best = None
    if best_state is not None:
        model.load_state_dict(best_state)
        tl_best, ta_best = ev(Xte, Mte, Yte)
    return {"kind": cfg["kind"], "r": cfg["r"], "blocks": cfg["blocks"],
            "ratio": cfg["ratio"], "params": npar, "macs": cfg["macs"],
            "seed": seed, "best_val": round(best_val, 4), "best_epoch": best_ep,
            "test_best_acc": round(ta_best, 4), "test_last_acc": round(ta_last, 4),
            "val_last": round(va_last, 4), "hist": hist}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="senti")
    ap.add_argument("--train-limit", type=int, default=2000)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--pair-index", type=int, default=0,
                    help="选第几个候选配对（0=最匹配）")
    ap.add_argument("--show-pairs", type=int, default=6)
    ap.add_argument("--out", default="")
    ap.add_argument("--no-decay-fix", action="store_true")
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    args = ap.parse_args()

    from cls_understanding import TASKS, build_vocab, encode
    seeds = [int(s) for s in args.seeds.split(",")]
    loader, n_classes, _ = TASKS[args.task][0], TASKS[args.task][1], None
    train_rows, val_rows, test_rows = loader()
    if args.train_limit and len(train_rows) > args.train_limit:
        train_rows = train_rows[:args.train_limit]
    texts = []
    for t, _ in train_rows:
        texts.extend(t if isinstance(t, tuple) else [t])
    vocab = build_vocab(texts)
    V = len(vocab)

    pairs = search_pair(V, n_classes)
    print(f"device={DEV} task={args.task} vocab={V} train={len(train_rows)}")
    print("\n候选配对（按 参数偏差+FLOPs偏差 排序）")
    print(f"{'#':>2} {'std cfg':<26}{'matrix cfg':<26}{'std参':>9}{'mat参':>9}"
          f"{'Δ参':>7}{'stdMAC':>9}{'matMAC':>9}{'ΔMAC':>7}")
    for i, (score, dp, dm, a, b) in enumerate(pairs[:args.show_pairs]):
        sa = f"r={a['r']} blk={a['blocks']} ratio={a['ratio']}"
        sb = f"r={b['r']} blk={b['blocks']} ratio={b['ratio']}"
        print(f"{i:>2} {sa:<26}{sb:<26}{a['params']:>9,}{b['params']:>9,}"
              f"{dp*100:>6.2f}%{a['macs']:>9,}{b['macs']:>9,}{dm*100:>6.2f}%")

    _, _, _, A, B = pairs[args.pair_index]
    print(f"\n选用配对 #{args.pair_index}: "
          f"std(r={A['r']},blk={A['blocks']},ratio={A['ratio']}) vs "
          f"matrix(r={B['r']},blk={B['blocks']},ratio={B['ratio']})")

    def enc(rows):
        X, Mk = encode([t for t, _ in rows], vocab, 128)
        return X, Mk, torch.tensor([y for _, y in rows])

    Xtr, Mtr, Ytr = enc(train_rows)
    Xva, Mva, Yva = enc(val_rows)
    Xte, Mte, Yte = enc(test_rows)

    results = []
    for cfg in (A, B):
        for s in seeds:
            t0 = time.time()
            r = run_one(cfg, V, n_classes, Xtr, Mtr, Ytr, Xva, Mva, Yva,
                        Xte, Mte, Yte, s, args.epochs,
                        label_smoothing=args.label_smoothing,
                        no_decay_fix=not args.no_decay_fix)
            r["task"] = args.task
            r["train_limit"] = args.train_limit
            r["secs"] = round(time.time() - t0, 1)
            results.append(r)
            print(f"RESULT {json.dumps(r, ensure_ascii=False)}", flush=True)

    print("\n" + "=" * 78)
    print(f"汇总 task={args.task} train={len(train_rows)} 配对#{args.pair_index}")
    print("=" * 78)
    for cfg in (A, B):
        rs = [r for r in results if r["kind"] == cfg["kind"]]
        bs = [r["test_best_acc"] * 100 for r in rs]
        ls = [r["test_last_acc"] * 100 for r in rs]
        mean = sum(bs) / len(bs)
        sd = (sum((b - mean) ** 2 for b in bs) / max(1, len(bs) - 1)) ** 0.5
        ml = sum(ls) / len(ls)
        print(f"{cfg['kind']:<8} r={cfg['r']:<4}blk={cfg['blocks']} "
              f"ratio={cfg['ratio']}  参{cfg['params']:,} MAC{cfg['macs']:,}  "
              f"best {mean:6.2f} (sd {sd:.2f})  末轮 {ml:6.2f}  "
              f"{[round(b,2) for b in bs]}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"pair": [A, B], "results": results}, f,
                      ensure_ascii=False, indent=1)
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
