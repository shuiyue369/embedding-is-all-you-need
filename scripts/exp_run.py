# -*- coding: utf-8 -*-
"""稳健的规模扫描 runner（针对本机 GPU 驱动不稳定做了防护）

本机实测：nvlddmkm 事件 ID 13/14/153（TDR / 驱动复位）会在训练中途触发
"CUDA error: an illegal memory access"，且【std 与 matrix 都会中招】——
所以那不是架构问题，也不是散热问题，是驱动层问题（详见 REVIEW.md §3.11）。

防护措施：
  1. 每完成一个 run 立即追加写 JSON（崩溃不丢进度，支持断点续跑）
  2. 每个 run 之间 torch.cuda.empty_cache()
  3. 可用 --batch 调小
  4. 单进程只跑少量 run，由外层反复调用（崩了重入即可）

用法:
  python exp_run.py --task senti --train-limit 2000 --seeds 0,1,2
  python exp_run.py --task lcqmc --train-limit 0 --seeds 0,1
"""
import argparse
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from exp_matched import run_one  # noqa
from cls_understanding import TASKS, build_vocab, encode  # noqa

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def macs_std(d, ratio):
    return 16 * d * d + 2 * ratio * d * d


def macs_mat(m, n, ratio):
    return m * n + (4 + 2 * ratio) * n * n


# 预筛好的配置（exp_sweep.best_cfg 在各自 vocab 下精确匹配总参数，
# 且 **std 与 matrix 强制同 block 数**，让"表示形状"成为唯一变量）
# 2k 协议用 blocks=4；全量协议用 blocks=3（两边一致）
CONFIGS = {
    # ---- senti 2k ----
    ("senti", 2000, 0.50, "std"): dict(r=153, blocks=4, ratio=2, d=64),
    ("senti", 2000, 0.50, "matrix"): dict(r=49, blocks=4, ratio=4, d=128),
    ("senti", 2000, 1.00, "std"): dict(r=158, blocks=4, ratio=4, d=112),
    ("senti", 2000, 1.00, "matrix"): dict(r=161, blocks=4, ratio=8, d=128),
    ("senti", 2000, 2.00, "std"): dict(r=199, blocks=4, ratio=3, d=192),
    # ---- senti 全量 ----
    ("senti", 0, 0.50, "std"): dict(r=96, blocks=3, ratio=3, d=80),
    ("senti", 0, 0.50, "matrix"): dict(r=65, blocks=3, ratio=2, d=128),
    ("senti", 0, 1.00, "std"): dict(r=114, blocks=3, ratio=2, d=160),
    ("senti", 0, 1.00, "matrix"): dict(r=153, blocks=3, ratio=8, d=128),
    ("senti", 0, 2.00, "std"): dict(r=138, blocks=3, ratio=8, d=160),
    # ---- lcqmc 2k ----
    ("lcqmc", 2000, 0.50, "std"): dict(r=42, blocks=4, ratio=2, d=112),
    ("lcqmc", 2000, 0.50, "matrix"): dict(r=82, blocks=4, ratio=2, d=128),
    ("lcqmc", 2000, 1.00, "std"): dict(r=171, blocks=4, ratio=3, d=128),
    ("lcqmc", 2000, 1.00, "matrix"): dict(r=215, blocks=4, ratio=6, d=128),
    ("lcqmc", 2000, 2.00, "std"): dict(r=100, blocks=4, ratio=4, d=192),
    # ---- lcqmc 全量 ----
    ("lcqmc", 0, 0.50, "std"): dict(r=149, blocks=3, ratio=3, d=64),
    ("lcqmc", 0, 0.50, "matrix"): dict(r=33, blocks=3, ratio=8, d=128),
    ("lcqmc", 0, 1.00, "std"): dict(r=217, blocks=3, ratio=6, d=96),
    ("lcqmc", 0, 1.00, "matrix"): dict(r=208, blocks=3, ratio=4, d=128),
    ("lcqmc", 0, 2.00, "std"): dict(r=170, blocks=3, ratio=8, d=160),
}


def load_done(path):
    if not os.path.exists(path):
        return []
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--train-limit", type=int, default=2000)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--scales", default="0.50,1.00")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-runs", type=int, default=4,
                    help="本次进程最多跑几个 run（驱动不稳，短进程更安全）")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    scales = [float(s) for s in args.scales.split(",")]
    loader, nc = TASKS[args.task][0], TASKS[args.task][1]
    train_rows, val_rows, test_rows = loader()
    if args.train_limit and len(train_rows) > args.train_limit:
        train_rows = train_rows[:args.train_limit]
    texts = []
    for t, _ in train_rows:
        texts.extend(t if isinstance(t, tuple) else [t])
    vocab = build_vocab(texts)
    V = len(vocab)

    def enc(rows):
        X, Mk = encode([t for t, _ in rows], vocab, 128)
        return X, Mk, torch.tensor([y for _, y in rows])

    Xtr, Mtr, Ytr = enc(train_rows)
    Xva, Mva, Yva = enc(val_rows)
    Xte, Mte, Yte = enc(test_rows)

    done = load_done(args.out)
    seen = {(d["task"], d["train_limit"], d["scale"], d["kind"], d["seed"])
            for d in done}
    print(f"device={DEV} task={args.task} train={len(train_rows)} vocab={V} "
          f"已有 {len(done)} 条结果", flush=True)

    todo = []
    for sc in scales:
        for kind in ("std", "matrix"):
            key = (args.task, args.train_limit, sc, kind)
            if key not in CONFIGS:
                print(f"  !! 无预筛配置 {key}", flush=True)
                continue
            c = dict(CONFIGS[key])
            c["kind"] = kind
            c["scale"] = sc
            feat = c["d"] if kind == "std" else 16 * 64
            c["macs"] = (macs_std(c["d"], c["ratio"]) * c["blocks"] + feat
                         if kind == "std"
                         else macs_mat(16, 64, c["ratio"]) * c["blocks"] + 1024)
            for s in seeds:
                if (args.task, args.train_limit, sc, kind, s) in seen:
                    continue
                todo.append((c, s))

    print(f"待跑 {len(todo)} 个 run，本次最多 {args.max_runs} 个", flush=True)
    for c, s in todo[:args.max_runs]:
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats() if DEV == "cuda" else None
        try:
            r = run_one(c, V, nc, Xtr, Mtr, Ytr, Xva, Mva, Yva, Xte, Mte, Yte,
                        s, args.epochs, batch=args.batch)
        except RuntimeError as e:
            print(f"CRASH {c['kind']} scale={c['scale']} seed={s}: "
                  f"{str(e)[:120]}", flush=True)
            raise
        r.update(task=args.task, train_limit=args.train_limit,
                 scale=c["scale"], secs=round(time.time() - t0, 1), d=c["d"])
        if DEV == "cuda":
            r["peak_MB"] = round(torch.cuda.max_memory_allocated() / 1e6, 1)
        done.append(r)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(done, f, ensure_ascii=False, indent=1)
        print(f"RESULT {json.dumps(r, ensure_ascii=False)}", flush=True)
        if DEV == "cuda":
            torch.cuda.empty_cache()
    print(f"DONE 本进程完成，累计 {len(done)} 条 -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
