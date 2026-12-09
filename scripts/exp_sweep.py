# -*- coding: utf-8 -*-
"""规模扫描：固定总参数预算，比较【向量 block】与【16x64 矩阵 block】的性价比。

为什么不用单点"等预算配对"（见 _design_budget.py / exp_matched.py）：
  std block 单块 197K 参数 / 213K MACs；matrix block 单块 49K 参数 / 110K MACs。
  两者代价比不同（参数 4x、FLOPs 1.9x），固定总预算时**无法同时在两个轴上对齐**。
  所以在多个预算点上各取"该预算下各自的最优配置"，画参数-准确率曲线，
  看谁的曲线更高 / 斜率更陡 —— 这才是"给定预算该买哪种 block"的正确问法。

用法:
  python exp_sweep.py --task senti --train-limit 2000 --seeds 0,1,2
  python exp_sweep.py --task senti --train-limit 0    --seeds 0
"""
import argparse
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from exp_controlled import StdModel, MatModel, n_params  # noqa
from exp_matched import run_one  # noqa
from cls_understanding import TASKS, build_vocab, encode  # noqa

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def macs_std(d, ratio):
    return 16 * d * d + 2 * ratio * d * d


def macs_mat(m, n, ratio):
    return m * n + (4 + 2 * ratio) * n * n


def build(kind, V, nc, r, blocks, ratio, dropout, max_len=136, d=128,
          shape=(16, 64)):
    if kind == "std":
        return StdModel(V, nc, d=d, n_heads=4, mlp_ratio=ratio, emb_rank=r,
                        dropout=dropout, max_len=max_len, n_blocks=blocks)
    return MatModel(V, nc, shape=shape, n_heads=8, emb_rank=r,
                    dropout=dropout, max_len=max_len, n_blocks=blocks,
                    mlp_ratio=ratio)


def _pcount_std(V, nc, r, b, ra, d, max_len=136):
    """解析式参数计数（与 StdModel 逐项对应，避免反复实例化）。"""
    blk = (4 * d * d + 3 * d) + (d * d + d) + \
        (d * int(d * ra) + int(d * ra)) + (int(d * ra) * d + d)
    return (V * r + r * d + max_len * d + d + (d * nc + nc) + b * blk)


def _pcount_mat(V, nc, r, b, ra, m=16, n=64, max_len=136):
    hid = int(n * ra)
    blk = 4 * (n * n + n) + (n * hid + hid) + (hid * n + n)
    return (V * r + r * m * n + max_len * m * n + m * n + (m * n * nc + nc)
            + b * blk)


def best_cfg(kind, V, nc, target, max_len=136, cands=None):
    """两步法：① 用解析式粗筛 (blocks, ratio, d)；② 对每个候选精确测参数量，
    再用闭式解出 emb_rank（参数随 r 线性：Δ = r*(V + feat)）。
    避免"解析式有常数偏差"和"逐点实例化太慢"两个问题。"""
    if cands is None:
        if kind == "std":
            cands = [(b, ra, d) for b in (1, 2, 3, 4, 5, 6, 8)
                     for ra in (2, 3, 4, 6, 8)
                     for d in (64, 80, 96, 112, 128, 160, 192, 224, 256)]
        else:
            cands = [(b, ra, 128) for b in (2, 3, 4, 5, 6, 8, 10, 12)
                     for ra in (2, 3, 4, 6, 8)]

    def count(dd, b, ra, r):
        return n_params(build(kind, V, nc, r, b, ra, 0.0, max_len, dd))

    out = None
    for b, ra, d in cands:
        dd = d if kind == "std" else 128
        feat = dd if kind == "std" else 16 * 64
        # 先按解析式挑一个近似的 r 做参考点
        approx = (_pcount_std(V, nc, 64, b, ra, dd, max_len) if kind == "std"
                  else _pcount_mat(V, nc, 64, b, ra, max_len=max_len))
        base = count(dd, b, ra, 4)          # r=4 时的精确参数量
        slope = V + feat                     # 每增加 1 维 r 增加的参数
        r_ideal = (target - base) / slope + 4
        for r in {max(4, int(round(r_ideal))), max(4, int(r_ideal) // 2 * 2),
                  max(4, int(round(r_ideal)) // 2 * 2 + 2)}:
            if r < 16 or r > 256:            # 避免 r=9 / r=283 这种极端 embedding
                continue
            p = count(dd, b, ra, r)
            diff = abs(p - target)
            if out is None or diff < out[0]:
                out = (diff, dict(kind=kind, r=r, blocks=b, ratio=ra, params=p,
                                  d=dd,
                                  macs=(macs_std(dd, ra) * b + dd
                                        if kind == "std"
                                        else macs_mat(16, 64, ra) * b + 1024)))
    if out is None:      # 该预算在当前候选空间内不可达
        for b, ra, d in cands:
            dd = d if kind == "std" else 128
            for r in (16, 32, 64, 96, 128, 192, 256):
                p = count(dd, b, ra, r)
                diff = abs(p - target)
                if out is None or diff < out[0]:
                    out = (diff, dict(kind=kind, r=r, blocks=b, ratio=ra,
                                      params=p, d=dd,
                                      macs=(macs_std(dd, ra) * b + dd
                                            if kind == "std"
                                            else macs_mat(16, 64, ra) * b + 1024)))
    cfg = out[1]
    cfg["gap"] = (cfg["params"] - target) / target
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="senti")
    ap.add_argument("--train-limit", type=int, default=2000)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--scales", default="0.30,0.60,1.20,2.40",
                    help="总参数预算（M），逗号分隔")
    ap.add_argument("--out", default="")
    ap.add_argument("--label-smoothing", type=float, default=0.0)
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

    print(f"device={DEV} task={args.task} train={len(train_rows)} "
          f"val={len(val_rows)} test={len(test_rows)} vocab={V} "
          f"epochs={args.epochs} seeds={seeds}", flush=True)

    def enc(rows):
        X, Mk = encode([t for t, _ in rows], vocab, 128)
        return X, Mk, torch.tensor([y for _, y in rows])

    Xtr, Mtr, Ytr = enc(train_rows)
    Xva, Mva, Yva = enc(val_rows)
    Xte, Mte, Yte = enc(test_rows)

    print(f"\n各预算点的配置")
    print(f"{'预算':>7} {'kind':<8}{'blocks':>7}{'ratio':>6}{'d':>5}{'emb_r':>7}"
          f"{'总参数':>10}{'偏差':>8}{'MACs/tok':>10}")
    cfgs = {}
    for sc in scales:
        target = sc * 1e6
        for kind in ("std", "matrix"):
            c = best_cfg(kind, V, nc, target)
            cfgs[(sc, kind)] = c
            print(f"{sc:>7.2f} {kind:<8}{c['blocks']:>7}{c['ratio']:>6}{c['d']:>5}"
                  f"{c['r']:>7}{c['params']:>10,}{c['gap']*100:>7.2f}%"
                  f"{c['macs']:>10,}", flush=True)

    results = []
    for sc in scales:
        for kind in ("std", "matrix"):
            c = cfgs[(sc, kind)]
            for s in seeds:
                t0 = time.time()
                r = run_one(c, V, nc, Xtr, Mtr, Ytr, Xva, Mva, Yva,
                            Xte, Mte, Yte, s, args.epochs,
                            label_smoothing=args.label_smoothing)
                r.update(task=args.task, train_limit=args.train_limit,
                         scale=sc, secs=round(time.time() - t0, 1), d=c["d"])
                results.append(r)
                print(f"RESULT {json.dumps(r, ensure_ascii=False)}", flush=True)

    print("\n" + "=" * 92)
    print(f"规模扫描汇总  task={args.task} train={len(train_rows)} "
          f"epochs={args.epochs} seeds={seeds}")
    print("=" * 92)
    print(f"{'预算':>7} {'kind':<8}{'参数量':>10}{'MACs/tok':>10}"
          f"{'best均值':>10}{'sd':>6}{'末轮均值':>10}{'逐seed':>26}")
    for sc in scales:
        for kind in ("std", "matrix"):
            rs = [r for r in results if r["scale"] == sc and r["kind"] == kind]
            if not rs:
                continue
            bs = [r["test_best_acc"] * 100 for r in rs]
            ls = [r["test_last_acc"] * 100 for r in rs]
            mu = sum(bs) / len(bs)
            sd = (sum((b - mu) ** 2 for b in bs) / max(1, len(bs) - 1)) ** 0.5
            print(f"{sc:>7.2f} {kind:<8}{rs[0]['params']:>10,}{rs[0]['macs']:>10,}"
                  f"{mu:>10.2f}{sd:>6.2f}{sum(ls)/len(ls):>10.2f}"
                  f"{str([round(b,1) for b in bs]):>26}")
        a = [r["test_best_acc"] for r in results
             if r["scale"] == sc and r["kind"] == "std"]
        b = [r["test_best_acc"] for r in results
             if r["scale"] == sc and r["kind"] == "matrix"]
        if a and b:
            print(f"{'':>7} {'Δ(matrix-std)':<8}"
                  f"{(sum(b)/len(b)-sum(a)/len(a))*100:>+10.2f} pp")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"cfgs": {f"{k[0]}|{k[1]}": v for k, v in cfgs.items()},
                       "results": results}, f, ensure_ascii=False, indent=1)
        print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
