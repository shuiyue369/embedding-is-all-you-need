# -*- coding: utf-8 -*-
"""官方 pretrain_512 在【与 eval_three_ways.py 完全相同的四套口径】上评测。

为什么需要：官方基线 12.76 是在 docs_mini_val_zh 上测的，但混合 2000 / 训练见过 200
这两套之前用的是第 1 轮的数据集（docs_full_val / docs_mini）。为了让三模型对比表
真正同集同口径，这里用官方模型把四套口径全部重跑一遍。

复用 eval_official.py 里手工实现的官方 Llama 前向（无需 transformers）。

用法: python eval_official_three.py [--out ../results/three_ways_official.jsonl]
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_official import official_forward

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA = os.path.join(ROOT, "data")
VOCAB, PAD, IGN = 6400, 0, -100

# 与 eval_three_ways.py 必须完全一致
SETS = {
    "混合留出(960)": ("docs_full2_val.npy", 960),
    "混合留出全量(2000)": ("docs_full2_val.npy", 2000),
    "纯中文留出": ("docs_mini_val_zh.npy", None),
    "训练见过(200)": ("docs_full2.npy", 200),
}


@torch.no_grad()
def evaluate(fwd, arr, dev, limit=None, batch=8):
    n = len(arr) if limit is None else min(limit, len(arr))
    ce, tok, t1, t5 = 0.0, 0, 0, 0
    for s in range(0, n, batch):
        ids = torch.as_tensor(np.asarray(arr[s:s + batch]), dtype=torch.long).to(dev)
        lab = ids.clone()
        lab[ids == PAD] = IGN
        o = fwd(ids[:, :-1]).float()
        y = lab[:, 1:]
        ce += float(F.cross_entropy(o.reshape(-1, VOCAB), y.reshape(-1),
                                    ignore_index=IGN, reduction="sum"))
        keep = y != IGN
        top = o.topk(5, dim=-1).indices
        t1 += int(((top[..., 0] == y) & keep).sum())
        t5 += int((((top == y[..., None]).any(-1)) & keep).sum())
        tok += int(keep.sum())
    return {"n_docs": n, "n_tok": tok, "ppl": math.exp(min(ce / tok, 20)),
            "top1": t1 / tok, "top5": t5 / tok}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--dev", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    sd = torch.load(os.path.join(DATA, "pretrain_512.pth"),
                    map_location="cpu", weights_only=False)
    W = {k: v.to(args.dev).float() for k, v in sd.items()}
    fwd = lambda ids: official_forward(ids, W)
    print("  官方 pretrain_512 · 参数 25,829,888 · dev {}".format(args.dev), flush=True)

    rows = {}
    print("  {:>20}{:>8}{:>10}{:>11}{:>10}{:>10}".format(
        "口径", "篇数", "token", "ppl", "top-1", "top-5"))
    for name, (fn, lim) in SETS.items():
        p = os.path.join(DATA, fn)
        if not os.path.exists(p):
            print("  {:>20}  （缺文件 {}）".format(name, fn))
            continue
        arr = np.load(p, mmap_mode="r")
        res = evaluate(fwd, arr, args.dev, limit=lim)
        rows[name] = res
        print("  {:>20}{:>8}{:>10}{:>11.3f}{:>9.2f}%{:>9.2f}%".format(
            name, res["n_docs"], res["n_tok"], res["ppl"],
            res["top1"] * 100, res["top5"] * 100), flush=True)

    if args.out:
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(json.dumps({"ckpt": "pretrain_512.pth", "r": 1,
                                "results": rows}, ensure_ascii=False) + "\n")
        print("  追加写入", args.out)


if __name__ == "__main__":
    main()
