# -*- coding: utf-8 -*-
"""三口径评测：对任意检查点算 混合留出 / 纯中文留出 / 训练见过 的 ppl 与 top-1/5。

口径与训练期一致（官方协议）：每篇文档独立、BOS…EOS、pad 到 340、忽略 pad 位。
batch 只影响速度不影响结果（同一批文档、同一 pad 掩盖）。

用法:
  python eval_three_ways.py --ckpt ../ckpt/r4_round2.pt
  python eval_three_ways.py --ckpt ../ckpt/r4_round2.pt --limit 200   # 快速冒烟
"""
import argparse
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from smallmodel import SmallLM

VOCAB, PAD = 6400, 0
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.path.join(HERE, "..", "data"))

# 三套口径：名字 -> (文件, 取前 N 篇)
SETS = {
    "混合留出(960)": ("docs_full2_val.npy", 960),
    "混合留出全量(2000)": ("docs_full2_val.npy", 2000),
    "纯中文留出": ("docs_mini_val_zh.npy", None),
    "训练见过(200)": ("docs_full2.npy", 200),
}


def load(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    s = ck["model"]
    r = s["row_emb"].shape[0]
    nb = len([k for k in s if k.endswith(".Wq.weight")])
    m = SmallLM(VOCAB, d=512, r=r, n_blocks=nb, n_heads=8, n_kv=2, hd=64,
                inter=1408, readout="res" if "gate" in s else "mean",
                mlp_bias=any(k.endswith(".bg") for k in s)).to(dev)
    m.load_state_dict(s)
    m.eval()
    return m, ck, r


@torch.no_grad()
def evaluate(m, arr, dev, limit=None, batch=8):
    n = len(arr) if limit is None else min(limit, len(arr))
    ce_sum, tok, t1, t5 = 0.0, 0, 0, 0
    for s in range(0, n, batch):
        ids = torch.as_tensor(np.array(arr[s:s + batch]), dtype=torch.long).to(dev)
        lab = ids.clone()
        lab[ids == PAD] = -100
        logits = m(ids[:, :-1]).float()
        y = lab[:, 1:]
        ce_sum += F.cross_entropy(logits.reshape(-1, VOCAB), y.reshape(-1),
                                  ignore_index=-100, reduction="sum").item()
        mask = y != -100
        tok += int(mask.sum())
        pred = logits.argmax(-1)
        t1 += int((pred[mask] == y[mask]).sum())
        top5 = logits.topk(5, dim=-1).indices
        t5 += int((top5 == y.unsqueeze(-1)).any(-1)[mask].sum())
    ppl = math.exp(min(ce_sum / tok, 20))
    return {"n_docs": n, "n_tok": tok, "ppl": ppl,
            "top1": t1 / tok, "top5": t5 / tok}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--limit", type=int, default=None, help="每套只取前 N 篇（冒烟用）")
    ap.add_argument("--out", default=None, help="结果追加到该 jsonl")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m, ck, r = load(args.ckpt, dev)
    print("  ckpt={}  step={}  r={}  best_ppl={:.3f}".format(
        os.path.basename(args.ckpt), ck["opt_step"], r,
        math.exp(min(ck["best"], 20))), flush=True)

    print("  {:>20}{:>8}{:>10}{:>11}{:>10}{:>10}".format(
        "口径", "篇数", "token", "ppl", "top-1", "top-5"))
    rows = {}
    for name, (fn, lim) in SETS.items():
        p = os.path.join(DATA, fn)
        if not os.path.exists(p):
            print("  {:>20}  （缺文件 {}）".format(name, fn))
            continue
        arr = np.load(p, mmap_mode="r")
        use = lim
        if args.limit is not None:
            use = args.limit if use is None else min(use, args.limit)
        res = evaluate(m, arr, dev, limit=use)
        rows[name] = res
        print("  {:>20}{:>8}{:>10}{:>11.3f}{:>9.2f}%{:>9.2f}%".format(
            name, res["n_docs"], res["n_tok"], res["ppl"],
            res["top1"] * 100, res["top5"] * 100), flush=True)

    if args.out:
        rec = {"ckpt": os.path.basename(args.ckpt), "step": ck["opt_step"],
               "r": r, "results": rows}
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print("  追加写入", args.out)


if __name__ == "__main__":
    main()
