# -*- coding: utf-8 -*-
"""把官方 / r=4 / r=1 三个模型放在同一批文档上统一评测。

同一协议（官方口径）：单篇、BOS+EOS、补 pad 到 340、pad 位 ignore_index。
三套文档：
  val2000   留出集全部 2000 篇（headline 用这个）
  val200    留出集前 200 篇（与 train200 同规模，严格可比）
  train200  训练集前 200 篇（两边都训过）

用法: python eval_all.py [--threads 4]
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from smallmodel import SmallLM
from eval_official import official_forward, PAD, IGN, VOCAB

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA = os.path.join(ROOT, "data")


def load_official(dev):
    sd = torch.load(os.path.join(DATA, "pretrain_512.pth"),
                    map_location="cpu", weights_only=False)
    W = {k: v.to(dev).float() for k, v in sd.items()}
    return lambda ids: official_forward(ids, W), 25829888, "官方 pretrain_512"


def load_ours(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    s = ck["model"]
    r = s["row_emb"].shape[0]
    nb = len([k for k in s if k.endswith(".Wq.weight")])
    mb = any(k.endswith(".bg") for k in s)
    ro = "res" if "gate" in s else "mean"
    m = SmallLM(VOCAB, d=512, r=r, n_blocks=nb, n_heads=8, n_kv=2, hd=64,
                inter=1408, readout=ro, mlp_bias=mb).to(dev)
    m.load_state_dict(s)
    m.eval()
    n = sum(p.numel() for p in m.parameters())
    tag = "我们 r={}（step {}，{:.0f}M token）".format(
        r, ck.get("opt_step"), ck.get("opt_step", 0) * 87040 / 1e6)
    return lambda ids: m(ids), n, tag


def ppl_of(fwd, arr, n, dev, batch=25):
    ce = nb = 0
    with torch.no_grad():
        for s in range(0, n, batch):
            ids = torch.as_tensor(np.array(arr[s:s + batch]), dtype=torch.long).to(dev)
            lab = ids.clone()
            lab[ids == PAD] = IGN
            o = fwd(ids[:, :-1]).float()
            y = lab[:, 1:]
            ce += float(F.cross_entropy(o.reshape(-1, VOCAB), y.reshape(-1),
                                       ignore_index=IGN, reduction="sum"))
            nb += int((y != IGN).sum())
    return math.exp(min(ce / nb, 20)), nb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--dev", default="cpu")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    tr = np.load(os.path.join(DATA, "docs_mini.npy"), mmap_mode="r")
    fv = np.load(os.path.join(DATA, "docs_full_val.npy"))
    mv = np.load(os.path.join(DATA, "docs_mini_val.npy"))
    print("  文档: 训练见过 {:,} 篇；全量未见 {} 篇".format(len(tr), len(fv)), flush=True)

    models = []
    f, n, t = load_official(args.dev)
    models.append((t, n, f))
    r4 = os.path.join(ROOT, "ckpt", "frozen_r4_aligned_step1609.pt")
    if os.path.exists(r4):
        f, n, t = load_ours(r4, args.dev)
        models.append((t, n, f))
    r1 = os.path.join(ROOT, "ckpt", "r1_aligned.pt")
    if os.path.exists(r1):
        f, n, t = load_ours(r1, args.dev)
        models.append((t, n, f))

    sets = [("同域未见200", mv, 200), ("训练见过200", tr, 200), ("全量未见200", fv, 200)]
    rows = []
    for tag, npar, fwd in models:
        rec = {"model": tag, "params": npar}
        for name, arr, cnt in sets:
            t0 = time.time()
            p, nb = ppl_of(fwd, arr, cnt, args.dev)
            rec[name] = p
            rec[name + "_tok"] = nb
            print("  {:<34} {:<10} ppl {:>8.2f}  （{} token, {:.0f}s）".format(
                tag, name, p, nb, time.time() - t0), flush=True)
        rows.append(rec)
        print(flush=True)

    print("  === 汇总（ppl，越小越好）===")
    print("  {:<36}{:>12}{:>12}{:>12}{:>12}".format("模型", "参数量", "留出2000", "留出200", "训练200"))
    for r in rows:
        print("  {:<36}{:>12,}{:>13.2f}{:>13.2f}{:>13.2f}".format(
            r["model"], r["params"], r["同域未见200"], r["训练见过200"], r["全量未见200"]))

    out = os.path.join(DATA, "compare_fair.json")
    json.dump(rows, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n  已保存 ->", out)


if __name__ == "__main__":
    main()
