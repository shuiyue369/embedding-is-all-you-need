# -*- coding: utf-8 -*-
"""用**与 eval_baseline.py 完全相同的协议**评测我们自己的检查点。

同一份 mm_val2.npy、同样的 block=128 切分、同样的 top-k 统计，
这样我们的数字才能和官方基线的 20.25 直接比。

用法:
    python eval_ours.py --ckpt ../ckpt/r4_26M.pt                 # 全量（GPU 快）
    python eval_ours.py --ckpt ../ckpt/r4_26M.pt --limit 20000 --dev cpu --threads 3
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
from smallmodel import SmallLM

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA = os.path.join(ROOT, "data")
VOCAB = 6400


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--dev", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--save", default="")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = ck["model"]
    # 从 state_dict 反推结构，避免猜错
    r = sd["row_emb"].shape[0]
    n_blocks = len([k for k in sd if k.endswith(".Wq.weight")])
    d = sd["tok.weight"].shape[1]
    heads = sd["blocks.0.Wq.weight"].shape[0] // 64 if False else 8
    kv = sd["blocks.0.Wk.weight"].shape[0] // 64
    hd = 64
    inter = sd["blocks.0.gate_proj.weight"].shape[0]
    readout = "res" if any("gate" in k for k in sd) else "mean"
    m = SmallLM(VOCAB, d=d, r=r, n_blocks=n_blocks, n_heads=heads, n_kv=kv,
                hd=hd, inter=inter, readout=readout).to(args.dev)
    m.load_state_dict(sd)
    m.eval()
    n_par = sum(p.numel() for p in m.parameters())
    print("  ckpt {}  step={}  r={} blocks={} d={} heads={} kv={} inter={} "
          "readout={}".format(os.path.basename(args.ckpt), ck.get("step", "?"),
                              r, n_blocks, d, heads, kv, inter, readout))
    print("  参数 {:,}   device={}".format(n_par, args.dev), flush=True)

    va = torch.as_tensor(np.load(os.path.join(DATA, "mm_val2.npy")), dtype=torch.long)
    if args.limit:
        va = va[: args.limit]
    n = (len(va) - 1) // args.block
    ce, a1, a5, nb = 0.0, 0, 0, 0
    with torch.no_grad():
        for s in range(0, n, args.batch):
            idx = [torch.arange(i * args.block, i * args.block + args.block + 1)
                   for i in range(s, min(s + args.batch, n))]
            xb = torch.stack([va[i] for i in idx]).to(args.dev)
            with torch.autocast("cuda", dtype=torch.bfloat16,
                                enabled=(args.dev == "cuda")):
                o = m(xb[:, :-1])
            y = xb[:, 1:]
            o = o.float()
            ce += float(F.cross_entropy(o.reshape(-1, VOCAB), y.reshape(-1),
                                        reduction="sum"))
            top = o.topk(5, dim=-1).indices
            a1 += int((top[..., 0] == y).sum())
            a5 += int((top == y[..., None]).any(-1).sum())
            nb += y.numel()
            if (s // args.batch) % 200 == 0:
                print("    {:,}/{:,} tokens  running ppl {:.3f}".format(
                    nb, n * args.block, math.exp(min(ce / max(1, nb), 20))), flush=True)

    res = {"model": args.tag or os.path.basename(args.ckpt), "params": n_par,
           "step": ck.get("step"), "r": r, "tokens": nb, "val_loss": ce / nb,
           "ppl": math.exp(min(ce / nb, 20)), "top1": a1 / nb, "top5": a5 / nb,
           "weights": m.weights(), "val_file": "mm_val2.npy", "limit": args.limit}
    print("\n  === 我们的模型 ===")
    print("  val_loss {:.4f}   ppl {:.2f}   top1 {:.2f}%   top5 {:.2f}%".format(
        res["val_loss"], res["ppl"], res["top1"] * 100, res["top5"] * 100))
    w = res["weights"]
    if r > 1:
        alpha, gamma = 1 - w[0], w[-1]
        beta = w[-2] + gamma
        print("  行权重 w = [{}]".format(", ".join("{:+.4f}".format(v) for v in w)))
        print("  α = 1 − w1 = {:.4f}   β = w3 + γ = {:.4f}   γ = w4 = {:.4f}".format(
            alpha, beta, gamma))
    if args.save:
        with open(args.save, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        print("  已保存 ->", args.save)


if __name__ == "__main__":
    main()
