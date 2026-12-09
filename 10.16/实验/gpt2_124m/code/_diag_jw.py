# -*- coding: utf-8 -*-
"""在 r=4 的检查点上测：把跨行平均换成"每行只看自己"（对角 j 权重），loss 会不会变好。

若大幅变好 → 跨行平均是拖累；若几乎不变 → 平均不是主因，问题在别处。
用法: python3 _diag_jw.py --ckpt /root/exp/ckpt/r4_full.pt
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, "/root/exp/code")
from gpt2_matrix import build                       # noqa: E402
from train_gpt2 import Shards, val_batches          # noqa: E402


@torch.no_grad()
def eval_loss(model, batches, dev="cuda", chunk=256):
    model.eval()
    tot = cnt = 0.0
    for x, y in batches:
        x, y = x.to(dev), y.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s, c = model.loss(x, y, chunk=chunk, reduction="sum")
        tot += float(s)
        cnt += c
    return tot / cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/root/exp/ckpt/r4_full.pt")
    ap.add_argument("--data-dir", default="/root/data/fineweb10B")
    ap.add_argument("--val-shard", default="fineweb_val_000000.bin")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--nb", type=int, default=8)
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    r = ck["r"]
    sh = Shards([os.path.join(args.data_dir, args.val_shard)])
    vb = val_batches(1337, sh, n_batch=args.nb, bs=args.bs)

    m = build(r=r, jmix=True).to("cuda")
    m.load_state_dict(ck["model"], strict=False)   # jw 缺失 → 保持 0（均匀）

    print(f"  {os.path.basename(args.ckpt)}  r={r}  step={ck.get('step')}")
    la = eval_loss(m, vb)
    print(f"  A 均匀 j 权重（= 原版 ÷r）  loss {la:.4f}")

    with torch.no_grad():
        for b in m.blocks:
            H, rr, _ = b.attn.jw.shape
            b.attn.jw.zero_()
            for i in range(rr):
                b.attn.jw[:, i, i] = 12.0        # softmax → 近 one-hot，每行只看自己
    lb = eval_loss(m, vb)
    print(f"  B 对角 j 权重（每行只看自己） loss {lb:.4f}   Δ(A−B) {la - lb:+.4f}")

    # C: 均匀但行参数复位 → 与 diag_all 的退化值对照（确认加载正确）
    m2 = build(r=r).to("cuda")
    m2.load_state_dict(ck["model"])
    m2.zero_rows()
    lc = eval_loss(m2, vb)
    print(f"  C 行参数退化（参考）        loss {lc:.4f}")


if __name__ == "__main__":
    main()
