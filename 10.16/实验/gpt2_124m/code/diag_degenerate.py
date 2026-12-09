# -*- coding: utf-8 -*-
"""机制归因：在 r>1 的检查点上做三组评估，判断"行参数"到底在帮忙还是拖累。

A. 原样（训练得到的所有参数）
B. 退化态：把所有随 r 的行参数复位到恒等（row_emb/bq/bk/bv/n1g/n2g/gate=0，Bp=1/r）
   —— 此时 r>1 模型在**数学上与 r=1 等价**，但共享权重是 r>1 自己训练出来的
C. 放大读出：gate ×2（看读出通道是否还有余量）

若 A < B：行参数有帮助；若 A ≈ B：行参数没被用起来；若 A > B：行参数有害。

用法: python3 diag_degenerate.py --ckpt /root/exp/ckpt/r4_full.pt
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpt2_matrix import build          # noqa: E402
from train_gpt2 import Shards, val_batches, T   # noqa: E402


@torch.no_grad()
def eval_loss(model, batches, dev, chunk=256):
    model.eval()
    tot, cnt = 0.0, 0
    for x, y in batches:
        x, y = x.to(dev), y.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s, c = model.loss(x, y, chunk=chunk, reduction="sum")
        tot += float(s)
        cnt += c
    return tot / cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", default="/root/data/fineweb10B")
    ap.add_argument("--val-shard", default="fineweb_val_000000.bin")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    dev = "cuda"
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    r = ck["r"]
    print(f"  检查点 {os.path.basename(args.ckpt)}  r={r}  step={ck.get('step')}")

    model = build(r=r).to(dev)
    model.load_state_dict(ck["model"])
    val = Shards([os.path.join(args.data_dir, args.val_shard)])
    vb = val_batches(args.seed, val)

    out = {"ckpt": os.path.basename(args.ckpt), "r": r, "step": ck.get("step")}

    la = eval_loss(model, vb, dev)
    d = model.row_diag(vb[0][0].to(dev))
    out.update({"loss_raw": la, "ppl_raw": float(torch.tensor(la).exp()),
                **{k: float(v) for k, v in d.items()}})
    print(f"  A 原样            loss {la:.4f}  ppl {torch.tensor(la).exp():.2f}  "
          f"行秩 {d['row_effrank']:.3f}  余弦 {d['row_cos']:.3f}")

    if r > 1:
        gate = model.gate.detach().clone()
        model.zero_rows()
        lb = eval_loss(model, vb, dev)
        out.update({"loss_degenerate": lb})
        print(f"  B 行参数退化      loss {lb:.4f}   Δ(A−B) {la - lb:+.4f}"
              f"  （负=行参数有害，正=有帮助）")

        # C. 恢复原权重，放大 gate 看读出通道余量
        model.load_state_dict(ck["model"])
        model.gate.mul_(2.0)
        lc = eval_loss(model, vb, dev)
        out.update({"loss_gate_x2": lc, "gate": gate.tolist()})
        print(f"  C gate×2          loss {lc:.4f}   Δ(A−C) {la - lc:+.4f}")

    with open("/root/exp/results/diag_" + os.path.basename(args.ckpt) + ".json", "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("  已写 diag json")


if __name__ == "__main__":
    main()
