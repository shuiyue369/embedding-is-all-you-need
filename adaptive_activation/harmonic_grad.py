"""逐谐波测量：相位梯度有多大、输入梯度增益有多大、实际相位移动了多少。

回答"高频是不是梯度更大所以动得多"。
"""

from __future__ import annotations

import json
import math
import os

import numpy as np
import torch

from model import GPT, GPTConfig

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = os.path.join(HERE, "configs", "small_fourier16.json")
CKPT = os.path.join(HERE, "out", "small_fourier16", "ckpt.pt")


def batch(n=4, T=256):
    data = np.memmap(os.path.join(HERE, "data", "train.bin"), dtype=np.uint16, mode="r")
    rng = np.random.default_rng(0)
    ix = rng.integers(0, len(data) - T - 1, size=n)
    x = torch.stack([torch.from_numpy(data[i:i + T].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + T].astype(np.int64)) for i in ix])
    return x, y


def measure(model, tag):
    x, y = batch()
    model.zero_grad(set_to_none=True)
    _, loss = model(x, y)
    loss.backward()

    print(f"\n=== {tag}  (loss={loss.item():.4f}) ===")
    print(f"{'layer':>5} {'n':>3} {'A_n':>8} {'omega':>7} {'A_n*w':>8} {'rms(dL/dphi)':>13} {'mean|dphi|':>11}")
    acts = [(i, b.mlp.act) for i, b in enumerate(model.transformer.h)]
    rows = []
    for li, act in acts:
        A = act.coef.detach()
        w = act.omega.detach()
        g = act.phase.grad
        dev = (act.phase.detach() - act.phase0).abs().mean(0) if act.phase.dim() == 2 else None
        for n in range(A.numel()):
            gn = g[:, n]
            rows.append((li, n + 1, float(A[n]), float(w[n]), float(A[n] * w[n]),
                         float(gn.pow(2).mean().sqrt()),
                         float(dev[n]) if dev is not None else float("nan")))
    for r in rows:
        if r[0] in (0, 3):
            print(f"{r[0]:>5} {r[1]:>3} {r[2]:>8.4f} {r[3]:>7.3f} {r[4]:>8.4f} {r[5]:>13.3e} {r[6]:>11.4f}")
    return rows


def main() -> None:
    cfg = json.load(open(CFG, encoding="utf-8"))
    torch.manual_seed(1337)

    m0 = GPT(GPTConfig(**cfg["model"]))
    m0.eval()
    r_init = measure(m0, "at initialization")

    m1 = GPT(GPTConfig(**cfg["model"]))
    m1.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=False)["model"], strict=False)
    m1.eval()
    r_done = measure(m1, "after 3000 steps (best ckpt)")

    print("\n=== 两边的比值（按层平均，n=1 为 1.0）===")
    print(f"{'layer':>5} {'metric':>16} " + " ".join(f"n{n:<3d}" for n in range(1, 17)))
    for li in range(4):
        for label, idx in (("rms(dL/dphi)", 5), ("mean|dphi|", 6), ("A_n*omega", 4), ("A_n", 2)):
            vals = [rr[idx] for rr in r_done if rr[0] == li]
            base = vals[0] if vals[0] else 1e-12
            print(f"{li:>5} {label:>16} " + " ".join(f"{v / base:>5.2f}" for v in vals))


if __name__ == "__main__":
    main()
