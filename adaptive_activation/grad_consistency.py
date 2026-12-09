"""逐谐波测"梯度方向一致性"：低频到底是没梯度，还是梯度正负抵消？

consistency_n = || mean_k g_n^(k) || / mean_k || g_n^(k) ||
    ~1 -> 每个 batch 都往同一方向推（还有下降空间）
    ~0 -> 方向来回摆（已经在最优点附近）

用法：python grad_consistency.py configs/small_fourier16.json out/small_fourier16/ckpt.pt
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

from model import GPT, GPTConfig

HERE = os.path.dirname(os.path.abspath(__file__))


def make_batch(seed, n=4, T=256):
    data = np.memmap(os.path.join(HERE, "data", "train.bin"), dtype=np.uint16, mode="r")
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(data) - T - 1, size=n)
    x = torch.stack([torch.from_numpy(data[i:i + T].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + T].astype(np.int64)) for i in ix])
    return x, y


def collect(model, K=12):
    grads = {}
    for k in range(K):
        x, y = make_batch(1000 + k)
        model.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()
        for li, blk in enumerate(model.transformer.h):
            g = blk.mlp.act.phase.grad.detach().clone()
            grads.setdefault(li, []).append(g)
    return {li: torch.stack(v) for li, v in grads.items()}


def report(model, tag):
    g = collect(model)
    print(f"\n=== {tag} ===")
    print(f"{'layer':>5} {'n':>3} {'mean|g|':>10} {'|mean g|':>10} {'consist.':>9} {'mean|dphi|':>11}")
    for li in sorted(g):
        act = model.transformer.h[li].mlp.act
        G = g[li]                                   # (K, C, N)
        for n in range(act.coef.numel()):
            gn = G[:, :, n]
            m = gn.mean(0)                          # (C,)
            mean_abs = gn.abs().mean().item()
            # 逐通道：|E[g]| / E[|g|]，落在 [0,1]
            cons = (m.abs() / (gn.abs().mean(0) + 1e-12)).mean().item()
            ph = act.phase.detach()
            ph = ph.unsqueeze(0) if ph.dim() == 1 else ph
            dev = (ph[:, n] - act.phase0[n]).abs().mean().item()
            if li in (0, 3):
                print(f"{li:>5} {n + 1:>3} {mean_abs:>10.3e} {m.abs().mean():>10.3e} "
                      f"{cons:>9.3f} {dev:>11.4f}")


def main() -> None:
    cfg_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "configs", "small_fourier16.json")
    ck_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "out", "small_fourier16", "ckpt.pt")
    cfg = json.load(open(cfg_path, encoding="utf-8"))

    torch.manual_seed(1337)
    m0 = GPT(GPTConfig(**cfg["model"]))
    m0.eval()
    report(m0, "at initialization")

    m1 = GPT(GPTConfig(**cfg["model"]))
    m1.load_state_dict(torch.load(ck_path, map_location="cpu", weights_only=False)["model"], strict=False)
    m1.eval()
    report(m1, "after 3000 steps")


if __name__ == "__main__":
    main()
