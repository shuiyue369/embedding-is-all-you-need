"""读 results/acts/S_*.pt，看零初始化样条残差到底学到了什么形状。"""

from __future__ import annotations

import csv
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ACTS = os.path.join(HERE, "results", "acts")
CSV = os.path.join(HERE, "results", "sweep.csv")

BASE = {"gelu": F.gelu, "relu": F.relu, "identity": lambda z: z, "tanh": torch.tanh}
LO, HI, H = -3.0, 3.0, 0.4


def residual(w: np.ndarray, x: np.ndarray) -> np.ndarray:
    t = (x - LO) / H
    idx = np.clip(np.floor(t), 0, len(w) - 2).astype(int)
    frac = t - idx
    return w[idx] * (1 - frac) + w[idx + 1] * frac


def r2_linear(y: np.ndarray, x: np.ndarray) -> float:
    A = np.stack([x, np.ones_like(x)], 1)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    return 1.0 - ((y - pred) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12)


def main() -> None:
    files = sorted(glob.glob(os.path.join(ACTS, "S_*.pt")))
    if not files:
        print("no act files")
        return

    x = np.linspace(LO, HI, 601)
    groups = {}
    rows = []
    for f in files:
        run_id = os.path.basename(f)[:-3]          # S_spline_gelu_0.0095_1337_3000
        parts = run_id.split("_")
        base, seed = parts[2], parts[4]
        layers = torch.load(f, map_location="cpu", weights_only=False)
        g0 = BASE[base](torch.tensor(x, dtype=torch.float32)).numpy()
        curves = [g0 + residual(b["params"]["w"].numpy().astype(np.float64), x.astype(np.float64))
                  for b in layers]
        l1 = np.mean([np.abs(b["params"]["w"].numpy()).sum() for b in layers])
        mx = np.max([np.abs(b["params"]["w"].numpy()).max() for b in layers])
        dev = np.max([np.abs(c - g0).max() for c in curves])
        r2 = float(np.mean([r2_linear(c, x) for c in curves]))
        groups.setdefault(base, []).append((seed, curves))
        rows.append((base, seed, l1, mx, dev, r2))

    fig, axes = plt.subplots(1, len(groups), figsize=(3.4 * len(groups), 3.0), dpi=150, sharey=True)
    if len(groups) == 1:
        axes = [axes]
    for ax, (base, runs) in zip(axes, sorted(groups.items())):
        g0 = BASE[base](torch.tensor(x, dtype=torch.float32)).numpy()
        ax.plot(x, g0, "k--", lw=1.4, label="g0 (init)")
        first = True
        for seed, curves in runs:
            for L, c in enumerate(curves):
                ax.plot(x, c, lw=0.9, alpha=0.75, label="learned" if first else None)
                first = False
        ax.set_title(base, fontsize=9)
        ax.set_xlabel("pre-activation")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("output")
    axes[0].legend(fontsize=6)
    fig.suptitle("zero-init spline residual, 3 seeds x 4 layers", fontsize=9)
    fig.tight_layout()
    out = os.path.join(HERE, "results", "spline_shapes.png")
    fig.savefig(out)
    print("wrote", out)

    print(f"\n{'base':10s}{'seed':>6}{'|w|1':>8}{'max|w|':>9}{'max|f-g0|':>11}{'R2':>8}")
    for base, seed, l1, mx, dev, r2 in sorted(rows):
        print(f"{base:10s}{seed:>6}{l1:8.3f}{mx:9.3f}{dev:11.4f}{r2:8.4f}")

    # 预激活分布（第一层 / 最后一层）
    print(f"\npre-activation (from sweep.csv 记录不可用时的占位)")


if __name__ == "__main__":
    main()
