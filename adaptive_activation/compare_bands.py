"""对比 8 项 vs 16 项：每个频带承担了多少激活函数变化。

用法：
    python compare_bands.py out/small_fourier/ckpt.pt out/small_fourier16/ckpt.pt
输出：
    out/band_usage.png
"""

from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from spectral_analysis import analyse

BANDS = [(0, 4, "n1-4"), (4, 8, "n5-8"), (8, 12, "n9-12"), (12, 16, "n13-16"), (16, 32, "n17-32")]


def band_share(st, nlayer):
    out = []
    for layer in range(nlayer):
        s = st[layer]
        n = s["n_terms"]
        row = []
        for lo, hi, _ in BANDS:
            if lo >= n:
                row.append(0.0)
            else:
                row.append(100 * sum(s["share"][lo:min(hi, n)]))
        out.append(row)
    return np.array(out)          # (nlayer, nbands)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--out", default=os.path.join("out", "band_usage.png"))
    args = ap.parse_args()

    fig, axes = plt.subplots(1, len(args.ckpts), figsize=(4.6 * len(args.ckpts), 3.0),
                             dpi=150, sharey=True)
    if len(args.ckpts) == 1:
        axes = [axes]

    labels = [b[2] for b in BANDS]
    width = 0.8 / len(BANDS)
    for ax, path in zip(axes, args.ckpts):
        blob = torch.load(path, map_location="cpu", weights_only=False)
        st = analyse(blob["model"])
        nlayer = len(st)
        share = band_share(st, nlayer)
        x = np.arange(nlayer)
        for j, lab in enumerate(labels):
            ax.bar(x + j * width - 0.4 + width / 2, share[:, j], width, label=lab)
        name = os.path.basename(os.path.dirname(path))
        ax.set_title(f"{name}  (N={st[0]['n_terms']}, val={blob.get('best_val'):.3f})", fontsize=8)
        ax.set_xlabel("layer", fontsize=7)
        ax.set_xticks(x)
        ax.grid(alpha=0.25, axis="y")
        ax.tick_params(labelsize=7)
        if ax is axes[0]:
            ax.set_ylabel("% of total activation change", fontsize=7)
            ax.legend(fontsize=6, ncol=2)

    fig.suptitle("band usage by depth: where the phase budget goes", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), args.out))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
