# -*- coding: utf-8 -*-
"""Plot val/train loss curves from runs/*/log.csv (English labels to avoid font issues)."""

import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
RUNS = [
    ("scalar_4l128", "scalar 4L/128 (0.83M)", "tab:blue"),
    ("matrix_4l64", "matrix 4L/64 (0.87M)", "tab:green"),
    ("matrix_4l128", "matrix 4L/128 (3.31M)", "tab:red"),
]


def load(name):
    path = os.path.join(BASE, "runs", name, "log.csv")
    if not os.path.exists(path):
        return None
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append((int(r["iter"]), float(r["train_loss"]), float(r["val_loss"])))
    return rows


def main():
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    for name, label, color in RUNS:
        rows = load(name)
        if not rows:
            print("missing:", name)
            continue
        it = [r[0] for r in rows]
        va = [r[2] for r in rows]
        tr = [r[1] for r in rows]
        ax.plot(it, va, color=color, lw=1.8, label=label + "  val")
        ax.plot(it, tr, color=color, lw=1.0, ls=":", alpha=0.6)
        best = min(rows, key=lambda r: r[2])
        ax.scatter([best[0]], [best[2]], color=color, s=18, zorder=5)
        print("%-16s final val %.4f | best val %.4f @ %d | final train %.4f"
              % (name, rows[-1][2], best[2], best[0], rows[-1][1]))
    ax.set_xlabel("iteration")
    ax.set_ylabel("loss (nats/char)")
    ax.set_title("Tiny Shakespeare, 3000 steps: 2x2-matrix parameters vs scalar baseline")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    ax.set_ylim(1.4, 4.4)
    fig.tight_layout()
    out = os.path.join(BASE, "runs", "compare_val.png")
    fig.savefig(out)
    print("saved", out)


if __name__ == "__main__":
    main()
