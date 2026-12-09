# -*- coding: utf-8 -*-
"""Left: how many attention layers do we need (same width/schedule).
Right: overfitting check (base train vs val, dropout-0.2 val)."""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(BASE, "runs")

SWEEP = [
    ("base_4l128",        "#1f77b4", "4/4 layers attend (0.83M)"),
    ("hyb_4l128_a3",      "#2ca02c", "3/4 layers attend (0.76M)"),
    ("hyb_4l128_a2",      "#9467bd", "2/4 layers attend (0.70M)"),
    ("hyb_4l128_a1",      "#ff7f0e", "1/4 layers attend (0.63M)"),
]


def load(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                rows.append((int(r["iter"]), float(r["train_loss"]), float(r["val_loss"])))
            except (ValueError, KeyError):
                pass
    return rows


def main():
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4), dpi=150)

    ax = axes[0]
    for name, color, label in SWEEP:
        p = os.path.join(RUNS, name, "log.csv")
        if not os.path.exists(p):
            continue
        rows = load(p)
        if not rows:
            continue
        xs = [r[0] for r in rows]
        ys = [r[2] for r in rows]
        best = min(ys)
        ax.plot(xs, ys, color=color, lw=1.8, label="%s — %.4f" % (label, best))
        i = ys.index(best)
        ax.scatter([xs[i]], [best], color=color, s=16, zorder=5)
    ax.set_xlabel("iteration")
    ax.set_ylabel("val loss")
    ax.set_title("attention depth ablation (3000 steps)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")

    ax = axes[1]
    rows = load(os.path.join(RUNS, "base_4l128", "log.csv"))
    if rows:
        xs = [r[0] for r in rows]
        tr = [r[1] for r in rows]
        va = [r[2] for r in rows]
        ax.plot(xs, tr, color="#1f77b4", lw=1.8, label="train (no dropout)")
        ax.plot(xs, va, color="#d62728", lw=1.8, label="val (no dropout)")
        ax.fill_between(xs, tr, va, color="#d62728", alpha=0.10, label="gap %.3f" % (va[-1] - tr[-1]))
        ax.annotate("gap %.3f" % (va[-1] - tr[-1]), (xs[-1], (tr[-1] + va[-1]) / 2),
                    textcoords="offset points", xytext=(-70, 0), fontsize=8, color="#d62728")
    p = os.path.join(RUNS, "base_4l128_dropout02", "log.csv")
    if os.path.exists(p):
        rows = load(p)
        ax.plot([r[0] for r in rows], [r[2] for r in rows], color="#8c564b", lw=1.6, ls="--",
                label="val (dropout 0.2)")
    ax.set_xlabel("iteration")
    ax.set_ylabel("loss")
    ax.set_title("overfitting check: base_4l128")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, frameon=False)

    fig.tight_layout()
    out = os.path.join(RUNS, "compare_val.png")
    fig.savefig(out)
    print("saved", out)


if __name__ == "__main__":
    main()
