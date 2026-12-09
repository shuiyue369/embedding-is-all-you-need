"""sweep.csv 的可视化：LR 曲线 + 基底对比。"""

from __future__ import annotations

import csv
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(HERE, "results", "sweep.csv")


def load():
    rows = []
    with open(CSV_PATH, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({"phase": r["phase"], "act": r["act"], "lr": float(r["lr"]),
                         "seed": int(r["seed"]), "steps": int(r["steps"]),
                         "best": float(r["best_val"]), "div": int(r["diverged"])})
    return rows


def main() -> None:
    rows = load()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), dpi=150)

    # --- left: LR scan
    ax = axes[0]
    probe = sorted([r for r in rows if r["phase"] == "A"], key=lambda r: r["lr"])
    full = [r for r in rows if r["phase"] == "B"]
    if probe:
        ax.plot([r["lr"] for r in probe], [r["best"] for r in probe], "o-", ms=4,
                label="600-step probe", lw=1.4, color="C0")
    if full:
        bx = [r["lr"] for r in full if not r["div"]]
        by = [r["best"] for r in full if not r["div"]]
        dx = [r["lr"] for r in full if r["div"]]
        if bx:
            ax.plot(bx, by, "s-", ms=6, label="3000 steps", lw=1.8, color="C1")
        if dx:
            ax.scatter(dx, [4.0] * len(dx), marker="x", color="red", label="diverged", zorder=5)
    ax.set_xscale("log")
    ax.set_xlabel("learning rate")
    ax.set_ylabel("best val loss")
    ax.set_title("LR scan (fourier_tanh)", fontsize=9)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)

    # --- right: activations
    ax = axes[1]
    acts = defaultdict(list)
    for r in rows:
        if r["phase"] in ("C", "D", "E") and not r["div"]:
            acts[r["act"]].append(r["best"])
    if acts:
        names = sorted(acts, key=lambda a: np.mean(acts[a]))
        vals = [np.mean(acts[a]) for a in names]
        errs = [np.std(acts[a]) for a in names]
        ax.barh(range(len(names)), vals, xerr=errs, color="C2", alpha=0.8, height=0.6)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels([n.replace("fourier_", "") for n in names], fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel("best val (mean ± std)")
        ax.set_title("base activation", fontsize=9)
        ax.grid(alpha=0.3, axis="x")
        for i, v in enumerate(vals):
            ax.text(v, i, f" {v:.3f}", va="center", fontsize=7)

    fig.tight_layout()
    out = os.path.join(HERE, "results", "sweep_summary.png")
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
