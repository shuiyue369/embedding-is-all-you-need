# -*- coding: utf-8 -*-
"""Plot validation loss curves from runs/<name>/metrics.jsonl."""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
STYLE = [
    ("baseline", "#1f77b4", "BaselineGPT d128 FFN512, 804,096", "-"),
    ("memory", "#d62728", "MemoryGPT n8 d64 m196 L14, 800,862", "-"),
    ("control_d196_ffn104", "#ff7f0e", "FFN control d196 hidden104, 804,776", "--"),
    ("probe_n10_m125", "#9467bd", "n10 d100 m125 L14, 800,166 (1k)", ":"),
    ("memory_n14_L4", "#2ca02c", "MemoryGPT n14 d196 m199 L4, 804,738", "-"),
]


def load(path):
    steps, vals = [], []
    if not os.path.exists(path):
        return steps, vals
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            steps.append(rec["step"])
            vals.append(rec["val_loss"])
    return steps, vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(BASE, "runs", "compare_val.png"))
    args = ap.parse_args()
    fig, ax = plt.subplots(figsize=(7.8, 4.9), dpi=150)
    for name, color, label, style in STYLE:
        p = os.path.join(BASE, "runs", name, "metrics.jsonl")
        steps, vals = load(p)
        if not steps:
            continue
        ax.plot(steps, vals, color=color, lw=1.7, ls=style, marker="o", ms=3,
                label="%s - %.4f" % (label, min(vals)))
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("validation loss (nats/char)")
    ax.set_title("TinyShakespeare, block 64, ~804k parameters")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
