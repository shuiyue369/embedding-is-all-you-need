# -*- coding: utf-8 -*-
"""Plot the enwik8 replication (byte-level, 20M training bytes)."""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
STYLE = [
    ("enwik8_ffn_d196_h80", "#ff7f0e", "FFN control d196 hidden80, 804,580", "--"),
    ("enwik8_memory_n14_m175", "#2ca02c", "MemoryGPT n14 d196 m175 L4, 804,782", "-"),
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
    fig, ax = plt.subplots(figsize=(7.4, 4.6), dpi=150)
    for name, color, label, style in STYLE:
        steps, vals = load(os.path.join(BASE, "runs", name, "metrics.jsonl"))
        if not steps:
            continue
        ax.plot(steps, vals, color=color, lw=1.8, ls=style, marker="o", ms=3,
                label="%s - %.4f" % (label, min(vals)))
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("validation loss (nats/byte)")
    ax.set_title("enwik8 byte-level, first 20M training bytes, ~804k params")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out = os.path.join(BASE, "runs", "enwik8_compare.png")
    fig.savefig(out)
    print("saved", out)


if __name__ == "__main__":
    main()
