# -*- coding: utf-8 -*-
"""Live view: per-step training loss of the running seeds + validation curves of all runs."""

import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(BASE, "runs")


def rolling(values, window=25):
    if len(values) < window:
        window = max(1, len(values) // 3)
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


def read_train_csv():
    per_seed = {}
    path = os.path.join(RUNS, "live_train.csv")
    if not os.path.exists(path):
        return per_seed
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            per_seed.setdefault(row["seed"], []).append((int(row["step"]), float(row["train_loss"])))
    return per_seed


def read_val(name):
    path = os.path.join(RUNS, name, "metrics.jsonl")
    if not os.path.exists(path):
        return [], []
    steps, vals = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            steps.append(rec["step"])
            vals.append(rec["val_loss"])
    return steps, vals


def main():
    fig, (ax_t, ax_v) = plt.subplots(1, 2, figsize=(12.4, 4.6), dpi=150)

    train = read_train_csv()
    colors = {"1338": "#1f77b4", "1339": "#2ca02c", "1340": "#d62728"}
    for seed, pts in train.items():
        steps = [p[0] for p in pts]
        vals = [p[1] for p in pts]
        ax_t.plot(steps, vals, color=colors.get(seed, "gray"), alpha=0.18, lw=0.6)
        sm = rolling(vals, 25)
        ax_t.plot(steps[len(steps) - len(sm):], sm, color=colors.get(seed, "gray"),
                  lw=1.6, label="latent seed %s" % seed)
    ax_t.set_xlabel("step")
    ax_t.set_ylabel("training loss (rolling mean 25)")
    ax_t.set_title("live training loss (latent seeds, running)")
    ax_t.set_ylim(1.8, 4.6)
    ax_t.axvline(100, color="gray", ls=":", lw=1)
    ax_t.text(104, 4.45, "end of warmup", fontsize=7, color="gray")
    ax_t.grid(alpha=0.25)
    ax_t.legend(frameon=False, fontsize=8)

    groups = {
        "memory n8 (4 seeds)": (["enwik8_memory_n14_m175", "enwik8_memory_s1338",
                                 "enwik8_memory_s1339", "enwik8_memory_s1340"], "#d62728", 0.35),
        "FFN control (4 seeds)": (["enwik8_ffn_d196_h80", "enwik8_ffn_s1338",
                                   "enwik8_ffn_s1339", "enwik8_ffn_s1340"], "#ff7f0e", 0.45),
        "memory + latent": (["enwik8_memory_latent4", "enwik8_memory_latent4_s1338",
                             "enwik8_memory_latent4_s1339", "enwik8_memory_latent4_s1340"],
                            "#2ca02c", 1.0),
    }
    for label, (names, color, alpha) in groups.items():
        for i, name in enumerate(names):
            steps, vals = read_val(name)
            if not steps:
                continue
            ax_v.plot(steps, vals, color=color, alpha=alpha, lw=1.5 if alpha > 0.5 else 1.1,
                      marker="o", ms=2.5, label=label if i == 0 else None)
    ax_v.set_xlabel("step")
    ax_v.set_ylabel("validation loss (nats/byte)")
    ax_v.set_title("validation curves, enwik8 (latent seeds partial)")
    ax_v.set_ylim(1.9, 2.8)
    ax_v.set_xlim(200, 2050)
    ax_v.grid(alpha=0.25)
    ax_v.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    out = os.path.join(RUNS, "live.png")
    fig.savefig(out)
    print("saved", out)


if __name__ == "__main__":
    main()
