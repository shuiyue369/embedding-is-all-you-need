# -*- coding: utf-8 -*-
"""Summarise and plot the 4.1 self-observation experiment."""
import csv
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(BASE, "runs")

ARMS = [
    ("baseline", "base_4l128", 1337, "#222222", "--"),
    ("baseline", "base_4l128_s1338", 1338, "#222222", "--"),
    ("diag", "diag_s1337", 1337, "#7f7f7f", ":"),
    ("so_temp", "so_temp_s1337", 1337, "#1f77b4", "-"),
    ("so_temp", "so_temp_s1338", 1338, "#1f77b4", "-"),
    ("ctrl_temp", "ctrl_temp_s1337", 1337, "#ff7f0e", "-"),
    ("ctrl_temp", "ctrl_temp_s1338", 1338, "#ff7f0e", "-"),
    ("so_full", "so_full_s1337", 1337, "#2ca02c", "-"),
    ("so_full", "so_full_s1338", 1338, "#2ca02c", "-"),
    ("ctrl_dist", "ctrl_dist_s1337", 1337, "#8c564b", "-"),
    ("ctrl_rand", "ctrl_rand_s1337", 1337, "#9467bd", "-"),
]
LABEL = {"baseline": "baseline (SDPA)", "so_temp": "4.1 alpha(theta) only",
         "ctrl_temp": "per-head temperature (control)", "so_full": "4.1 alpha+beta*dist",
         "ctrl_dist": "per-head distance bias (control)", "diag": "manual attn, no correction",
         "ctrl_rand": "random-theta control"}


def load_log(run):
    p = os.path.join(RUNS, run, "log.csv")
    if not os.path.exists(p):
        return None
    rows = []
    with open(p, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                rows.append(dict(iter=int(r["iter"]), train=float(r["train_loss"]),
                                 val=float(r["val_loss"]), elapsed=float(r["elapsed_s"]),
                                 tok_s=float(r["tok_s"]), peak=float(r["peak_mem_gb"])))
            except (ValueError, KeyError):
                pass
    return rows


def load_json(run):
    p = os.path.join(RUNS, run, "config.json")
    if not os.path.exists(p):
        return {}
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def collect():
    table, curves = [], {}
    for arm, run, seed, color, ls in ARMS:
        rows = load_log(run)
        if not rows:
            print("missing", run)
            continue
        curves[run] = rows
        cfg = load_json(run)
        toks = [r["tok_s"] for r in rows if r["tok_s"] > 0]
        table.append(dict(arm=arm, run=run, seed=seed, iters=rows[-1]["iter"],
                          final=rows[-1]["val"], best=min(r["val"] for r in rows),
                          train=rows[-1]["train"], tok_s=float(np.median(toks)) if toks else 0.0,
                          peak=rows[-1]["peak"],
                          params=cfg.get("n_params"), self_obs=cfg.get("model", {}).get("self_obs")))
    return table, curves


def rescore():
    p = os.path.join(RUNS, "rescore.json")
    if not os.path.exists(p):
        return {}
    with open(p, encoding="utf-8") as f:
        return {z["run"]: z for z in json.load(f)}


def fmt_table(table, rc):
    print("%-14s %-18s %5s %8s %8s %8s %9s %7s" % (
        "arm", "run", "seed", "final", "best", "fixed", "tok/s", "peak"))
    print("-" * 88)
    for t in table:
        fixed = rc.get(t["run"], {}).get("last_val")
        print("%-14s %-18s %5d %8.4f %8.4f %8s %9.0f %7.2f" % (
            t["arm"], t["run"], t["seed"], t["final"], t["best"],
            ("%.4f" % fixed) if fixed is not None else "-", t["tok_s"], t["peak"]))
    print()
    base = {t["seed"]: rc.get("base_s%d" % t["seed"], {}).get("last_val") for t in table
            if t["arm"] == "baseline"}
    base_log = {t["seed"]: t["final"] for t in table if t["arm"] == "baseline"}
    print("paired deltas (negative = better than baseline seed):")
    for t in table:
        if t["arm"] == "baseline" or t["seed"] not in base:
            continue
        d_log = t["final"] - base_log[t["seed"]]
        f = rc.get(t["run"], {}).get("last_val")
        b = base[t["seed"]]
        d_fix = (f - b) if (f is not None and b is not None) else float("nan")
        print("  %-14s s%d  log delta %+.4f | fixed-val delta %+.4f" % (
            t["arm"], t["seed"], d_log, d_fix))
    print()
    # arm means
    for arm in ("so_temp", "ctrl_temp", "so_full", "ctrl_rand"):
        ds, dx = [], []
        for t in table:
            if t["arm"] != arm:
                continue
            ds.append(t["final"] - base_log[t["seed"]])
            f = rc.get(t["run"], {}).get("last_val")
            if f is not None and base.get(t["seed"]) is not None:
                dx.append(f - base[t["seed"]])
        if ds:
            print("  mean %-14s log delta %+.4f (range %.4f..%.4f) | fixed delta %+.4f" % (
                arm, np.mean(ds), min(ds), max(ds),
                np.mean(dx) if dx else float("nan")))


def plot_curves(curves, table):
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=150)
    ax = axes[0]
    for arm, run, seed, color, ls in ARMS:
        rows = curves.get(run)
        if not rows:
            continue
        xs = [r["iter"] for r in rows]
        ys = [r["val"] for r in rows]
        label = "%s s%d (%.4f)" % (LABEL[arm], seed, ys[-1])
        ax.plot(xs, ys, color=color, ls=ls, lw=1.5, alpha=0.85, label=label)
    ax.set_xlabel("iteration")
    ax.set_ylabel("val loss (training sampler)")
    ax.set_title("4.1 self-observation: validation curves")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=6.2, frameon=False, ncol=1, loc="upper right")

    ax = axes[1]
    rc = rescore()
    arms = ["baseline", "diag", "ctrl_temp", "so_temp", "so_full", "ctrl_dist", "ctrl_rand"]
    colors = {"baseline": "#222222", "diag": "#7f7f7f", "ctrl_temp": "#ff7f0e",
              "so_temp": "#1f77b4", "so_full": "#2ca02c", "ctrl_dist": "#8c564b",
              "ctrl_rand": "#9467bd"}
    for i, arm in enumerate(arms):
        vals = []
        for t in table:
            if t["arm"] != arm:
                continue
            v = rc.get(t["run"], {}).get("last_val")
            if v is not None:
                vals.append(v)
        if not vals:
            continue
        ax.bar(i, np.mean(vals), color=colors[arm], alpha=0.75, width=0.65)
        ax.scatter([i] * len(vals), vals, color="black", s=14, zorder=5)
        ax.text(i, np.mean(vals) + 0.0004, "%.4f" % np.mean(vals), ha="center", fontsize=7)
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels(["base", "manual", "temp\n(ctrl)", "4.1\nalpha",
                        "4.1\nalpha+beta", "dist\n(ctrl)", "rand\ntheta"], fontsize=7)
    ax.set_ylabel("fixed-val loss (200 batches)")
    ax.set_title("final checkpoint, identical val tokens")
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    out = os.path.join(RUNS, "4p1_curves.png")
    fig.savefig(out)
    print("saved", out)


def plot_diag(table):
    rc = rescore()
    if not rc:
        return
    runs = [r for r in ("base_s1337", "diag_s1337", "so_temp_s1337",
                          "ctrl_temp_s1337", "so_full_s1337", "ctrl_dist_s1337")
            if r in rc]
    # ---- alpha vs entropy, so_temp ----
    run = "so_temp_s1337"
    if run in rc and os.path.exists(os.path.join(RUNS, "%s_L0.npz" % run)):
        fig, axes = plt.subplots(1, 4, figsize=(14.0, 3.5), dpi=150)
        for li, ax in enumerate(axes):
            z = np.load(os.path.join(RUNS, "%s_L%d.npz" % (run, li)))
            a, e = z["alpha"], z["entropy"]
            af, ef = a.reshape(-1), e.reshape(-1)
            ax.hexbin(ef, af, gridsize=55, cmap="Blues", mincnt=1, bins="log")
            # binned mean
            qs = np.quantile(ef, np.linspace(0, 1, 9))
            qs[-1] += 1e-6
            xs, ys = [], []
            for j in range(8):
                m = (ef >= qs[j]) & (ef < qs[j + 1])
                if m.sum() > 10:
                    xs.append(ef[m].mean()); ys.append(af[m].mean())
            ax.plot(xs, ys, "r-o", ms=3, lw=1.4)
            r = np.corrcoef(ef, af)[0, 1]
            ax.set_title("L%d  r=%.3f  std=%.4f" % (li, r, af.std()), fontsize=8)
            ax.set_xlabel("row entropy (nats)")
            if li == 0:
                ax.set_ylabel("alpha (1 = baseline)")
            ax.grid(alpha=0.2)
        fig.suptitle("4.1 controller response: attention entropy -> alpha  (so_temp s1337, final)", fontsize=10)
        fig.tight_layout()
        out = os.path.join(RUNS, "4p1_alpha_entropy.png")
        fig.savefig(out)
        print("saved", out)

    # ---- entropy comparison ----
    if all(r in rc for r in runs):
        fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=150)
        width = 0.8 / len(runs)
        colors = {"base_s1337": "#222222", "diag_s1337": "#7f7f7f",
                  "so_temp_s1337": "#1f77b4", "ctrl_temp_s1337": "#ff7f0e",
                  "so_full_s1337": "#2ca02c", "ctrl_dist_s1337": "#8c564b"}
        for j, r in enumerate(runs):
            means = [np.mean(np.load(os.path.join(RUNS, "%s_L%d.npz" % (r, li)))["entropy"])
                     for li in range(4)]
            ax.bar(np.arange(4) + (j - (len(runs) - 1) / 2) * width, means, width,
                   color=colors[r], label=LABEL[r.split("_s")[0]] + " s1337")
        ax.set_xticks(range(4)); ax.set_xticklabels(["L0", "L1", "L2", "L3"])
        ax.set_ylabel("mean attention entropy (nats)")
        ax.set_title("attention sharpness after 3000 steps")
        ax.grid(alpha=0.25, axis="y")
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        out = os.path.join(RUNS, "4p1_entropy.png")
        fig.savefig(out)
        print("saved", out)

    # ---- controller summary ----
    print()
    print("controller diagnostics (final, fixed val batch):")
    for r in runs:
        if r not in rc:
            continue
        print(" ", r)
        for li, L in enumerate(rc[r].get("diag", {}).get("layers", [])):
            print("    L%d alpha mean %.4f | within-row std %.5f | entropy %.3f | beta %.4f" % (
                li, L["alpha_mean"], L["alpha_std_within"], L["entropy_mean"], L["beta_mean"]))


def main():
    table, curves = collect()
    rc = rescore()
    fmt_table(table, rc)
    plot_curves(curves, table)
    plot_diag(table)
    out = os.path.join(RUNS, "4p1_summary.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"table": table, "rescore": rc}, f, indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()
