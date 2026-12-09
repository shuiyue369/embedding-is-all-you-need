# -*- coding: utf-8 -*-
"""Final 1500-step readout of the 4.1 self-observation experiment.

Absolute / delta numbers come from paired_eval.json (all checkpoints scored on
the same 200 fixed val batches, paired per-batch differences).
Mechanism numbers come from rescore.json + the per-row npz dumps.
"""
import csv
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(BASE, "runs")

ARMS = [
    ("baseline",  "base_4l128",       1337, "SDPA baseline",              "#222222", "--"),
    ("diag",      "diag_r1500",       1337, "manual attn, no correction", "#7f7f7f", ":"),
    ("ctrl_temp", "ctrl_temp_r1500",  1337, "per-head temperature",       "#ff7f0e", "-"),
    ("ctrl_rand", "ctrl_rand_r1500",  1337, "random-theta control",       "#9467bd", "-"),
    ("ctrl_dist", "ctrl_dist_r1500",  1337, "per-head distance bias",     "#8c564b", "-"),
    ("so_temp",   "so_temp_r1500",    1337, "4.1 alpha(theta)",           "#1f77b4", "-"),
    ("so_full",   "so_full_r1500",    1337, "4.1 alpha+beta*dist",        "#2ca02c", "-"),
]
RUNMAP = {a: r for a, r, _, _, _, _ in ARMS}
COLOR = {a: c for a, _, _, _, c, _ in ARMS}
LABEL = {a: l for a, _, _, l, _, _ in ARMS}


def load_log(run):
    p = os.path.join(RUNS, run, "log.csv")
    if not os.path.exists(p):
        return []
    rows = []
    with open(p, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                rows.append(dict(iter=int(r["iter"]), train=float(r["train_loss"]),
                                 val=float(r["val_loss"]), tok_s=float(r["tok_s"]),
                                 peak=float(r["peak_mem_gb"])))
            except (ValueError, KeyError):
                pass
    return rows


def at(rows, it):
    if not rows or rows[-1]["iter"] < it - 1:
        return None
    cand = [r for r in rows if r["iter"] == it]
    if cand:
        return cand[0]["val"]
    prev = [r for r in rows if r["iter"] <= it]
    return prev[-1]["val"] if prev else None


def load_json(path, default=None):
    if not os.path.exists(path):
        return default if default is not None else {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_paired():
    return load_json(os.path.join(RUNS, "paired_eval.json"), {"losses": {}, "deltas": []})


def load_rescore():
    z = load_json(os.path.join(RUNS, "rescore.json"), [])
    return {x["run"]: x for x in z}


def delta(pe, a, b):
    for d in pe.get("deltas", []):
        if d["a"] == a and d["b"] == b:
            return d
    return None


def main():
    pe, rc = load_paired(), load_rescore()
    table = {}
    hdr = "%-10s %8s %8s %8s %8s %16s %7s %6s %6s" % (
        "arm", "val@500", "val@1000", "val@1500", "fixed", "d vs diag (mnat)", "tok/s", "peak", "params")
    print(hdr)
    print("-" * len(hdr))
    for arm, run, seed, label, color, ls in ARMS:
        rows = load_log(run)
        cfg = load_json(os.path.join(RUNS, run, "config.json"))
        toks = [r["tok_s"] for r in rows if r["tok_s"] > 0]
        losses = pe.get("losses", {}).get(run)
        fixed = float(np.mean(losses)) if losses else None
        d = delta(pe, run, "diag_r1500")
        table[arm] = dict(run=run, rows=rows, fixed=fixed, delta=d,
                          params=cfg.get("n_params"),
                          tok_s=float(np.median(toks)) if toks else None,
                          peak=rows[-1]["peak"] if rows else None)
        dtxt = ("%+.2f +/- %.2f" % (1000 * d["delta_nat"], 1000 * d["se_nat"])) if d else "-"
        print("%-10s %8s %8s %8s %8s %16s %7s %6s %6s" % (
            arm,
            "%.4f" % at(rows, 500) if at(rows, 500) else "-",
            "%.4f" % at(rows, 1000) if at(rows, 1000) else "-",
            "%.4f" % at(rows, 1500) if at(rows, 1500) else "-",
            "%.4f" % fixed if fixed is not None else "-",
            dtxt,
            "%.0f" % table[arm]["tok_s"] if table[arm]["tok_s"] else "-",
            "%.2f" % table[arm]["peak"] if table[arm]["peak"] else "-",
            table[arm]["params"] or "-"))

    print()
    print("key paired comparisons (200 batches, negative = first better):")
    pairs = [
        ("so_temp_r1500", "diag_r1500", "4.1 alpha vs no correction"),
        ("so_temp_r1500", "ctrl_temp_r1500", "4.1 alpha vs per-head temp"),
        ("so_temp_r1500", "ctrl_rand_r1500", "4.1 alpha vs random theta"),
        ("so_temp_r1500", "so_full_r1500", "alpha vs alpha+beta"),
        ("so_full_r1500", "diag_r1500", "alpha+beta vs no correction"),
        ("ctrl_dist_r1500", "diag_r1500", "distance bias vs no correction"),
        ("ctrl_temp_r1500", "diag_r1500", "per-head temp vs no correction"),
        ("ctrl_rand_r1500", "diag_r1500", "random theta vs no correction"),
    ]
    for a, b, name in pairs:
        d = delta(pe, a, b)
        if d:
            print("  %-42s %+7.2f mnat | SE %.2f | t %+.1f" % (
                name, 1000 * d["delta_nat"], 1000 * d["se_nat"], d["t"]))
    base1500 = at(table["baseline"]["rows"], 1500)
    if base1500 and at(table["diag"]["rows"], 1500):
        print("  %-42s %+7.2f mnat (training log)" % (
            "manual attn vs SDPA baseline @1500",
            1000 * (at(table["diag"]["rows"], 1500) - base1500)))

    # ---------------- curves + paired bars ----------------
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.6), dpi=150)
    ax = axes[0]
    diag_rows = table["diag"]["rows"]
    for arm in ("so_temp", "so_full", "ctrl_temp", "ctrl_rand", "ctrl_dist"):
        rows = table[arm]["rows"]
        if not rows or rows[-1]["iter"] < 1499:
            continue
        pts = []
        for r in rows:
            if r["iter"] in (500, 1000, 1499):
                dv = at(diag_rows, r["iter"])
                if dv is not None:
                    pts.append((r["iter"], r["val"] - dv))
        if pts:
            ax.plot([p[0] for p in pts], [1000 * p[1] for p in pts], color=COLOR[arm],
                    ls="-" if arm.startswith("so_") else "--", lw=1.8, marker="o", ms=5,
                    label=LABEL[arm])
    ax.axhline(0, color="#7f7f7f", lw=1.0, ls=":")
    ax.set_xlim(400, 1550)
    ax.set_xlabel("iteration (3000-step LR schedule, stopped at 1500)")
    ax.set_ylabel("val delta vs manual-attn control (mnat) ")
    ax.set_title("early gains do not survive: delta vs diag, training sampler")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=6.8, frameon=True, framealpha=0.92, loc="upper right")

    ax = axes[1]
    arms = ["ctrl_temp", "ctrl_rand", "ctrl_dist", "so_temp", "so_full"]
    ok = [a for a in arms if table[a]["delta"] is not None]
    vals = [1000 * table[a]["delta"]["delta_nat"] for a in ok]
    errs = [1000 * table[a]["delta"]["se_nat"] for a in ok]
    ax.bar(range(len(ok)), vals, yerr=errs, capsize=3,
           color=[COLOR[a] for a in ok], alpha=0.85, width=0.62)
    for i, a in enumerate(ok):
        v = vals[i]
        ax.text(i, v + (0.35 if v >= 0 else -0.75),
                "%+.2f" % v, ha="center", fontsize=8)
    ax.axhline(0, color="#222222", lw=0.9)
    ax.set_xticks(range(len(ok)))
    ax.set_xticklabels(ok, fontsize=7.5)
    ax.set_ylabel("fixed-val delta vs diag (mnat, negative = better)")
    ax.set_title("paired difference on 200 identical val batches")
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    out = os.path.join(RUNS, "4p1_1500_curves.png")
    fig.savefig(out)
    print("saved", out)

    # ---------------- alpha vs entropy ----------------
    run = "so_temp_r1500"
    npz = [os.path.join(RUNS, "%s_L%d.npz" % (run, li)) for li in range(4)]
    if all(os.path.exists(p) for p in npz):
        fig, axes2 = plt.subplots(1, 4, figsize=(14.2, 3.5), dpi=150)
        for li, ax in enumerate(axes2):
            z = np.load(npz[li])
            a, e = z["alpha"], z["entropy"]
            rs, zz = [], []
            for h in range(a.shape[1]):
                ah = a[:, h].reshape(-1)
                eh = e[:, h].reshape(-1)
                ah = (ah - ah.mean()) / (ah.std() + 1e-12)
                rs.append(float(np.corrcoef(eh, ah)[0, 1]))
                zz.append(np.stack([eh, ah], 1))
            zz = np.concatenate(zz, 0)
            ax.hexbin(zz[:, 0], zz[:, 1], gridsize=55, cmap="Blues", mincnt=1, bins="log")
            qs = np.quantile(zz[:, 0], np.linspace(0, 1, 9)); qs[-1] += 1e-6
            xs, ys = [], []
            for j in range(8):
                m = (zz[:, 0] >= qs[j]) & (zz[:, 0] < qs[j + 1])
                if m.sum() > 10:
                    xs.append(zz[m, 0].mean()); ys.append(zz[m, 1].mean())
            ax.plot(xs, ys, "r-o", ms=3, lw=1.4)
            ax.set_title("L%d  mean per-head r=%.3f" % (li, float(np.mean(rs))), fontsize=8)
            ax.set_xlabel("pre-correction row entropy (nats)")
            if li == 0:
                ax.set_ylabel("alpha (z-scored within head)")
            ax.grid(alpha=0.2)
        fig.suptitle("4.1 controller response: alpha shrinks the entropy range (so_temp, 1500 steps)", fontsize=10)
        fig.tight_layout()
        out2 = os.path.join(RUNS, "4p1_1500_alpha.png")
        fig.savefig(out2)
        print("saved", out2)

    # ---------------- post-correction entropy ----------------
    ents = {}
    for arm in ("diag", "ctrl_temp", "so_temp", "so_full", "ctrl_dist", "ctrl_rand"):
        vals = []
        for li in range(4):
            p = os.path.join(RUNS, "%s_L%d.npz" % (RUNMAP[arm], li))
            if os.path.exists(p):
                z = np.load(p)
                vals.append(float(np.mean(z["entropy_post"] if "entropy_post" in z else z["entropy"])))
        if vals:
            ents[arm] = vals
    if ents:
        fig, ax = plt.subplots(figsize=(7.6, 3.9), dpi=150)
        width = 0.82 / len(ents)
        for j, (arm, vals) in enumerate(ents.items()):
            ax.bar(np.arange(len(vals)) + (j - (len(ents) - 1) / 2) * width, vals, width,
                   color=COLOR[arm], label=arm)
        ax.set_xticks(range(4)); ax.set_xticklabels(["L0", "L1", "L2", "L3"])
        ax.set_ylabel("mean final attention entropy (nats)")
        ax.set_title("post-correction attention sharpness at 1500 steps")
        ax.grid(alpha=0.25, axis="y"); ax.legend(fontsize=6.8, frameon=False, ncol=2)
        fig.tight_layout()
        out3 = os.path.join(RUNS, "4p1_1500_entropy.png")
        fig.savefig(out3)
        print("saved", out3)

    # ---------------- controller summary ----------------
    print()
    print("controller summary (fixed val batch, last.pt):")
    ctrl = {}
    for arm in ("diag", "ctrl_temp", "ctrl_rand", "ctrl_dist", "so_temp", "so_full"):
        r = rc.get(RUNMAP[arm], {})
        if not r.get("diag"):
            continue
        ctrl[arm] = []
        print(" ", arm)
        for L in r["diag"]["layers"]:
            z = np.load(os.path.join(RUNS, "%s_L%d.npz" % (RUNMAP[arm], L["layer"])))
            alpha, ent, post = z["alpha"], z["entropy"], z["entropy_post"]
            rs = []
            for h in range(alpha.shape[1]):
                ah = alpha[:, h].reshape(-1)
                rs.append(0.0 if ah.std() < 1e-12 else
                          float(np.corrcoef(ent[:, h].reshape(-1), ah)[0, 1]))
            row = dict(layer=L["layer"], alpha=float(alpha.mean()),
                       alpha_within_std=float(np.mean(alpha.std(axis=2))),
                       r_entropy=float(np.mean(rs)), ent_pre=float(ent.mean()),
                       ent_post=float(post.mean()), beta=float(z["beta_mean"].mean()))
            ctrl[arm].append(row)
            print("    L%d alpha %.4f (within std %.5f) | r %.3f | ent %.3f -> %.3f | beta %+.4f" % (
                row["layer"], row["alpha"], row["alpha_within_std"], row["r_entropy"],
                row["ent_pre"], row["ent_post"], row["beta"]))

    outj = os.path.join(RUNS, "4p1_1500_summary.json")
    with open(outj, "w", encoding="utf-8") as f:
        json.dump({"table": {k: {kk: vv for kk, vv in v.items() if kk != "rows"}
                             for k, v in table.items()},
                   "controller": ctrl}, f, indent=2)
    print("wrote", outj)


if __name__ == "__main__":
    main()
