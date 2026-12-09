"""Aggregate training runs, print tables, and draw figures."""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"figure.dpi": 140, "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False})

ORDER = ["full", "sum_w2", "tok_w2", "sum_w1", "tok_w3", "sum_w0", "alt_w2"]
COLORS = {"full": "#333333", "sum_w2": "#1f77b4", "tok_w2": "#d62728",
          "sum_w1": "#17becf", "tok_w3": "#ff7f0e", "sum_w0": "#9467bd",
          "alt_w2": "#2ca02c"}


def load_runs(rundir):
    runs = []
    for path in sorted(glob.glob(os.path.join(rundir, "*.json"))):
        with open(path, "r", encoding="utf-8") as f:
            j = json.load(f)
        if "best_val" not in j:
            continue
        j["_file"] = os.path.basename(path)
        runs.append(j)
    return runs


def cfg_name(run):
    return run["name"]


def mean_std(vals):
    if len(vals) == 1:
        return float(vals[0]), 0.0
    return float(np.mean(vals)), float(np.std(vals, ddof=1))


def collect_curves(runs):
    curves = defaultdict(lambda: defaultdict(list))
    for r in runs:
        for d in r["val_curve"]:
            curves[cfg_name(r)][int(d["step"])].append(float(d["loss"]))
    out = {}
    for cfg, by_step in curves.items():
        steps = sorted(by_step)
        means = np.array([np.mean(by_step[s]) for s in steps])
        stds = np.array([np.std(by_step[s], ddof=1) if len(by_step[s]) > 1 else 0.0 for s in steps])
        out[cfg] = (np.array(steps), means, stds)
    return out


def attention_pairs_per_token(T, mode, g=5, W=2):
    ng = T // g
    if mode == "full":
        return (T + 1) / 2
    if mode == "token":
        coarse = (ng + 1) / 2
    else:
        coarse = ng * (ng + 1) / (2 * T)
    local = (ng * g * (g + 1) / 2 + g * g * sum(min(W - 1, j) for j in range(ng))) / T
    return coarse + local


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rundir", default="runs/final")
    ap.add_argument("--outdir", default="figures")
    ap.add_argument("--baseline", default="full")
    ap.add_argument("--title", default="tiny Shakespeare, 6 layers d=128, ctx 640")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    runs = load_runs(args.rundir)
    if not runs:
        raise SystemExit(f"no runs in {args.rundir}")

    groups = defaultdict(list)
    for r in runs:
        groups[cfg_name(r)].append(r)
    names = [n for n in ORDER if n in groups] + [n for n in groups if n not in ORDER]
    base = groups.get(args.baseline, [])
    base_best = mean_std([r["best_val"] for r in base]) if base else (float("nan"), float("nan"))
    base_final = mean_std([r["final_val"] for r in base]) if base else (float("nan"), float("nan"))
    base_pairs = base[0]["attention_pairs"] if base else 1.0
    base_flops = base[0]["flops_per_token"] if base else 1.0
    base_time = mean_std([r["step_time_ms_median"] for r in base])[0] if base else 1.0

    summary = {"baseline": args.baseline, "groups": {}}
    rows = []
    for name in names:
        rs = groups[name]
        best_m, best_s = mean_std([r["best_val"] for r in rs])
        fin_m, fin_s = mean_std([r["final_val"] for r in rs])
        time_m, time_s = mean_std([r["step_time_ms_median"] for r in rs])
        tps_m, tps_s = mean_std([r["tokens_per_s"] for r in rs])
        mem_m, _ = mean_std([r["peak_mem_mib"] for r in rs])
        pairs = rs[0]["attention_pairs"]
        flops = rs[0]["flops_per_token"]
        params = rs[0]["params"]
        train_last = float(np.mean([r["train_curve"][-1]["loss"] for r in rs]))
        row = {
            "name": name, "n_seeds": len(rs),
            "params": params,
            "train_loss_last": train_last,
            "generalization_gap": fin_m - train_last,
            "best_val_mean": best_m, "best_val_std": best_s,
            "final_val_mean": fin_m, "final_val_std": fin_s,
            "delta_best_vs_full": best_m - base_best[0] if base else None,
            "delta_final_vs_full": fin_m - base_final[0] if base else None,
            "ppl_best": float(np.exp(best_m)),
            "ppl_ratio_vs_full": float(np.exp(best_m - base_best[0])) if base else None,
            "step_ms_mean": time_m, "step_ms_std": time_s,
            "tokens_per_s_mean": tps_m, "tokens_per_s_std": tps_s,
            "peak_mem_mib_mean": mem_m,
            "attention_pairs": pairs,
            "attention_ratio_vs_full": pairs / base_pairs if base else None,
            "flops_per_token": flops,
            "flops_ratio_vs_full": flops / base_flops if base else None,
            "step_time_ratio_vs_full": time_m / base_time if base else None,
            "speedup_vs_full": base_time / time_m if base else None,
            "seeds": [{"seed": r["seed"], "best_val": r["best_val"],
                       "final_val": r["final_val"],
                       "step_ms": r["step_time_ms_median"],
                       "tokens_per_s": r["tokens_per_s"]} for r in sorted(rs, key=lambda x: x["seed"])],
        }
        summary["groups"][name] = row
        rows.append(row)

    with open(os.path.join(args.outdir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(args.outdir, "summary.csv"), "w", encoding="utf-8", newline="") as f:
        import csv
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for r in rows:
            writer.writerow({k: v for k, v in r.items() if k != "seeds"})

    header = ("config          seeds  params    best_val       dBest   final_val      ppl    "
              "ms/step  tok/s    memMiB  attn%   flops%  time%")
    print(header)
    print("-" * len(header))
    for r in rows:
        print(f"{r['name']:15s} {r['n_seeds']:5d} {r['params']:8d}  "
              f"{r['best_val_mean']:.4f}+-{r['best_val_std']:.4f}  "
              f"{r['delta_best_vs_full']:+.4f}  "
              f"{r['final_val_mean']:.4f}+-{r['final_val_std']:.4f}  "
              f"{r['ppl_best']:6.3f}  {r['step_ms_mean']:7.1f}  {r['tokens_per_s_mean']:7.0f}  "
              f"{r['peak_mem_mib_mean']:6.0f}  {100*r['attention_ratio_vs_full']:5.1f}%  "
              f"{100*r['flops_ratio_vs_full']:5.1f}%  {100*r['step_time_ratio_vs_full']:5.1f}%  "
              f"gap={r['generalization_gap']:+.3f}")

    curves = collect_curves(runs)
    snap_steps = [1000, 2000, 3000, 4000]
    snapshots = {}
    for name in names:
        if name not in curves:
            continue
        steps, means, _ = curves[name]
        snapshots[name] = {str(s): float(np.interp(s, steps, means)) for s in snap_steps}
    summary["val_snapshots"] = snapshots
    print("\nvalidation loss at selected steps")
    print("config          " + "  ".join(f"{s:>6d}" for s in snap_steps))
    for name in names:
        if name in snapshots:
            print(f"{name:15s} " + "  ".join(f"{snapshots[name][str(s)]:6.3f}" for s in snap_steps))
    with open(os.path.join(args.outdir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for name in names:
        if name not in curves:
            continue
        steps, means, stds = curves[name]
        ax.plot(steps, means, label=name, color=COLORS.get(name), lw=1.6)
        ax.fill_between(steps, means - stds, means + stds, color=COLORS.get(name), alpha=0.15, lw=0)
    ax.set_xlabel("training step")
    ax.set_ylabel("validation loss (nats/token)")
    ax.set_title(args.title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "val_curves.png"))
    plt.close(fig)

    # zoom without the collapsed W=0 variant
    zoom_names = [n for n in names if n != "sum_w0"]
    if len(zoom_names) < len(names):
        fig, ax = plt.subplots(figsize=(6.2, 3.8))
        for name in zoom_names:
            if name not in curves:
                continue
            steps, means, stds = curves[name]
            ax.plot(steps, means, label=name, color=COLORS.get(name), lw=1.6)
            ax.fill_between(steps, means - stds, means + stds, color=COLORS.get(name), alpha=0.15, lw=0)
        ax.set_xlabel("training step")
        ax.set_ylabel("validation loss (nats/token)")
        ax.set_title(args.title + " (zoom, W=0 omitted)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(args.outdir, "val_curves_zoom.png"))
        plt.close(fig)

    # val loss vs cumulative training time (median step time)
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for name in names:
        rs = groups[name]
        if not rs:
            continue
        max_len = min(len(r["val_curve"]) for r in rs)
        steps = np.array([d["step"] for d in rs[0]["val_curve"][:max_len]])
        losses = np.array([[d["loss"] for d in r["val_curve"][:max_len]] for r in rs])
        step_ms = np.mean([r["step_time_ms_median"] for r in rs])
        ax.plot(steps * step_ms / 1000, losses.mean(0), label=name, color=COLORS.get(name), lw=1.6)
        ax.fill_between(steps * step_ms / 1000,
                        losses.mean(0) - losses.std(0, ddof=1 if len(rs) > 1 else 0),
                        losses.mean(0) + losses.std(0, ddof=1 if len(rs) > 1 else 0),
                        color=COLORS.get(name), alpha=0.15, lw=0)
    ax.set_xlabel("training wall-clock (s, estimated from median step time)")
    ax.set_ylabel("validation loss")
    ax.set_title(args.title + " (equal wall-clock)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "val_vs_time.png"))
    plt.close(fig)

    # bar chart
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    xs = np.arange(len(rows))
    ax.bar(xs, [r["best_val_mean"] for r in rows], yerr=[r["best_val_std"] for r in rows],
           color=[COLORS.get(r["name"], "#888") for r in rows], width=0.65, capsize=3)
    lo = min(r["best_val_mean"] for r in rows)
    hi = max(r["best_val_mean"] for r in rows)
    for i, r in enumerate(rows):
        ax.text(i, r["best_val_mean"] + r["best_val_std"] + (hi - lo) * 0.03 + 0.0005,
                f"{r['best_val_mean']:.3f}", ha="center", fontsize=7)
    ax.set_xticks(xs)
    ax.set_xticklabels([r["name"] for r in rows], rotation=15)
    ax.set_ylabel("best validation loss")
    ax.set_ylim(lo - (hi - lo) * 0.10, hi + (hi - lo) * 0.22)
    ax.set_title(args.title)
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "best_val.png"))
    plt.close(fig)

    if len(zoom_names) < len(names):
        zrows = [r for r in rows if r["name"] != "sum_w0"]
        fig, ax = plt.subplots(figsize=(6.2, 3.4))
        xs = np.arange(len(zrows))
        ax.bar(xs, [r["best_val_mean"] for r in zrows], yerr=[r["best_val_std"] for r in zrows],
               color=[COLORS.get(r["name"], "#888") for r in zrows], width=0.6, capsize=3)
        lo = min(r["best_val_mean"] for r in zrows)
        hi = max(r["best_val_mean"] for r in zrows)
        for i, r in enumerate(zrows):
            ax.text(i, r["best_val_mean"] + r["best_val_std"] + (hi - lo) * 0.04 + 0.0003,
                    f"{r['best_val_mean']:.4f}", ha="center", fontsize=7)
        ax.set_xticks(xs)
        ax.set_xticklabels([r["name"] for r in zrows], rotation=15)
        ax.set_ylabel("best validation loss")
        ax.set_ylim(lo - (hi - lo) * 0.10, hi + (hi - lo) * 0.26)
        ax.set_title(args.title + " (zoom, W=0 omitted)")
        fig.tight_layout()
        fig.savefig(os.path.join(args.outdir, "best_val_zoom.png"))
        plt.close(fig)

    # trade-off: attention compute ratio vs quality
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for r in rows:
        x = 100 * r["attention_ratio_vs_full"]
        y = r["best_val_mean"]
        ax.scatter(x, y, s=46, color=COLORS.get(r["name"], "#888"), zorder=3)
        ax.annotate(r["name"], (x, y), textcoords="offset points", xytext=(6, 4), fontsize=7)
    ax.set_xlabel("attention query-key pairs (% of full attention)")
    ax.set_ylabel("best validation loss")
    ax.set_title("quality vs attention compute")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "tradeoff.png"))
    plt.close(fig)

    # compute ratios bar chart
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    xs = np.arange(len(rows))
    width = 0.27
    ax.bar(xs - width, [100 * r["attention_ratio_vs_full"] for r in rows], width,
           label="attention QK pairs", color="#1f77b4")
    ax.bar(xs, [100 * r["flops_ratio_vs_full"] for r in rows], width,
           label="model fwd FLOPs", color="#ff7f0e")
    ax.bar(xs + width, [100 * r["step_time_ratio_vs_full"] for r in rows], width,
           label="wall-clock / step", color="#7f7f7f")
    ax.axhline(100, color="#333", lw=0.8, ls="--")
    ax.set_xticks(xs)
    ax.set_xticklabels([r["name"] for r in rows], rotation=15)
    ax.set_ylabel("% of full-attention baseline")
    ax.set_title("compute and time relative to baseline")
    ax.legend(fontsize=7, ncol=3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "compute_bars.png"))
    plt.close(fig)

    # quality vs measured step time
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for r in rows:
        ax.scatter(r["step_ms_mean"], r["best_val_mean"], s=46,
                   color=COLORS.get(r["name"], "#888"), zorder=3)
        ax.annotate(r["name"], (r["step_ms_mean"], r["best_val_mean"]),
                    textcoords="offset points", xytext=(6, 4), fontsize=7)
    ax.set_xlabel("median training step time (ms)")
    ax.set_ylabel("best validation loss")
    ax.set_title("quality vs measured wall-clock per step")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "tradeoff_time.png"))
    plt.close(fig)

    # analytic scaling
    Ts = np.array([160, 320, 640, 960, 1280, 1920, 2560, 3840, 5120, 7680, 10240])
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    for mode, label, color in [("full", "full attention", "#333"),
                               ("token", "GHA token->summary + local W=2", "#d62728"),
                               ("summary", "GHA summary->summary + local W=2", "#1f77b4")]:
        ys = [attention_pairs_per_token(int(T), mode) for T in Ts]
        ax.plot(Ts, ys, marker="o", ms=3, label=label, color=color)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("sequence length T")
    ax.set_ylabel("attention pairs per token (one layer)")
    ax.set_title("analytic attention cost scaling (g=5)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "scaling.png"))
    plt.close(fig)

    print("\nwrote", os.path.join(args.outdir, "summary.json"))
    print("figures:", ", ".join(f for f in os.listdir(args.outdir) if f.endswith(".png")))


if __name__ == "__main__":
    main()