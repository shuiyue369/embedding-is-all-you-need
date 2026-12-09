# -*- coding: utf-8 -*-
"""Summarise every run directory: config, params, best/final val, gap."""
import csv
import json
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(BASE, "runs")


def main():
    rows = []
    for name in sorted(os.listdir(RUNS)):
        d = os.path.join(RUNS, name)
        cfg_p = os.path.join(d, "config.json")
        log_p = os.path.join(d, "log.csv")
        if not (os.path.exists(cfg_p) and os.path.exists(log_p)):
            continue
        with open(cfg_p, encoding="utf-8") as f:
            cfg = json.load(f)
        m, t = cfg["model"], cfg["train"]
        pts = []
        with open(log_p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                try:
                    pts.append((int(r["iter"]), float(r["train_loss"]), float(r["val_loss"])))
                except (ValueError, KeyError):
                    continue
        if not pts:
            continue
        best = min(p[2] for p in pts)
        last = pts[-1]
        rows.append(dict(name=name, L=m["n_layer"], d=m["n_embd"], attn=m["attn_layers"],
                         mult=m.get("mlp_only_mult", 4), depth=m.get("mlp_only_depth", 1),
                         drop=t.get("dropout", 0.0), seed=t.get("seed", 0),
                         params=cfg["n_params"], best=best, final=last[2],
                         train=last[1], gap=last[2] - last[1], step=last[0]))

    hdr = "%-26s %2s %4s %4s %5s %5s %6s %10s %8s %8s %8s" % (
        "run", "L", "d", "attn", "mlph", "depth", "drop", "params", "best", "final", "gap")
    print(hdr)
    print("-" * len(hdr))
    for r in sorted(rows, key=lambda x: (x["L"], x["params"])):
        print("%-26s %2d %4d %4d %5d %5d %6.1f %10d %8.4f %8.4f %8.3f" % (
            r["name"], r["L"], r["d"], r["attn"], r["mult"], r["depth"], r["drop"],
            r["params"], r["best"], r["final"], r["gap"]))


if __name__ == "__main__":
    main()
