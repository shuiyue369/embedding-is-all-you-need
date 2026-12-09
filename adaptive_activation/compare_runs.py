"""汇总 out/*/log.csv：表格 + 验证 loss 曲线图。

用法：
    <venv>\Scripts\python.exe compare_runs.py
输出：
    out/compare.csv, out/compare.png
"""

from __future__ import annotations

import csv
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")


def load_run(path: str):
    rows = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({k: float(v) for k, v in r.items()})
    cfg_path = os.path.join(os.path.dirname(path), "config.json")
    cfg = {}
    if os.path.exists(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)
    return rows, cfg


def main() -> None:
    runs = []
    for path in sorted(glob.glob(os.path.join(OUT, "*", "log.csv"))):
        name = os.path.basename(os.path.dirname(path))
        if name.startswith("_"):
            continue
        rows, cfg = load_run(path)
        if not rows:
            continue
        runs.append((name, rows, cfg))

    if not runs:
        print("no runs found")
        return

    print(f"{'run':<24}{'act':<16}{'params':>10}{'final val':>11}{'best val':>10}{'minutes':>9}")
    print("-" * 80)
    table = []
    for name, rows, cfg in runs:
        act = cfg.get("model", {}).get("act", "?")
        total = 0
        if cfg.get("model"):
            from model import GPT, GPTConfig
            total = GPT(GPTConfig(**cfg["model"])).num_parameters()
        best = min(r["val_loss"] for r in rows)
        final = rows[-1]["val_loss"]
        mins = rows[-1]["elapsed_s"] / 60
        table.append((name, act, total, final, best, mins))
        print(f"{name:<24}{act:<16}{total:>10,}{final:>11.4f}{best:>10.4f}{mins:>9.2f}")

    with open(os.path.join(OUT, "compare.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["run", "activation", "params", "final_val", "best_val", "minutes"])
        for row in sorted(table, key=lambda t: t[4]):
            w.writerow(row)

    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    for name, rows, cfg in runs:
        label = name.replace("small_", "")
        ax.plot([r["iter"] for r in rows], [r["val_loss"] for r in rows], label=label, lw=1.6)
    ax.set_xlabel("iteration")
    ax.set_ylabel("val loss")
    ax.set_title("Tiny Shakespeare, 4L/d=128 char GPT")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "compare.png"))
    print("\nwrote out/compare.png and out/compare.csv")


if __name__ == "__main__":
    main()
