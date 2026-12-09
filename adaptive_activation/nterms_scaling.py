"""项数 N 的边际收益：learnable vs frozen，外加 GELU/tanh 两条参考线。"""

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


def main() -> None:
    learn, frozen, ref = [], [], {}
    for d in sorted(glob.glob(os.path.join(OUT, "*"))):
        cfg_p = os.path.join(d, "config.json")
        log_p = os.path.join(d, "log.csv")
        if not (os.path.exists(cfg_p) and os.path.exists(log_p)):
            continue
        cfg = json.load(open(cfg_p, encoding="utf-8"))
        act = cfg["model"]["act"]
        kw = cfg["model"].get("act_kwargs", {})
        rows = list(csv.DictReader(open(log_p, encoding="utf-8")))
        best = min(float(r["val_loss"]) for r in rows)
        n = kw.get("n_terms")
        if act == "fourier_tanh" and n and kw.get("per_channel") is True:  # 只取逐通道版，共享版单列
            (frozen if kw.get("learnable") is False else learn).append((n, best))
        elif act in ("gelu", "tanh"):
            ref[act] = best

    learn.sort()
    frozen.sort()
    fig, ax = plt.subplots(figsize=(6, 3.6), dpi=150)
    ax.plot([p[0] for p in learn], [p[1] for p in learn], "o-", label="phases learnable", lw=1.8)
    if frozen:
        ax.plot([p[0] for p in frozen], [p[1] for p in frozen], "s--", label="phases frozen", lw=1.4)
    for name, v in ref.items():
        ax.axhline(v, ls=":", lw=1.2, label=f"{name} (native)")
    for n, v in learn:
        ax.annotate(f"{v:.4f}", (n, v), textcoords="offset points", xytext=(0, 6),
                    ha="center", fontsize=7)
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 4, 8, 16])
    ax.set_xticklabels(["2", "4", "8", "16"])
    ax.set_xlabel("number of Fourier terms N")
    ax.set_ylabel("best val loss")
    ax.set_title("returns on extra bandwidth (tanh, 4L/d=128)", fontsize=9)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "nterms_scaling.png"))
    print("wrote out/nterms_scaling.png")
    print("learnable:", learn)
    print("frozen   :", frozen)
    print("ref      :", ref)


if __name__ == "__main__":
    main()
