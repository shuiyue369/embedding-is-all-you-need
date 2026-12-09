# -*- coding: utf-8 -*-
"""对比从零训练的多条曲线（SiLU / 仿射对照 / 可学习正弦），出表 + 图。"""
import json, math, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.abspath(os.path.join(HERE, "..", "results"))

def main():
    p = os.path.join(RES, "act_train.jsonl")
    rows = [json.loads(l) for l in open(p, encoding="utf-8-sig") if l.strip()]
    keep = []
    for tag in ("silu_baseline", "affine_control", "sine_h1", "sine_h2", "sine_learn"):
        hit = [r for r in rows if r["tag"] == tag]
        if hit:
            keep.append(hit[-1])
    rows = keep
    for r in rows:
        print("%-15s %-6s params=%-10s act=%d" % (r["tag"], r["variant"], format(r["params"], ","), r["act_params"]))
    base = rows[0]
    tab = {r["tag"]: {round(e["tokens"] / 1e6): e for e in r["evals"]} for r in rows}
    toks = sorted(set.intersection(*[set(t.keys()) for t in tab.values()]))
    hdr = "%6s" % "tok" + "".join(" | %-26s" % r["tag"] for r in rows)
    print("\n" + hdr)
    for t in toks:
        line = "%5dM" % t
        for r in rows:
            e = tab[r["tag"]][t]
            line += " | %.4f / %6.2f / %5.2f%%" % (e["val"], e["ppl"], e["top1"] * 100)
        print(line)
    print("\n相对基线（最后一点）:")
    last = toks[-1]
    for r in rows[1:]:
        a, b = tab[base["tag"]][last], tab[r["tag"]][last]
        print("  %-15s dval %+0.4f   dppl %+0.2f (%+0.1f%%)   dtop1 %+0.2fpp" % (
            r["tag"], b["val"] - a["val"], b["ppl"] - a["ppl"],
            (b["ppl"] / a["ppl"] - 1) * 100, (b["top1"] - a["top1"]) * 100))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.0))
    for i, r in enumerate(rows):
        c = ("C0", "C2", "C7", "C1", "C4")[i % 5]
        xs = [e["tokens"] / 1e6 for e in r["evals"]]
        axes[0].plot(xs, [e["val"] for e in r["evals"]], "-o", ms=3, color=c, label=r["tag"])
        axes[1].plot(xs, [e["top1"] * 100 for e in r["evals"]], "-o", ms=3, color=c, label=r["tag"])
    axes[0].set_xlabel("tokens (M)"); axes[0].set_ylabel("val loss"); axes[0].grid(alpha=.25)
    axes[0].set_title("from scratch (4.6M params): val loss"); axes[0].legend(fontsize=8)
    axes[1].set_xlabel("tokens (M)"); axes[1].set_ylabel("top-1 (%)"); axes[1].grid(alpha=.25)
    axes[1].set_title("from scratch: top-1"); axes[1].legend(fontsize=8)
    plt.tight_layout()
    out = os.path.join(RES, "fig_act_train.png")
    plt.savefig(out, dpi=130)
    print("saved", out)
    for r in rows:
        if "acts" not in r:
            continue
        print("\n学到的参数 (%s):" % r["tag"])
        for i, s in enumerate(r["acts"]):
            if "A" in s:
                amp = [round((s["A"][0][k] ** 2 + s["B"][0][k] ** 2) ** 0.5, 4) for k in range(len(s["A"][0]))]
                print("  L%d s=%+0.3f b=%+0.3f 振幅%s" % (i, s["s"][0], s["b"][0], amp))
            else:
                print("  L%d s=%+0.3f b=%+0.3f" % (i, s["s"][0], s["b"][0]))

if __name__ == "__main__":
    main()
