# -*- coding: utf-8 -*-
"""画 RBF（局部基）学到的激活：a(x) 与 8 个基函数。"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.abspath(os.path.join(HERE, "..", "results"))

def silu(x):
    return x / (1 + np.exp(-x))

def fn(a, x):
    mu = np.array(a["mu"], float)
    sg = np.array(a["sigma"], float)
    A = np.array(a["A"], float)
    return sum(A[k] * np.exp(-0.5 * ((x - mu[k]) / sg[k]) ** 2) for k in range(len(mu)))

def main():
    rows = [json.loads(l) for l in open(os.path.join(RES, "act_train.jsonl"), encoding="utf-8-sig") if l.strip()]
    hit = [r for r in rows if r.get("tag") == "rbf8"]
    if not hit:
        print("no rbf8 yet"); return
    r = hit[-1]
    print("rbf8: params %s act %d  final val %.4f" % (format(r["params"], ","), r["act_params"], r["evals"][-1]["val"]))
    x = np.linspace(-7, 5, 801)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.0))
    axes[0].plot(x, silu(x), "k--", lw=1.3, label="SiLU")
    for i, a in enumerate(r["acts"]):
        axes[0].plot(x, fn(a, x), lw=1.1, label="L%d" % i)
    axes[0].set_title("learned activation (local Gaussian basis)"); axes[0].legend(fontsize=8)
    axes[0].grid(alpha=.25); axes[0].set_xlabel("pre-activation x"); axes[0].set_ylabel("a(x)")
    a = r["acts"][0]
    mu = np.array(a["mu"], float); sg = np.array(a["sigma"], float); A = np.array(a["A"], float)
    for k in range(len(mu)):
        axes[1].plot(x, A[k] * np.exp(-0.5 * ((x - mu[k]) / sg[k]) ** 2), lw=1.0,
                     label="mu=%+.2f s=%.2f A=%+.2f" % (mu[k], sg[k], A[k]))
    axes[1].set_title("basis functions of layer 0 (each covers one band only)")
    axes[1].legend(fontsize=6, ncol=2); axes[1].grid(alpha=.25); axes[1].set_xlabel("x")
    plt.tight_layout()
    out = os.path.join(RES, "fig_act_rbf.png")
    plt.savefig(out, dpi=130)
    print("saved", out)
    for i, a in enumerate(r["acts"]):
        A = np.array(a["A"], float); mu = np.array(a["mu"], float)
        keep = np.abs(A) > 0.05
        print("  L%d  |A| 前三个 = %.2f %.2f %.2f | 有效项(>0.05) %d/8 | 中心 %s" % (
            i, *np.sort(np.abs(A))[::-1][:3], int(keep.sum()), np.round(mu[keep], 2).tolist()))

if __name__ == "__main__":
    main()
