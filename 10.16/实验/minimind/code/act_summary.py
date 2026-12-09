# -*- coding: utf-8 -*-
"""汇总三次探针（docs_mini 适配 / docs_full2 未见数据 / tanh 恢复），出表 + 画学到的激活曲线。"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.abspath(os.path.join(HERE, "..", "results"))
STRAY = os.path.abspath(os.path.join(HERE, "..", "..", "results"))

def silu(x):
    return x / (1 + np.exp(-x))

def load(paths):
    rows = []
    for p in paths:
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8-sig") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    return rows

def curve(act, x, base="silu"):
    s = np.array(act["s"], float).ravel()[0]
    b = np.array(act["b"], float).ravel()[0]
    A = np.array(act["A"], float)
    B = np.array(act["B"], float)
    w = np.array(act["w"], float)
    if A.shape[0] != 1:
        A = A.mean(0); B = B.mean(0)
    else:
        A = A[0]; B = B[0]
    base_fn = silu if base == "silu" else np.tanh
    return base_fn(x) + s * x + b + sum(A[k] * np.sin(w[k] * x) + B[k] * np.cos(w[k] * x) for k in range(len(w)))

def main():
    rows = load([os.path.join(RES, "act_probe.jsonl")])
    seen = set()
    print("%-12s %-7s %8s %9s %9s %9s %8s" % ("tag", "variant", "params", "step0", "final", "delta", "tok"))
    for r in rows:
        if r["tag"] in seen:
            continue
        seen.add(r["tag"])
        print("%-12s %-7s %8d %9.4f %9.4f %+9.4f %7.1fM" % (
            r["tag"], r["variant"], r["trainable"], r["step0_val"], r["val"], r["delta"], r.get("tokens", 0) / 1e6))
    rec = [r for r in rows if r["tag"] == "recover_tanh"]
    if not rec:
        return
    r = rec[-1]
    x = np.linspace(-6, 4, 801)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.0))
    ax = axes[0]
    ax.plot(x, silu(x), "k--", lw=1.3, label="SiLU (target)")
    ax.plot(x, np.tanh(x), color="0.6", lw=1.0, label="tanh (start)")
    for i, a in enumerate(r["acts"]):
        ax.plot(x, curve(a, x, "tanh"), lw=1.0, alpha=.85, label="L%d" % i)
    ax.set_title("recovered activation: start=tanh, learn linear+4 sines")
    ax.legend(fontsize=7, ncol=2); ax.grid(alpha=.25); ax.set_xlabel("x"); ax.set_ylabel("a(x)")
    ax = axes[1]
    for i, a in enumerate(r["acts"]):
        ax.plot(x, curve(a, x, "tanh") - silu(x), lw=1.0, alpha=.85, label="L%d" % i)
    ax.axhline(0, color="k", lw=.8)
    ax.set_title("recovered a(x) - SiLU(x)")
    ax.grid(alpha=.25); ax.set_xlabel("x"); ax.set_ylabel("residual")
    plt.tight_layout()
    out = os.path.join(RES, "fig_act_recover.png")
    plt.savefig(out, dpi=130)
    print("saved", out)
    for i, a in enumerate(r["acts"]):
        s = np.array(a["s"], float).ravel()[0]
        A = np.abs(np.array(a["A"], float)).max()
        err = np.abs(curve(a, x, "tanh") - silu(x))
        err_all = err.mean()
        m = (x > -2) & (x < 2)
        print("  L%d  slope s=%+.3f  max|A|=%.3f  |a-SiLU| mean=%.3f  in[-2,2]=%.3f" % (
            i, s, A, err_all, err[m].mean()))

if __name__ == "__main__":
    main()
