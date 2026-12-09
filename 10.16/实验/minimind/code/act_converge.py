# -*- coding: utf-8 -*-
"""分析激活参数随训练步数的收敛：每 100 步的函数漂移。"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.abspath(os.path.join(HERE, "..", "results"))
GRID = np.linspace(-6, 4, 401)

def silu(x):
    return x / (1 + np.exp(-x))

def fn(act, x):
    s = np.array(act["s"], float).ravel()[0]
    b = np.array(act["b"], float).ravel()[0]
    A = np.array(act["A"], float)
    B = np.array(act["B"], float)
    w = np.array(act["w"], float)
    if A.shape[0] != 1:
        A = A.mean(0); B = B.mean(0)
    else:
        A = A[0]; B = B[0]
    return silu(x) + s * x + b + sum(A[k] * np.sin(w[k] * x) + B[k] * np.cos(w[k] * x) for k in range(len(w)))

def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "freeze_h4"
    rows = [json.loads(l) for l in open(os.path.join(RES, "act_dump.jsonl"), encoding="utf-8-sig") if l.strip()]
    rows = [r for r in rows if r["tag"] == tag]
    if not rows:
        print("no dumps"); return
    steps = [r["step"] for r in rows]
    final = rows[-1]["acts"]
    print("dumps: %d  步数范围 %d..%d" % (len(rows), steps[0], steps[-1]))
    print("%6s | %-28s | %-28s" % ("step", "与上一点的函数差 max|Δa|", "与终点的函数差 max|Δa|"))
    prev = None
    diffs_prev, diffs_final = [], []
    for r in rows:
        cur = r["acts"]
        d_fin = max(np.abs(fn(cur[i], GRID) - fn(final[i], GRID)).max() for i in range(len(cur)))
        d_pre = 0.0 if prev is None else max(np.abs(fn(cur[i], GRID) - fn(prev[i], GRID)).max() for i in range(len(cur)))
        diffs_final.append(d_fin); diffs_prev.append(d_pre)
        print("%6d | %28.5f | %28.5f" % (r["step"], d_pre, d_fin))
        prev = cur
    d = np.array(diffs_final)
    for thr in (0.05, 0.02, 0.01):
        idx = np.where(d < thr)[0]
        print("  首次进入 %.3f 以内: 第 %s 步%s" % (thr, steps[idx[0]] if len(idx) else "never",
              "" if not len(idx) else "（占全程 %.0f%%）" % (100.0 * steps[idx[0]] / steps[-1])))
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.semilogy(steps, np.maximum(d, 1e-6), "-o", ms=3, label="|a_t - a_final| (max over layers)")
    ax.semilogy(steps, np.maximum(np.array(diffs_prev), 1e-6), "-s", ms=3, alpha=.6, label="|a_t - a_(t-100)|")
    ax.set_xlabel("step"); ax.set_ylabel("max |Δ activation|"); ax.grid(alpha=.3, which="both")
    ax.legend(fontsize=8); ax.set_title("activation convergence (%s)" % tag)
    plt.tight_layout()
    out = os.path.join(RES, "fig_act_converge.png")
    plt.savefig(out, dpi=130)
    print("saved", out)

if __name__ == "__main__":
    main()
