# -*- coding: utf-8 -*-
"""汇总等预算对照实验结果 -> 表 + 图（results/controlled_*.png）

读取 exp_run.py 产出的 json，按 (task, train_limit, scale) 汇总
std vs matrix 的 test acc（best_state / 末轮）、参数量、MACs、显存、墙钟时间。
"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results")


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def sd(xs):
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5


def load_all():
    rows = []
    for f in sorted(glob.glob(os.path.join(RES, "sweep*.json"))):
        try:
            with open(f, encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception:
            continue
        for d in data:
            d["_src"] = os.path.basename(f)
            rows.append(d)
    # 去重：(task, train_limit, scale, kind, seed) 取最后一条
    seen = {}
    for d in rows:
        seen[(d["task"], d["train_limit"], d["scale"], d["kind"], d["seed"])] = d
    return list(seen.values())


def main():
    rows = load_all()
    if not rows:
        print("no results found")
        return
    keys = sorted({(d["task"], d["train_limit"], d["scale"]) for d in rows},
                  key=lambda k: (k[0], k[1], k[2]))
    print("=" * 108)
    print("等预算对照：std(向量) vs matrix(16x64 矩阵)")
    print("  · 同总参数（gap<0.1%）、同 block 数、emb_rank 各自优化  -> 表示形状是唯一变量")
    print("=" * 108)
    hdr = (f"{'task':<6}{'数据':>7}{'预算':>7}{'kind':<8}{'参数量':>10}"
           f"{'MACs':>10}{'显存MB':>9}{'秒':>7}{'best均值':>10}{'sd':>6}"
           f"{'末轮均值':>10}")
    print(hdr)
    print("-" * 108)
    table = {}
    for task, lim, sc in keys:
        line = []
        for kind in ("std", "matrix"):
            rs = [d for d in rows if d["task"] == task
                  and d["train_limit"] == lim and d["scale"] == sc
                  and d["kind"] == kind]
            if not rs:
                continue
            bs = [r["test_best_acc"] * 100 for r in rs]
            ls = [r["test_last_acc"] * 100 for r in rs]
            table[(task, lim, sc, kind)] = dict(
                params=rs[0]["params"], macs=rs[0]["macs"],
                best=mean(bs), sd=sd(bs), last=mean(ls), n=len(rs),
                peak=mean([r.get("peak_MB", 0) for r in rs]),
                secs=mean([r.get("secs", 0) for r in rs]))
            print(f"{task:<6}{('2k' if lim else '全量'):>7}{sc:>7.2f}{kind:<8}"
                  f"{rs[0]['params']:>10,}{rs[0]['macs']:>10,}"
                  f"{mean([r.get('peak_MB',0) for r in rs]):>9.0f}"
                  f"{mean([r.get('secs',0) for r in rs]):>7.0f}"
                  f"{mean(bs):>10.2f}{sd(bs):>6.2f}{mean(ls):>10.2f}")
        a = table.get((task, lim, sc, "std"))
        b = table.get((task, lim, sc, "matrix"))
        if a and b:
            print(f"{'':>6}{'':>7}{'':>7}Δ(matrix-std) best "
                  f"{b['best']-a['best']:+.2f}pp | 末轮 "
                  f"{b['last']-a['last']:+.2f}pp | MACs ×{b['macs']/a['macs']:.2f} "
                  f"| 墙钟 ×{b['secs']/max(a['secs'],1e-9):.2f} "
                  f"| 显存 ×{b['peak']/max(a['peak'],1e-9):.2f}")
            print("-" * 108)

    # ---- 画图 ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"(matplotlib 不可用，跳过画图: {e})")
        return

    for name, filt, title in (
            ("controlled_2k", lambda d: d["train_limit"] == 2000,
             "2k subset (train=2000)"),
            ("controlled_full", lambda d: d["train_limit"] == 0,
             "Full data")):
        sub = [d for d in rows if filt(d)]
        if not sub:
            continue
        tasks = sorted({d["task"] for d in sub})
        fig, axes = plt.subplots(1, len(tasks), figsize=(6.2 * len(tasks), 4.6),
                                 dpi=150, squeeze=False)
        for ax, task in zip(axes[0], tasks):
            for kind, color, mk in (("std", "#4C7FB8", "o"),
                                    ("matrix", "#D98841", "s")):
                pts = []
                for (t, lim, sc, k), v in table.items():
                    if t == task and k == kind and filt({"train_limit": lim}):
                        pts.append((v["params"] / 1e6, v["best"], v["sd"], v["n"]))
                pts.sort()
                if not pts:
                    continue
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                es = [p[2] for p in pts]
                ax.errorbar(xs, ys, yerr=es, marker=mk, color=color, lw=2,
                            capsize=4, label=f"{kind} ({pts[0][3]} seeds)")
                for x, y, sdv, n in pts:
                    ax.annotate(f"+-{sdv:.2f}", (x, y), fontsize=7,
                                xytext=(4, -10), textcoords="offset points")
            ax.set_xlabel("total parameters (M)")
            ax.set_ylabel("test accuracy (%)")
            ax.set_title(f"{title} - {task}")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=9)
        fig.suptitle("Equal-parameter / equal-depth: vector block vs 16x64 matrix block",
                     fontsize=13)
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        out = os.path.join(RES, f"{name}.png")
        fig.savefig(out)
        print(f"saved {out}")


if __name__ == "__main__":
    main()
