"""通宵调度器：3 个 worker 进程并行跑，结果汇总进 results/sweep.csv。

阶段见文件末尾 main()。所有决策都基于已经落盘的 CSV，中断后重跑会自动跳过已完成任务。
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from collections import deque

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
WORKER = os.path.join(HERE, "worker.py")
TASKS = os.path.join(HERE, "results", "tasks")
CSV_PATH = os.path.join(HERE, "results", "sweep.csv")
FIELDS = ["run_id", "phase", "act", "lr", "seed", "steps", "warmup",
          "best_val", "diverged", "seconds"]

T0 = time.time()
BUDGET = float(os.environ.get("SWEEP_BUDGET_H", "6.0")) * 3600
NPROC = int(os.environ.get("SWEEP_NPROC", "3"))

ACTS = ["fourier_tanh", "fourier_gelu", "fourier_relu",
        "fourier_sigmoid", "fourier_silu", "fourier_leaky_relu"]


def budget_left() -> float:
    return BUDGET - (time.time() - T0)


def tid(t: dict) -> str:
    return f"{t['phase']}|{t['act']}|{float(t['lr']):g}|{t['seed']}|{t['steps']}|w{t['warmup']}"


def load_rows() -> list:
    if not os.path.exists(CSV_PATH):
        return []
    with open(CSV_PATH, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def append(row: dict) -> None:
    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
    new = not os.path.exists(CSV_PATH)
    with open(CSV_PATH, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def run_batch(tasks: list, label: str = "") -> list:
    """并发执行一批任务，返回结果行。"""
    os.makedirs(TASKS, exist_ok=True)
    done = {r["run_id"] for r in load_rows()}
    todo = [t for t in tasks if tid(t) not in done]
    if not todo:
        return []
    print(f"\n### {label}: {len(todo)} tasks, {NPROC} workers\n", flush=True)

    pending, running, rows = deque(todo), [], []
    while pending or running:
        while pending and len(running) < NPROC and budget_left() > 200:
            t = pending.popleft()
            p = subprocess.Popen(
                [PY, WORKER, t["phase"], t["act"], f"{float(t['lr']):g}",
                 str(t["seed"]), str(t["steps"]), str(t["warmup"])],
                cwd=HERE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            running.append((t, p, time.time()))
        if not running and (not pending or budget_left() <= 200):
            break                                   # 预算耗尽，收工
        time.sleep(1.5)
        for item in list(running):
            t, p, ts = item
            if p.poll() is None:
                if time.time() - ts > 3600:
                    p.kill()
                else:
                    continue
            running.remove(item)
            path = os.path.join(TASKS, tid(t).replace("|", "_") + ".json")
            if os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    row = json.load(f)
            else:
                row = {"run_id": tid(t), "phase": t["phase"], "act": t["act"], "lr": t["lr"],
                       "seed": t["seed"], "steps": t["steps"], "warmup": t["warmup"],
                       "best_val": float("inf"), "diverged": 1, "seconds": 0.0}
            append(row)
            rows.append(row)
            print(f"  {row['act']:18s} lr={float(row['lr']):<8.2e} s={row['seed']} "
                  f"best={float(row['best_val']):8.4f} div={row['diverged']} "
                  f"{float(row['seconds']):5.0f}s  [{budget_left()/3600:4.1f}h left]",
                  flush=True)
    return rows


def task(phase: str, act: str, lr: float, seed: int, steps: int, warmup: int = 100) -> dict:
    return {"phase": phase, "act": act, "lr": lr, "seed": seed, "steps": steps, "warmup": warmup}


def best_of(rows: list, key="best_val"):
    ok = [r for r in rows if int(r.get("diverged", 1)) == 0 and np.isfinite(float(r[key]))]
    return min(ok, key=lambda r: float(r[key])) if ok else None


def mean_by(rows: list, field: str) -> dict:
    agg = {}
    for r in rows:
        if int(r.get("diverged", 1)):
            continue
        agg.setdefault(r[field], []).append(float(r["best_val"]))
    return {k: (float(np.mean(v)), float(np.std(v)), len(v)) for k, v in agg.items()}


def main() -> None:
    print(f"budget {BUDGET/3600:.1f}h, {NPROC} workers", flush=True)

    # ---------------------------------------------------------------- A: LR 上限
    ladder = [1e-3, 1.5e-3, 2.2e-3, 3.2e-3, 4.6e-3, 6.6e-3, 9.5e-3, 1.35e-2, 1.9e-2, 2.7e-2]
    run_batch([task("A", "fourier_tanh", lr, 1337, 600) for lr in ladder], "A: LR ladder")
    while budget_left() > 2400:
        rows = [r for r in load_rows() if r["phase"] == "A"]
        if not rows:
            break
        top = max(rows, key=lambda r: float(r["lr"]))
        best_seen = min(float(r["best_val"]) for r in rows)
        if (int(top["diverged"]) or float(top["best_val"]) > best_seen + 0.03
                or float(top["lr"]) >= 0.15):
            break
        run_batch([task("A", "fourier_tanh", round(float(top["lr"]) * 1.45, 6), 1337, 600)],
                  "A: extend")

    rows = [r for r in load_rows() if r["phase"] == "A"]
    ok = sorted({float(r["lr"]) for r in rows
                 if int(r["diverged"]) == 0 and float(r["best_val"]) < 3.5})
    cands = ok[-3:] if ok else [1e-3]
    print(f"\n>>> stable LRs: {ok}\n>>> candidates: {cands}\n", flush=True)

    # ---------------------------------------------------------------- B: 完整 3000 步
    B_LRS = [1e-3, 2.2e-3, 4.6e-3, 9.5e-3, 1.35e-2]   # 3000 步的排序和 600 步不同，扫宽一点
    run_batch([task("B", "fourier_tanh", lr, 1337, 3000) for lr in B_LRS], "B: full LR scan")
    brow = [r for r in load_rows() if r["phase"] == "B"]
    good_b = sorted([r for r in brow if not int(r["diverged"])], key=lambda r: float(r["best_val"]))
    best_lr = float(good_b[0]["lr"]) if good_b else 1e-3
    second_lr = float(good_b[1]["lr"]) if len(good_b) > 1 else best_lr
    print(f"\n>>> best_lr={best_lr:g}  second_lr={second_lr:g}\n", flush=True)

    # ---------------------------------------------------------------- C: 基底 x seeds
    run_batch([task("C", act, best_lr, s, 3000) for act in ACTS for s in (1337, 1338, 1339)],
              "C: activations @ best lr")

    # ---------------------------------------------------------------- D: 次优 LR
    run_batch([task("D", act, second_lr, s, 3000) for act in ACTS for s in (1337, 1338)],
              "D: activations @ second lr")

    # ---------------------------------------------------------------- E: 更多种子
    rows = load_rows()
    agg = mean_by([r for r in rows if r["phase"] == "C"], "act")
    if agg:
        best_act = min(agg, key=lambda a: agg[a][0])
        print(f"\n>>> best_act={best_act} {agg[best_act]}\n", flush=True)
        run_batch([task("E", best_act, best_lr, s, 3000) for s in (1340, 1341)],
                  "E: extra seeds")

    # ---------------------------------------------------------------- F: 围绕最优 LR 细化
    rows = load_rows()
    agg = mean_by([r for r in rows if r["phase"] in ("C", "D", "E")], "act")
    if agg and budget_left() > 3600:
        top_acts = sorted(agg, key=lambda a: agg[a][0])[:2]
        fine = [best_lr * 0.7, best_lr * 1.3]
        run_batch([task("F", act, lr, s, 3000) for act in top_acts for lr in fine for s in (1337, 1338)],
                  "F: lr refinement")

    # ---------------------------------------------------------------- G: warmup
    if budget_left() > 2400:
        rows = load_rows()
        b = best_of([r for r in rows if r["phase"] in ("C", "D", "E", "F")])
        if b:
            run_batch([task("G", b["act"], float(b["lr"]), s, 3000, w)
                       for w in (50, 300) for s in (1337, 1338)], "G: warmup")

    # ---------------------------------------------------------------- H: 更长训练
    if budget_left() > 3000:
        rows = load_rows()
        b = best_of([r for r in rows if r["phase"] in ("C", "D", "E", "F")])
        if b:
            run_batch([task("H", b["act"], float(b["lr"]), s, 6000) for s in (1337, 1338)],
                      "H: 6000 steps")

    print(f"\nfinished in {(time.time()-T0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
