"""执行一个任务并把结果写成 JSON，供 dispatcher 汇总。"""

from __future__ import annotations

import json
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "tasks")


def main() -> None:
    # 位置参数，避免 Windows/PowerShell 的 JSON 引号问题
    phase, act, lr, seed, steps, warmup = sys.argv[1:7]
    task = {"phase": phase, "act": act, "lr": float(lr), "seed": int(seed),
            "steps": int(steps), "warmup": int(warmup)}
    os.makedirs(OUT, exist_ok=True)
    try:
        from sweep_core import run_task
        row = run_task(task)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        rid = "{}|{}|{}|{}|{}".format(task.get("phase"), task.get("act"),
                                       format(float(task.get("lr", 0)), "g"),
                                       task.get("seed"), task.get("steps"))
        row = {"run_id": rid, "phase": task.get("phase"), "act": task.get("act"),
               "lr": task.get("lr"), "seed": task.get("seed"), "steps": task.get("steps"),
               "warmup": task.get("warmup"), "best_val": float("inf"), "diverged": 1,
               "seconds": 0.0, "error": str(e)[:200]}
    path = os.path.join(OUT, str(row["run_id"]).replace("|", "_").replace("/", "_") + ".json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(row, f)
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
