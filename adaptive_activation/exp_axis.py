"""三个"逐 block / 逐维度"变体，顺序跑（每个 ~6 分钟），结果写 results/axis.csv。"""

import csv
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sweep_core import run_task  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "axis.csv")

BASE = {"n_terms": 8, "half_period": 3.141592653589793, "per_channel": True}
BLOCKS = ["fourier_tanh", "fourier_relu", "fourier_gelu", "fourier_silu"]

TASKS = [
    ("phase-only (baseline)", "fourier_leaky_relu", dict(BASE), None),
    ("per-channel amplitude", "fourier_leaky_relu", dict(BASE, learnable_amp=True), None),
    ("per-block bases", "fourier_tanh", dict(BASE), BLOCKS),
    ("per-block + amplitude", "fourier_tanh", dict(BASE, learnable_amp=True), BLOCKS),
]


def main() -> None:
    rows = []
    for name, act, kw, blocks in TASKS:
        task = {"phase": "X", "act": act, "lr": 9.5e-3, "seed": 1337,
                "steps": 3000, "warmup": 100, "act_kwargs": kw, "act_per_block": blocks}
        t0 = time.time()
        row = run_task(task)
        row["tag"] = name
        rows.append(row)
        print(f"{name:24s} best={row['best_val']:.4f}  {time.time()-t0:5.0f}s", flush=True)
        with open(OUT, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["tag", "act", "best_val", "seconds"])
            w.writeheader()
            for r in rows:
                w.writerow({k: r[k] for k in ("tag", "act", "best_val", "seconds")})
    print("\ndone ->", OUT)


if __name__ == "__main__":
    main()
