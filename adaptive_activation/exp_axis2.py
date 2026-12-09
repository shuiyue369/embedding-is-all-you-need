"""给 per-block + amplitude 这个赢家补两个种子。"""

import csv
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sweep_core import run_task  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "axis_seeds.csv")
BASE = {"n_terms": 8, "half_period": 3.141592653589793, "per_channel": True}
BLOCKS = ["fourier_tanh", "fourier_relu", "fourier_gelu", "fourier_silu"]

if __name__ == "__main__":
    rows = []
    for seed in (1338, 1339):
        t0 = time.time()
        row = run_task({"phase": "X", "act": "fourier_tanh", "lr": 9.5e-3, "seed": seed,
                        "steps": 3000, "warmup": 100,
                        "act_kwargs": dict(BASE, learnable_amp=True), "act_per_block": BLOCKS})
        rows.append((seed, row["best_val"]))
        print(f"seed={seed}  best={row['best_val']:.4f}  {time.time()-t0:.0f}s", flush=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["seed", "best_val"])
        w.writerows(rows)
    print("done")
