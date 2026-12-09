"""直接调用 run_task 跑一次 spline_gelu，绕开调度器，立刻读回 w。"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sweep_core import run_task  # noqa: E402

if __name__ == "__main__":
    row = run_task({"phase": "S", "act": "spline_gelu", "lr": 9.5e-3, "seed": 1337,
                    "steps": 3000, "warmup": 100,
                    "act_kwargs": {"n_knots": 8, "lo": -3.0, "hi": 3.0},
                    "keep_act": True, "keep_stats": True})
    print(f"\nspline_gelu  best={row['best_val']:.4f}  {row['seconds']:.0f}s")
    for i, p in enumerate(row.get("preact", [])):
        print(f"  layer {i} pre-act: p50={p['p50']:.2f} p95={p['p95']:.2f} "
              f"p99={p['p99']:.2f} frac|x|>3={p['frac_out']:.4f}")

    path = os.path.join("results", "acts", row["run_id"].replace("|", "_") + ".pt")
    if os.path.exists(path):
        layers = torch.load(path, map_location="cpu", weights_only=False)
        print("\nlearned spline weights (zero-init -> these started at 0):")
        for i, blob in enumerate(layers):
            w = blob["params"]["w"].numpy()
            print(f"  layer {i}: |w|1={abs(w).sum():.4f}  max|w|={abs(w).max():.4f}  "
                  f"w={' '.join(f'{v:+.3f}' for v in w)}")
