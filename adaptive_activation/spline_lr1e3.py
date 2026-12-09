"""在 lr=1e-3（原生 GELU 的最优 LR）下重测样条，做同 LR 对照。"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sweep_core import run_task  # noqa: E402

if __name__ == "__main__":
    runs = [("spline_gelu", {"n_knots": 8, "lo": -3.0, "hi": 3.0}),
            ("relu", {})]
    for act, kw in runs:
        row = run_task({"phase": "L", "act": act, "lr": 1e-3, "seed": 1337,
                        "steps": 3000, "warmup": 100, "act_kwargs": kw,
                        "keep_act": True, "keep_stats": True})
        print(f"{act:12s} @1e-3  best={row['best_val']:.4f}  {row['seconds']:.0f}s", flush=True)
        if "preact" in row:
            p = row["preact"]
            print("   preact p99 / frac>3: " + "  ".join(
                f"{q['p99']:.2f}/{q['frac_out']:.3f}" for q in p), flush=True)
        if act == "spline_gelu":
            path = os.path.join("results", "acts", row["run_id"].replace("|", "_") + ".pt")
            if os.path.exists(path):
                layers = torch.load(path, map_location="cpu", weights_only=False)
                for i, b in enumerate(layers):
                    w = b["params"]["w"].numpy()
                    print(f"   layer {i}: |w|1={abs(w).sum():.3f} max|w|={abs(w).max():.3f}", flush=True)
