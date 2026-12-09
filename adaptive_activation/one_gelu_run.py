import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sweep_core import run_task

for act in ("gelu", "identity"):
    row = run_task({"phase": "G2", "act": act, "lr": 9.5e-3, "seed": 1337,
                    "steps": 3000, "warmup": 100, "act_kwargs": {}})
    print(f"native {act:9s} @9.5e-3  best={row['best_val']:.4f}  {row['seconds']:.0f}s", flush=True)
