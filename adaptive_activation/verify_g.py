"""复现 stage G 的两次运行：单独占卡，验证 348s 是否正常、1.4945 是否可复现。"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sweep_core import run_task  # noqa: E402

if __name__ == "__main__":
    print("solo runs (no contention), 3000 steps each\n", flush=True)
    for warm in (300, 50):
        t0 = time.time()
        row = run_task({"phase": "V", "act": "fourier_sigmoid", "lr": 9.5e-3,
                        "seed": 1338, "steps": 3000, "warmup": warm})
        print(f"warmup={warm:3d}  best={row['best_val']:.4f}  wall={time.time()-t0:6.1f}s  "
              f"(recorded {row['seconds']:.1f}s)", flush=True)
