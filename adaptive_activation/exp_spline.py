"""四组判别实验：原生 GELU vs 零初始化样条残差（GELU / ReLU / 恒等 / tanh）。"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dispatcher  # noqa: E402
from dispatcher import run_batch, task  # noqa: E402

dispatcher.NPROC = 1
SEEDS = tuple(int(s) for s in os.environ.get("SPLINE_SEEDS", "1337").split(","))
BASES = ("gelu", "relu", "identity", "tanh")

if __name__ == "__main__":
    tasks = []
    for base in BASES:
        for seed in SEEDS:
            t = task("S", "spline_" + base, 9.5e-3, seed, 3000, 100)
            t["act_kwargs"] = {"n_knots": int(os.environ.get("SPLINE_K", "8")), "lo": -3.0, "hi": 3.0}
            t["keep_act"] = True
            t["keep_stats"] = True
            tasks.append(t)
    run_batch(tasks, "S: spline residual on 4 bases x 3 seeds")
