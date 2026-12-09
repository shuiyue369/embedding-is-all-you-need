"""能不能从 sigmoid 学成 relu？放开共享幅度/dc/gain 后看谱是否真的移动。

对照：相位-only 时各基底 loss 差 0.14，说明"变不过去"。
如果放开后三个基底的 loss 收敛到同一水平、且 A_n 向目标谱靠拢，就说明能变。
"""

import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from activations import TARGET_FNS, fourier_coefficients  # noqa: E402
from sweep_core import run_task  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = {"n_terms": 8, "half_period": math.pi, "per_channel": True}
MORPH = dict(BASE, learnable_amp_shared=True, learnable_dc=True, learnable_gain=True)

if __name__ == "__main__":
    out = {}
    for act in ("fourier_sigmoid", "fourier_relu", "fourier_tanh"):
        row = run_task({"phase": "M", "act": act, "lr": 9.5e-3, "seed": 1337, "steps": 3000,
                        "warmup": 100, "act_kwargs": MORPH, "keep_act": True})
        name = act.replace("fourier_", "")
        a0 = row["acts"][0]
        dc0, an0, bn0 = fourier_coefficients(TARGET_FNS[name], 8, math.pi)
        amp0 = torch.sqrt(an0 ** 2 + bn0 ** 2).float()
        print(f"\n{name:8s} best={row['best_val']:.4f}  {row['seconds']:.0f}s")
        print("  A_n init : " + " ".join(f"{v:.3f}" for v in amp0.tolist()))
        print("  A_n learn: " + " ".join(f"{v:.3f}" for v in a0["coef"].tolist()))
        print(f"  dc {dc0:+.3f} -> {a0['dc']:+.3f}   gain 1.000 -> {a0['gain']:.3f}")
        out[name] = {"best": row["best_val"], "coef": a0["coef"].tolist(),
                     "dc": a0["dc"], "gain": a0["gain"], "amp0": amp0.tolist(), "dc0": dc0}
    with open(os.path.join(HERE, "results", "morph.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nwrote results/morph.json")
