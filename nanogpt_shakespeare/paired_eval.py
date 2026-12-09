# -*- coding: utf-8 -*-
"""Paired per-batch comparison of the 1500-step checkpoints.

All models see exactly the same 200 fixed val batches.  The per-batch loss
differences are paired, so the standard error of the *difference* is far
smaller than the standard error of either absolute loss.
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rescore  # noqa: E402

DEV = rescore.DEV
B = 64
ARMS = ["diag_r1500", "so_temp_r1500", "ctrl_temp_r1500",
        "so_full_r1500", "ctrl_dist_r1500", "ctrl_rand_r1500"]


@torch.no_grad()
def per_batch(model, xs, ys):
    out = []
    for i in range(0, len(xs), B):
        x = xs[i:i + B].to(DEV)
        y = ys[i:i + B].to(DEV)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        out.append(float(loss))
    return np.array(out)


def main():
    xs, ys = rescore.load_fixed_val()
    losses = {}
    for name in ARMS:
        p = os.path.join(rescore.RUNS, name, "last.pt")
        model, ck, mc = rescore.build(p)
        losses[name] = per_batch(model, xs, ys)
        print("%-16s mean %.5f | per-batch sd %.4f" % (
            name, losses[name].mean(), losses[name].std()), flush=True)
        del model
        torch.cuda.empty_cache()

    print()
    print("paired deltas (200 batches, negative = first arm better):")
    rows = []
    for a, b in [("so_temp_r1500", "diag_r1500"),
                 ("so_temp_r1500", "ctrl_temp_r1500"),
                 ("so_temp_r1500", "ctrl_rand_r1500"),
                 ("so_temp_r1500", "so_full_r1500"),
                 ("so_full_r1500", "diag_r1500"),
                 ("ctrl_temp_r1500", "diag_r1500"),
                 ("ctrl_rand_r1500", "diag_r1500"),
                 ("ctrl_dist_r1500", "diag_r1500")]:
        d = losses[a] - losses[b]
        mean = float(d.mean())
        se = float(d.std(ddof=1) / np.sqrt(len(d)))
        t = mean / se
        rows.append(dict(a=a, b=b, delta_nat=mean, se_nat=se, t=t, n=len(d)))
        print("  %-14s - %-14s : %+.5f nat (%+.2f mnat) | SE %.5f | t %+.2f"
              % (a, b, mean, 1000 * mean, se, t))
    out = os.path.join(rescore.RUNS, "paired_eval.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"losses": {k: v.tolist() for k, v in losses.items()},
                   "deltas": rows}, f, indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()
