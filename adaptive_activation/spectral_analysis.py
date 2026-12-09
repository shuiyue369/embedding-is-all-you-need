"""把每层激活函数的变化按谐波拆开：哪个频带被真正用到了。

指标
----
Δy_n(x) = A_n [cos(ω_n x + φ_n) - cos(ω_n x + φ0_n)]   （仅第 n 项的变化）
share_n = mean_x Δy_n² / Σ_m mean_x Δy_m²              （该谐波占总变化的能量比）

用法：
    python spectral_analysis.py out/small_fourier16/ckpt.pt
输出：
    out/spectral_<run>.png
"""

from __future__ import annotations

import argparse
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def load(sd, key):
    ph = sd[key].float()
    if ph.dim() == 1:
        ph = ph.unsqueeze(0)
    p0 = sd.get(key.replace(".phase", ".phase0"))
    if p0 is None:
        init = torch.full_like(ph, -0.5 * math.pi)
    else:
        init = p0.float()
        init = init.unsqueeze(0) if init.dim() == 1 else init
        init = init.expand_as(ph)
    coef = sd[key.replace(".phase", ".coef")].float()
    omega = sd[key.replace(".phase", ".omega")].float()
    return ph, init, coef, omega


def analyse(sd):
    x = torch.linspace(-1.5, 1.5, 601)
    out = {}
    for k in sorted(sd):
        if not k.endswith(".mlp.act.phase"):
            continue
        layer = int(k.split(".")[2])
        ph, init, coef, omega = load(sd, k)
        n_terms = coef.numel()
        share, dphi = [], []
        for n in range(n_terms):
            a = coef[n]
            dy = a * (torch.cos(x.unsqueeze(1) * omega[n] + ph[:, n])
                      - torch.cos(x.unsqueeze(1) * omega[n] + init[:, n]))
            share.append(dy.pow(2).mean().item())
            dphi.append((ph[:, n] - init[:, n]).abs().mean().item())
        total = sum(share) or 1e-12
        out[layer] = {
            "n_terms": n_terms,
            "amp": [float(v) for v in coef.tolist()],
            "share": [s / total for s in share],
            "dphi": dphi,
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="?", default=os.path.join("out", "small_fourier16", "ckpt.pt"))
    args = ap.parse_args()

    blob = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    st = analyse(blob["model"])
    name = os.path.basename(os.path.dirname(args.ckpt))
    n_terms = next(iter(st.values()))["n_terms"]

    print(f"ckpt: {args.ckpt}  (n_terms={n_terms}, best_val={blob.get('best_val'):.4f})\n")
    for layer, s in st.items():
        print(f"[layer {layer}] share of total change per harmonic (%)")
        print("  n    : " + " ".join(f"{i + 1:6d}" for i in range(n_terms)))
        print("  A_n  : " + " ".join(f"{v:6.3f}" for v in s["amp"]))
        print("  |dphi|: " + " ".join(f"{v:6.3f}" for v in s["dphi"]))
        print("  share: " + " ".join(f"{100 * v:6.2f}" for v in s["share"]))
        bands = [(0, 4), (4, 8), (8, 12), (12, 16), (16, 32)]
        parts = []
        for lo, hi in bands:
            if lo >= n_terms:
                break
            parts.append(f"n{lo + 1}-{min(hi, n_terms)}:{100 * sum(s['share'][lo:hi]):.1f}%")
        print("  band : " + "  ".join(parts) + "\n")

    # 画图：每层一张，横轴谐波序号
    nlayer = len(st)
    fig, axes = plt.subplots(1, nlayer, figsize=(3.2 * nlayer, 2.8), dpi=150, sharey=True)
    if nlayer == 1:
        axes = [axes]
    for ax, (layer, s) in zip(axes, st.items()):
        idx = np.arange(1, n_terms + 1)
        ax.bar(idx, [100 * v for v in s["share"]], color="C0", width=0.75)
        ax.set_title(f"layer {layer}", fontsize=8)
        ax.set_xlabel("harmonic n", fontsize=7)
        ax.grid(alpha=0.25, axis="y")
        ax.tick_params(labelsize=6)
    axes[0].set_ylabel("% of total activation change", fontsize=7)
    fig.suptitle(f"which band the model uses  ({name})", fontsize=9)
    fig.tight_layout()
    out_png = os.path.join(HERE, "out", f"spectral_{name}.png")
    fig.savefig(out_png)
    print("wrote", out_png)


if __name__ == "__main__":
    main()
