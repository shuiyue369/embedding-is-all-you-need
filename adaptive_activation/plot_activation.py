"""画出训练后每层 MLP 实际使用的激活函数（逐通道），对比初值与 tanh/GELU。

用法：
    <venv>\Scripts\python.exe plot_activation.py out\small_fourier\ckpt.pt
输出：
    out/activation_shapes.png
"""

from __future__ import annotations

import argparse
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from activations import FourierPhaseActivation
from model import GPT, GPTConfig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="?", default=os.path.join("out", "small_fourier", "ckpt.pt"))
    ap.add_argument("--out", default=os.path.join("out", "activation_shapes.png"))
    args = ap.parse_args()

    blob = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = blob["model"]
    cfg = GPTConfig(**blob["config"])
    model = GPT(cfg)
    model.load_state_dict(sd, strict=False)
    model.eval()

    legacy = not any(k.endswith("act.dc") for k in sd)
    acts = [m for m in model.modules() if isinstance(m, FourierPhaseActivation)]
    x = torch.linspace(-3, 3, 1201)
    n = len(acts)
    fig, axes = plt.subplots(1, n, figsize=(3.1 * n, 3.0), dpi=150, sharex=True)
    if n == 1:
        axes = [axes]

    with torch.no_grad():
        curves = []
        for m in acts:
            xx = x.view(-1, 1).repeat(1, m.phase.shape[0])
            y = m(xx).numpy()
            curves.append(y)
            # 旧 checkpoint（无 dc/phase0 buffer）的初相统一是 -pi/2
            ref = torch.full_like(m.phase.detach(), -0.5 * math.pi) if legacy else m.phase0
            moved = float((m.phase.detach() - ref).abs().mean())

            ax = axes[len(curves) - 1]
            step = max(1, y.shape[1] // 64)   # 抽 64 个通道画淡线，避免 512 条线糊成一片
            ax.plot(x.numpy(), y[:, ::step], color="C0", alpha=0.04, lw=0.4)
            ax.plot(x.numpy(), y.mean(1), color="C0", lw=1.8, label="learned (mean)")
            ax.plot(x.numpy(), torch.tanh(x).numpy(), "k--", lw=1.1, label="tanh")
            ax.plot(x.numpy(), F.gelu(x).numpy(), ":", color="C1", lw=1.1, label="gelu")
            ax.set_title(f"layer {len(curves)-1}  |dphi|={moved:.2f} rad", fontsize=8)
            ax.grid(alpha=0.25)
            if len(curves) == 1:
                ax.legend(fontsize=6)
    axes[0].set_ylabel("activation output")
    for ax in axes:
        ax.set_xlabel("pre-activation")
    fig.suptitle(f"learned activation vs init  ({cfg.act})", fontsize=9)
    fig.tight_layout()
    fig.savefig(args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
