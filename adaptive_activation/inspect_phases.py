"""训练后分析：每个 MLP 学到的相位偏移、以及激活函数形状偏离初值的程度。

用法：
    <venv>\Scripts\python.exe inspect_phases.py out\small_fourier\ckpt.pt
"""

from __future__ import annotations

import argparse
import math
import os

import torch

from activations import FourierPhaseActivation
from model import GPT, GPTConfig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="?", default=os.path.join("out", "small_fourier", "ckpt.pt"))
    args = ap.parse_args()

    blob = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = blob["model"]
    cfg = GPTConfig(**blob["config"])
    model = GPT(cfg)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if unexpected:
        print("unexpected keys:", unexpected)
    model.eval()

    # 旧 checkpoint（没有 dc / phase0）的初相就是统一的 -pi/2
    legacy = not any(k.endswith("act.dc") for k in sd)

    print(f"ckpt : {args.ckpt}  iter={blob.get('iter')}  best_val={blob.get('best_val'):.4f}")
    print(f"act  : {cfg.act} {cfg.act_kwargs}  (legacy ckpt: {legacy})\n")

    acts = [m for m in model.modules() if isinstance(m, FourierPhaseActivation)]
    x = torch.linspace(-2.0, 2.0, 801)
    with torch.no_grad():
        ref = torch.tanh(x)

    for i, m in enumerate(acts):
        ph = m.phase.detach().float()
        init = torch.full_like(ph, -0.5 * math.pi) if legacy else m.phase0.float()
        dev = (ph - init + math.pi) % (2 * math.pi) - math.pi
        print(f"[layer {i}] {tuple(ph.shape)}  |dev| mean={dev.abs().mean():.3f} rad "
              f"median={dev.abs().median():.3f} max={dev.abs().max():.3f} rad "
              f"({math.degrees(dev.abs().mean()):.1f} deg avg)")
        print("   per-harmonic |dev| mean: " + " ".join(f"{v:.3f}" for v in dev.abs().mean(0).tolist()))
        if dev.numel() and ph.dim() == 2:
            xx = x.view(-1, 1).repeat(1, ph.shape[0])
            with torch.no_grad():
                y = m(xx)
            err_init = (m.initial_output(x) - ref).abs() if hasattr(m, "initial_output") else None
            ymean = y.mean(1)
            print(f"   y(x) over channels : min={ymean.min():+.3f} max={ymean.max():+.3f} "
                  f"(tanh: {ref.min():+.3f}..{ref.max():+.3f})")
        print()


if __name__ == "__main__":
    main()
