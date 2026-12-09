"""校验 tanh 的 N 项傅里叶截断精度，并导出系数表。

不训练、不看数据，只做数值积分和误差统计。
"""

from __future__ import annotations

import argparse
import csv
import math
import os

import torch

from activations import FourierPhaseActivation, tanh_fourier_coefficients

HERE = os.path.dirname(os.path.abspath(__file__))


def fit_error(n_terms: int, L: float, domain: float, n_grid: int = 20001):
    act = FourierPhaseActivation(dim=None, n_terms=n_terms, half_period=L, per_channel=False)
    x = torch.linspace(-domain, domain, n_grid, dtype=torch.float32)
    with torch.no_grad():
        y = act(x)
    err = (y - torch.tanh(x)).abs()
    return float(err.max()), float(err.mean()), float(err.pow(2).mean().sqrt())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "data", "fourier_coeffs.csv"))
    args = ap.parse_args()

    for L in (math.pi, 4.0):
        print(f"\n=== half_period L = {L:.6f}  (period {2 * L:.6f}) ===")
        b = tanh_fourier_coefficients(8, L)
        print("n   b_n            contribution at x=0")
        for i, v in enumerate(b.tolist(), start=1):
            print(f"{i:<3} {v:+.8f}")
        for domain in (2.0, 3.0, L):
            mx, mean, rms = fit_error(8, L, domain)
            print(f"  |x|<={domain:5.3f}: max={mx:.6e}  mean={mean:.6e}  rms={rms:.6e}")

        print("  terms vs max error on [-L, L]:")
        rows = []
        for n in range(1, 17):
            mx, _, _ = fit_error(n, L, L, n_grid=8001)
            rows.append((L, n, mx))
            print(f"    N={n:2d}  max_err={mx:.6e}")

    # 导出 L=pi 的 8 项系数表，便于复现
    b = tanh_fourier_coefficients(8, math.pi)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["n", "b_n", "sine_term"])
        for i, v in enumerate(b.tolist(), start=1):
            w.writerow([i, f"{v:.10f}", f"{v:+.8f}*sin({i}x)"])
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
