import math, torch
from activations import TARGET_FNS, fourier_coefficients

for n in (8, 12, 16, 24, 32):
    dc, an, bn = fourier_coefficients(TARGET_FNS["tanh"], n, math.pi)
    def approx(z):
        y = torch.full_like(z, dc)
        for i in range(n):
            y = y + an[i] * torch.cos((i + 1) * z) + bn[i] * torch.sin((i + 1) * z)
        return y
    xs = torch.linspace(-1.5, 1.5, 6001, dtype=torch.float64)
    e = (approx(xs) - torch.tanh(xs)).abs()
    print(f"N={n:2d}  max|x|<=1.5={e.max():.4f}  mean={e.mean():.4f}  b_N={bn[-1]:+.4f}")
