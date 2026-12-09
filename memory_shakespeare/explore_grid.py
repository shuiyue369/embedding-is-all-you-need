# -*- coding: utf-8 -*-
"""Exploration grid: how to spend a ~804k parameter budget across depth, width and memory.

Fixed: vocab 65, block 64, 4 heads, stride s, one 196-ish memory per layer.
For each (n, L, stride) we pick the integer m whose total parameter count is
closest to 804,096 from below, and report the geometry and the per-token MACs.
"""

VOCAB = 65
BLOCK = 64
BUDGET = 804096


def geometry(m, n, stride):
    s = (m - n) // stride + 1
    r = s - n + 1
    return s, r


def total(n, m, L, stride):
    d = n * n
    s, r = geometry(m, n, stride)
    if r < 1:
        return None
    return (VOCAB * d + BLOCK * d + L * 4 * d * d + (2 * L + 1) * d + L + 2
            + L * (m * m + r * r)), s, r


def best_m(n, L, stride, budget=BUDGET):
    lo, hi = n + 1, 600
    best = None
    for m in range(lo, hi):
        out = total(n, m, L, stride)
        if out is None:
            continue
        t, s, r = out
        if t > budget:
            break
        best = (m, t, s, r)
    return best


print("%3s %3s %6s %4s %4s %4s %5s %9s %8s %10s" % (
    "n", "L", "stride", "d", "m", "s", "r", "params", "delta", "MACs/tok"))
for L in (8, 10, 12, 14):
    for n in (4, 6, 8, 10):
        for stride in (4,):
            b = best_m(n, L, stride)
            if b is None:
                continue
            m, t, s, r = b
            macs = n * n * s * s + r * r * n * n
            print("%3d %3d %6d %4d %4d %4d %5d %9d %8d %10d" % (
                n, L, stride, n * n, m, s, r, t, BUDGET - t, macs))

print()
print("fixed n=8, L=14, vary stride:")
for stride in (2, 3, 4, 5, 6, 8):
    b = best_m(8, 14, stride)
    if b is None:
        print("  stride", stride, "no valid m")
        continue
    m, t, s, r = b
    macs = 64 * s * s + r * r * 64
    print("  stride %d: m=%d s=%d r=%d params=%d delta=%d MACs/tok=%d" % (
        stride, m, s, r, t, BUDGET - t, macs))
