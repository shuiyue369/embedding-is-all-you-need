# -*- coding: utf-8 -*-
"""审计：cloud_pr（participation ratio）是否受"伪零奇异值"污染——
即 PR 是否可能超过表示的秩上界。

逻辑：X (n,d) 的秩 <= min(n,d)。对 B 个 16x64 表示矩阵，秩上限 16；
      对 32x32，秩上限 32。若云协方差 SVD 报出的 PR 远大于该上限，
      说明 SVD 返回了大量 ~1e-7 量级的伪零奇异值，sigma^2 求和把它们
      放大成了"虚假维度"，PR 不再是有效维数。
"""
import torch


def pr_of(X):
    X = X - X.mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(X)
    return (sv.sum() ** 2 / (sv ** 2).sum()).item(), sv


torch.manual_seed(0)
print("=" * 76)
print("A. 合成对照：秩 r 的 n x d 点云，PR 的理论上界应是 r")
print("=" * 76)
for n, d, r in [(2000, 32, 32), (2000, 1024, 16), (2000, 1024, 32)]:
    A = torch.randn(n, r)
    if d >= r:
        B = torch.randn(r, d) * (d ** -0.5)
        X = A @ B
    else:
        X = torch.randn(n, d)
    pr, sv = pr_of(X)
    nonzero = int((sv > 1e-9 * sv[0]).sum())
    print(f"n={n:<6} d={d:<6} 目标秩={r:<3} 实际数值秩={nonzero:<4} "
          f"PR={pr:10.2f}   PR/rank={pr/max(r,1):7.3f}   "
          f"sigma_min/sigma_max={sv[-1]/sv[0]:.2e}")

print()
print("=" * 76)
print("B. 上述实验说明：PR 的上界受数值秩控制，而非真实秩")
print("=" * 76)
n, d = 2000, 1024
A = torch.randn(n, 16)
X = A @ (torch.randn(16, d) * (d ** -0.5))
pr, sv = pr_of(X)
print(f"真实秩 16 的 (2000,1024) 点云：PR = {pr:.2f}  (16x64 矩阵版观测 350-583)")
print(f"  前 16 个 sigma^2 占总能量: "
      f"{(sv[:16]**2).sum()/(sv**2).sum()*100:.4f}%")
print(f"  剩余 {len(sv)-16} 个伪零奇异值 sigma 范围: "
      f"[{sv[16:].min():.3e}, {sv[16:].max():.3e}]  总能量占比 "
      f"{(sv[16:]**2).sum()/(sv**2).sum()*100:.4f}%")
print()
print("加一个极小的数值噪声 eps=1e-8 到每个元素（模拟浮点误差）：")
X2 = X + torch.randn_like(X) * 1e-8
pr2, sv2 = pr_of(X2)
print(f"  加噪后 PR = {pr2:.2f}")

print()
print("=" * 76)
print("C. 结论")
print("=" * 76)
print("""
若 A 段显示 PR 远超目标秩，则 HANDOFF 中 'std PR=2.9 vs 矩阵 PR=392-583'
的对比不是"活了几个方向"的对比，而是：
  - std 的表示恰好是低数值秩（谱衰减快）-> PR 接近真实秩
  - 矩阵版表示元数多(1024)，SVD 返回 1024 个奇异值，其中 1008 个是
    ~1e-7 的浮点残渣，sigma^2 把它们累加成"PR 几百"
因此 PR 作为"有效维数"的解读不成立，需要改用固定阈值(如 sigma>1e-3*sigma_max)
截断后再算 PR。
""")
