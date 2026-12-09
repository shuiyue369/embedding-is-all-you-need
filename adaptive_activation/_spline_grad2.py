import torch
from activations import SplineResidualActivation

torch.manual_seed(0)
m = SplineResidualActivation(base="gelu", n_knots=16, lo=-3, hi=3).double()
with torch.no_grad():
    m.w.uniform_(-0.3, 0.3)

# 只取区间内部、且避开节点的点（节点处函数是折点，导数本就不唯一）
x = torch.tensor([-2.9, -2.31, -1.77, -1.13, -0.47, 0.11, 0.69, 1.23, 1.87, 2.53], dtype=torch.float64)
x.requires_grad_(True)
R = torch.randn(len(x), dtype=torch.float64)
(m(x) * R).sum().backward()

kn = m.w.numel()
B = torch.zeros(len(x), kn, dtype=torch.float64)
for k in range(kn):
    c = -3.0 + k * 0.4
    B[:, k] = (1 - (x.detach() - c).abs() / 0.4).clamp_min(0)
ana = (R.unsqueeze(1) * B).sum(0)
print("interior dL/dw  max|auto-analytic| =", float((m.w.grad - ana).abs().max()))

x2 = x.detach().clone().requires_grad_(True)
m(x2).sum().backward()
h = 1e-6
with torch.no_grad():
    fd_x = (m(x2.detach() + h) - m(x2.detach() - h)) / (2 * h)
print("interior dL/dx  max|auto-fd|       =", float((x2.grad - fd_x).abs().max()))
