import torch
from activations import SplineResidualActivation

torch.manual_seed(0)
m = SplineResidualActivation(base="gelu", n_knots=16, lo=-3, hi=3).double()
with torch.no_grad():
    m.w.uniform_(-0.3, 0.3)

x = torch.linspace(-4, 4, 41, dtype=torch.float64).requires_grad_(True)
R = torch.randn(41, dtype=torch.float64)
y = m(x)
(y * R).sum().backward()

# dw_k = sum_i R_i * B_k(x_i)
kn = m.w.detach().numel()
B = torch.zeros(len(x), kn, dtype=torch.float64)
for k in range(kn):
    c = -3.0 + k * 0.4
    B[:, k] = (1 - (x.detach() - c).abs() / 0.4).clamp_min(0)
ana = (R.unsqueeze(1) * B).sum(0)
print("dL/dw  max|auto-analytic| =", float((m.w.grad - ana).abs().max()))

# 数值梯度（中心差分）
eps = 1e-6
fd = []
for k in range(kn):
    with torch.no_grad():
        orig = m.w[k].item()
        m.w[k] = orig + eps
        lp = (m(x.detach()) * R).sum().item()
        m.w[k] = orig - eps
        lm = (m(x.detach()) * R).sum().item()
        m.w[k] = orig
    fd.append((lp - lm) / (2 * eps))
fd = torch.tensor(fd, dtype=torch.float64)
print("dL/dw  max|auto-fd|       =", float((m.w.grad - fd).abs().max()))

# dL/dx 也应正确
x2 = torch.linspace(-2, 2, 21, dtype=torch.float64).requires_grad_(True)
m(x2).sum().backward()
h = 1e-6
with torch.no_grad():
    fd_x = (m(x2.detach() + h) - m(x2.detach() - h)) / (2 * h)
print("dL/dx  max|auto-fd|       =", float((x2.grad - fd_x).abs().max()))

# 区间外应线性延拓
xx = torch.tensor([-6.0, -4.0, 4.0, 6.0], dtype=torch.float64)
with torch.no_grad():
    v = m(xx)
print("outside range (x=-6,-4,4,6):", [round(float(z), 3) for z in v])
