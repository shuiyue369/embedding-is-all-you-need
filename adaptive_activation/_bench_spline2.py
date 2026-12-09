import time, torch, torch.nn.functional as F
from activations import SplineResidualActivation

dev = "cuda"
x = torch.randn(32, 256, 512, device=dev) * 0.8

def bench(f, n=20):
    for _ in range(5):
        f(x.detach().requires_grad_(True)).sum().backward()
    torch.cuda.synchronize(); t = time.time()
    for _ in range(n):
        f(x.detach().requires_grad_(True)).sum().backward()
    torch.cuda.synchronize(); return (time.time() - t) / n * 1000

for k in (16, 12, 8):
    m = SplineResidualActivation(base="gelu", n_knots=k).to(dev)
    print(f"spline{k:2d}  {bench(m):7.2f} ms  ({k} terms)")
