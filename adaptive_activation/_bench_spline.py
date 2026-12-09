import time, torch, torch.nn.functional as F
from activations import SplineResidualActivation, FourierPhaseActivation

dev = "cuda"
x = torch.randn(32, 256, 512, device=dev) * 0.8

def bench(f, n=20):
    for _ in range(5):
        xx = x.detach().requires_grad_(True); f(xx).sum().backward()
    torch.cuda.synchronize(); t = time.time()
    for _ in range(n):
        xx = x.detach().requires_grad_(True); f(xx).sum().backward()
    torch.cuda.synchronize(); return (time.time() - t) / n * 1000

for name, f in (("gelu", lambda z: F.gelu(z)),
                ("fourier8", FourierPhaseActivation(dim=512, n_terms=8).to(dev)),
                ("spline16", SplineResidualActivation(base="gelu", n_knots=16).to(dev))):
    print(f"{name:10s} {bench(f):8.2f} ms per activation (fwd+bwd)")
