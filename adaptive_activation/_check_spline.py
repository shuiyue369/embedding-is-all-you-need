import torch
from activations import build_activation

for base in ("gelu", "relu", "identity", "tanh"):
    a = build_activation("spline_" + base, 512)
    x = torch.linspace(-4, 4, 9)
    y = a(x.view(-1, 1).repeat(1, 512))[:, 0]
    ref = {"gelu": torch.nn.functional.gelu, "relu": torch.nn.functional.relu,
           "identity": lambda z: z, "tanh": torch.tanh}[base](x)
    print(f"{base:9s} params={sum(p.numel() for p in a.parameters()):3d}  "
          f"zero-init max|err|={(y - ref).abs().max():.2e}  n_knots={a.n_knots} h={a.h:.3f}")

a = build_activation("spline_gelu", 512)
with torch.no_grad():
    a.w[3] = 1.0
x = torch.linspace(-3, 5, 17)
print("\nlocal bump check (w[3]=1):")
print("  x :", " ".join(f"{v:+.2f}" for v in x.tolist()))
print("  f :", " ".join(f"{v:+.2f}" for v in a(x.view(-1,1).repeat(1,512))[:,0].tolist()))
