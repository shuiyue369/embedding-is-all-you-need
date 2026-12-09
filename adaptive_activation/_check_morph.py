import math, torch
from activations import FourierPhaseActivation

for name, fn in (("sigmoid", torch.sigmoid), ("relu", torch.nn.functional.relu)):
    m = FourierPhaseActivation(dim=512, n_terms=8, target=name, per_channel=True,
                               learnable_amp_shared=True, learnable_dc=True, learnable_gain=True)
    n = sum(p.numel() for p in m.parameters())
    x = torch.linspace(-2, 2, 401)
    with torch.no_grad():
        y = m(x.view(-1, 1).repeat(1, 512))[:, 0]
    print(f"{name:8s} params={n:5d}  init max|err|={(y - fn(x)).abs().max():.4f}  "
          f"dc={float(m.dc):.4f} gain={float(m.gain):.4f}")
