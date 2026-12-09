import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ALPHAS = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]


class Value(nn.Module):
    def __init__(self, n_feat, hidden, layers):
        super().__init__()
        mods = [nn.Linear(n_feat + 1, hidden), nn.GELU()]
        for _ in range(layers - 1):
            mods += [nn.Linear(hidden, hidden), nn.GELU()]
        mods += [nn.Linear(hidden, 1)]
        self.net = nn.Sequential(*mods)

    def forward(self, x, a):
        return self.net(torch.cat([x, a[:, None]], dim=1)).squeeze(-1)


def run(npz, hidden, layers, epochs=300, seed=0):
    d = np.load(npz)
    X, A, Y = d['X'], d['A'], d['Y']
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn = (X - mu) / sd
    ymu, ysd = Y.mean(), Y.std() + 1e-9
    Yn = (Y - ymu) / ysd
    torch.manual_seed(seed)
    net = Value(X.shape[1], hidden, layers)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    Xt = torch.tensor(Xn, dtype=torch.float32)
    At = torch.tensor(A, dtype=torch.float32)
    Yt = torch.tensor(Yn, dtype=torch.float32)
    n = len(Xt)
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, 256):
            idx = perm[i:i + 256]
            loss = F.mse_loss(net(Xt[idx], At[idx]), Yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        preds = net(Xt, At).reshape(-1, len(ALPHAS))
        trues = Yt.reshape(-1, len(ALPHAS))
        acc = (preds.argmin(1) == trues.argmin(1)).float().mean().item()
        best = trues.min(1).values
        chosen = trues.gather(1, preds.argmin(1, keepdim=True)).squeeze(1)
        regret = (chosen - best).mean().item() * ysd
        # correlation between predicted and true value
        pv = preds.flatten(); tv = trues.flatten()
        corr = float(torch.corrcoef(torch.stack([pv, tv]))[0, 1])
    return acc, regret, corr, sum(p.numel() for p in net.parameters())


npz = 'data_k600.npz'
d = np.load(npz)
Yr = d['Y'].reshape(-1, 6)
print('dataset %d snapshots | oracle %.4f | a=1 %.4f | a=2 %.4f | mean spread %.4f'
      % (len(Yr), Yr.min(1).mean(), Yr[:, 2].mean(), Yr[:, 5].mean(),
         float((Yr.max(1) - Yr.min(1)).mean())))
print()
print('arch | params | top1-acc | regret(nats) | corr')
shapes = [('64', 64, 1), ('64x2', 64, 2), ('64x4', 64, 4), ('128x2', 128, 2),
          ('256x1', 256, 1), ('256-64', 256, 2), ('512x1', 512, 1), ('32x2', 32, 2)]
for name, hid, lay in shapes:
    accs, regs, corrs, ps = [], [], [], 0
    for s in range(3):
        a, r, c, p = run(npz, hid, lay, seed=s)
        accs.append(a); regs.append(r); corrs.append(c); ps = p
    print('%-8s | %6d | %.3f | %.5f | %.3f'
          % (name, ps, np.mean(accs), np.mean(regs), np.mean(corrs)))
