import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

d = np.load('data8.npz')
X, meta = d['X'], d['meta']
A = d['A']
print('X', X.shape, 'meta', meta.shape)
steps = np.repeat(meta[:, 1].astype(np.float32), 6)
Xc = X[:, :-1]
mu, sd = Xc.mean(0), Xc.std(0) + 1e-6
Xs = torch.tensor((Xc - mu) / sd, dtype=torch.float32)
ys = torch.tensor(steps / 3000.0, dtype=torch.float32)[:, None]
print('Xs', tuple(Xs.shape), 'ys', tuple(ys.shape))
for hidden, layers in ((64, 2), (256, 2), (64, 4)):
    mods = [nn.Linear(Xs.shape[1], hidden), nn.GELU()]
    for _ in range(layers - 1):
        mods += [nn.Linear(hidden, hidden), nn.GELU()]
    mods += [nn.Linear(hidden, 1)]
    net = nn.Sequential(*mods)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
    n = Xs.shape[0]
    for ep in range(500):
        perm = torch.randperm(n)
        for i in range(0, n, 256):
            idx = perm[i:i + 256]
            loss = F.mse_loss(net(Xs[idx]), ys[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        pred = net(Xs).squeeze(-1)
        r2 = 1 - float(((pred - ys.squeeze(-1)) ** 2).mean() / ys.var())
    print('hidden %d layers %d -> R^2 %.3f' % (hidden, layers, r2))
