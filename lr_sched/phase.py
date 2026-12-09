"""Does the optimal LR multiplier depend on the training phase? And is the phase visible in state features?"""
import copy
import math
import numpy as np
import torch
import torch.nn.functional as F
from tiny import Cfg, GPT

DATA = 'C:/Users/34318/Desktop/embedding is all you need/memory_shakespeare/data/tinyshakespeare/input.txt'
ALPHAS = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]


def load():
    txt = open(DATA, encoding='utf-8').read()
    chars = sorted(set(txt))
    stoi = {c: i for i, c in enumerate(chars)}
    return torch.tensor([stoi[c] for c in txt], dtype=torch.long)


def mk(src, gen, n=8):
    ix = torch.randint(len(src) - 65, (n,), generator=gen)
    x = torch.stack([src[i:i + 64] for i in ix]).cuda()
    y = torch.stack([src[i + 1:i + 65] for i in ix]).cuda()
    return x, y


def lr_at(t, total, lr=1e-3, min_lr=1e-4, warm=100):
    if t < warm:
        return lr * (t + 1) / warm
    p = (t - warm) / max(1, total - warm)
    return min_lr + 0.5 * (lr - min_lr) * (1 + math.cos(math.pi * p))


data = load()
split = int(0.9 * len(data))
tr, va = data[:split], data[split:]
hv = mk(va, torch.Generator().manual_seed(2024), 16)


def to_step(snap, seed=1337, total=3000):
    torch.manual_seed(seed)
    m = GPT(Cfg()).cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, betas=(0.9, 0.95), eps=1e-8)
    gen = torch.Generator().manual_seed(seed)
    for t in range(snap):
        x, y = mk(tr, gen)
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(m(x).reshape(-1, 65), y.reshape(-1)).backward()
        for gp in opt.param_groups:
            gp['lr'] = lr_at(t, total)
        opt.step()
    return m, opt, snap


def branch_loss(m, opt, t0, alpha, K, total=3000):
    mb = copy.deepcopy(m)
    ob = torch.optim.AdamW(mb.parameters(), lr=1e-3, betas=(0.9, 0.95), eps=1e-8)
    ob.load_state_dict(copy.deepcopy(opt.state_dict()))
    g = torch.Generator().manual_seed(999 + t0)
    for t in range(t0, t0 + K):
        x, y = mk(tr, g)
        ob.zero_grad(set_to_none=True)
        F.cross_entropy(mb(x).reshape(-1, 65), y.reshape(-1)).backward()
        for gp in ob.param_groups:
            gp['lr'] = lr_at(t, total) * alpha
        ob.step()
    with torch.no_grad():
        return F.cross_entropy(mb(hv[0]).reshape(-1, 65), hv[1].reshape(-1)).item()


print('== optimal alpha by phase (K=1200) ==')
print('snap | ' + ' '.join('%7.2f' % a for a in ALPHAS) + ' | best | spread')
for snap in (600, 1500, 2400):
    m, opt, t0 = to_step(snap)
    vals = [branch_loss(m, opt, t0, a, 1200) for a in ALPHAS]
    best = ALPHAS[int(np.argmin(vals))]
    print('%4d | %s | %6.2f | %.4f' % (snap, ' '.join('%7.4f' % v for v in vals), best,
                                       max(vals) - min(vals)), flush=True)
    del m, opt
    torch.cuda.empty_cache()

print()
print('== can state features (without step) reveal the phase? ==')
d = np.load('data8.npz')
X, Y = d['X'], d['Y']
meta = d['meta']
steps = meta[:, 1].astype(np.float32)
Xc = X[:, :-1]
mu, sd = Xc.mean(0), Xc.std(0) + 1e-6
Xs = torch.tensor((Xc - mu) / sd, dtype=torch.float32)
ys = torch.tensor(steps / 3000.0, dtype=torch.float32)[:, None]
net = torch.nn.Sequential(torch.nn.Linear(Xs.shape[1], 64), torch.nn.GELU(),
                          torch.nn.Linear(64, 64), torch.nn.GELU(),
                          torch.nn.Linear(64, 1))
opt2 = torch.optim.AdamW(net.parameters(), lr=3e-3)
for ep in range(600):
    perm = torch.randperm(len(Xs))
    for i in range(0, len(Xs), 256):
        idx = perm[i:i + 256]
        loss = F.mse_loss(net(Xs[idx]), ys[idx])
        opt2.zero_grad(); loss.backward(); opt2.step()
with torch.no_grad():
    pred = net(Xs).squeeze(-1)
    r2 = 1 - float(((pred - ys.squeeze(-1)) ** 2).mean() / ys.var())
print('phase regression from 20 state features: R^2 = %.3f' % r2)
print('(R^2 near 1 => phase is visible without the step input; near 0 => it is not)')
