import argparse
import math
import torch
import torch.nn.functional as F
from tiny import Cfg, GPT

DATA = 'C:/Users/34318/Desktop/embedding is all you need/memory_shakespeare/data/tinyshakespeare/input.txt'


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


def alpha_at(policy, t, total):
    f = t / total
    if policy == 'one':
        return 1.0
    if policy == 'x2':
        return 2.0
    if policy == 'x2_then_05':
        return 2.0 if f < 0.66 else 0.5
    if policy == 'x2_then_1':
        return 2.0 if f < 0.66 else 1.0
    if policy == 'ramp':
        return 2.0 - 1.5 * f
    raise ValueError(policy)


ap = argparse.ArgumentParser()
ap.add_argument('--policy', required=True)
ap.add_argument('--seed', type=int, default=1337)
ap.add_argument('--steps', type=int, default=3000)
a = ap.parse_args()
data = load()
split = int(0.9 * len(data))
tr, va = data[:split], data[split:]
torch.manual_seed(a.seed)
m = GPT(Cfg()).cuda()
opt = torch.optim.AdamW(m.parameters(), lr=1e-3, betas=(0.9, 0.95), eps=1e-8)
gen = torch.Generator().manual_seed(a.seed)
for t in range(a.steps):
    x, y = mk(tr, gen)
    opt.zero_grad(set_to_none=True)
    F.cross_entropy(m(x).reshape(-1, 65), y.reshape(-1)).backward()
    al = alpha_at(a.policy, t, a.steps) if t >= 100 else 1.0
    for gp in opt.param_groups:
        gp['lr'] = lr_at(t, a.steps) * al
    opt.step()
m.eval()
eg = torch.Generator().manual_seed(2024)
tot = 0.0
with torch.no_grad():
    for _ in range(20):
        xv, yv = mk(va, eg)
        tot += F.cross_entropy(m(xv).reshape(-1, 65), yv.reshape(-1)).item()
print('POLICY %s seed %d | val %.4f' % (a.policy, a.seed, tot / 20), flush=True)
