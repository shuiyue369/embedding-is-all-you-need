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


def get_lr(shape, t, total, peak, min_lr=1e-4, warm=100):
    if t < warm:
        return peak * (t + 1) / warm
    if shape == 'const':
        return peak
    p = (t - warm) / max(1, total - warm)
    return min_lr + 0.5 * (peak - min_lr) * (1 + math.cos(math.pi * p))


ap = argparse.ArgumentParser()
ap.add_argument('--shape', choices=['cos', 'const'], required=True)
ap.add_argument('--peak', type=float, required=True)
ap.add_argument('--tail', type=float, default=1.0, help='multiplier after 50%% of training')
ap.add_argument('--seed', type=int, default=1337)
ap.add_argument('--steps', type=int, default=3000)
a = ap.parse_args()
data = load(); split = int(0.9 * len(data)); tr, va = data[:split], data[split:]
torch.manual_seed(a.seed)
m = GPT(Cfg()).cuda()
opt = torch.optim.AdamW(m.parameters(), lr=a.peak, betas=(0.9, 0.95), eps=1e-8)
gen = torch.Generator().manual_seed(a.seed)
for t in range(a.steps):
    x, y = mk(tr, gen)
    opt.zero_grad(set_to_none=True)
    F.cross_entropy(m(x).reshape(-1, 65), y.reshape(-1)).backward()
    lr = get_lr(a.shape, t, a.steps, a.peak)
    if t >= a.steps // 2:
        lr *= a.tail
    for gp in opt.param_groups:
        gp['lr'] = lr
    opt.step()
m.eval(); eg = torch.Generator().manual_seed(2024); tot = 0.0
with torch.no_grad():
    for _ in range(20):
        xv, yv = mk(va, eg)
        tot += F.cross_entropy(m(xv).reshape(-1, 65), yv.reshape(-1)).item()
print('SHAPE %s peak %.0e tail %.2f seed %d | val %.4f'
      % (a.shape, a.peak, a.tail, a.seed, tot / 20), flush=True)
