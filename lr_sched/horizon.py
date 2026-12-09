"""How long must the horizon be before the LR multiplier matters?"""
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


def run_to(snap, seed, total=3000):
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
    return m, opt, gen, snap


def branch(m, opt, gen, t0, alpha, K, total=3000):
    mb = copy.deepcopy(m)
    ob = torch.optim.AdamW(mb.parameters(), lr=1e-3, betas=(0.9, 0.95), eps=1e-8)
    ob.load_state_dict(copy.deepcopy(opt.state_dict()))
    g = torch.Generator().manual_seed(int(gen.get_state()[0].item()) if False else 12345 + t0)
    for t in range(t0, t0 + K):
        x, y = mk(tr, g)
        ob.zero_grad(set_to_none=True)
        F.cross_entropy(mb(x).reshape(-1, 65), y.reshape(-1)).backward()
        for gp in ob.param_groups:
            gp['lr'] = lr_at(t, total) * alpha
        ob.step()
    with torch.no_grad():
        return F.cross_entropy(mb(hv[0]).reshape(-1, 65), hv[1].reshape(-1)).item()


print('snapshot | K | alpha=0.5 ... 2.0 | spread(max-min)')
for snap in (600, 1500, 2400):
    m, opt, gen, t0 = run_to(snap, 1337)
    for K in (50, 200, 600, 1200):
        vals = [branch(m, opt, gen, t0, a, K) for a in ALPHAS]
        print('%8d | %4d | %s | %.4f' % (snap, K, ' '.join('%.4f' % v for v in vals),
                                         max(vals) - min(vals)), flush=True)
    del m, opt
    torch.cuda.empty_cache()
