"""Simulator-style dataset: branch at snapshots, then train a controller offline on shuffled samples."""
import argparse
import copy
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from tiny import Cfg, GPT, Scheduler

DATA = 'C:/Users/34318/Desktop/embedding is all you need/memory_shakespeare/data/tinyshakespeare/input.txt'
ALPHAS = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
K = 600
 
MAX_SNAP = 1800


def load():
    txt = open(DATA, encoding='utf-8').read()
    chars = sorted(set(txt))
    stoi = {c: i for i, c in enumerate(chars)}
    return torch.tensor([stoi[c] for c in txt], dtype=torch.long)


def mk(src, gen, n, dev):
    ix = torch.randint(len(src) - 65, (n,), generator=gen)
    x = torch.stack([src[i:i + 64] for i in ix]).to(dev)
    y = torch.stack([src[i + 1:i + 65] for i in ix]).to(dev)
    return x, y


def lr_sched(t, total, lr=1e-3, min_lr=1e-4, warm=100):
    if t < warm:
        return lr * (t + 1) / warm
    p = (t - warm) / max(1, total - warm)
    return min_lr + 0.5 * (lr - min_lr) * (1 + math.cos(math.pi * p))


def feats(model, grads, opt, hist, step, total):
    names = [n for n, _ in model.named_parameters()]
    gnum = sum(grads[n].numel() for n in names)
    grms = math.sqrt(sum(float(grads[n].pow(2).sum()) for n in names) / gnum + 1e-12)
    usq, unum = 0.0, 0
    for gp in opt.param_groups:
        for p in gp['params']:
            st = opt.state.get(p, {})
            if 'exp_avg' in st:
                usq += float(st['exp_avg'].pow(2).sum())
            unum += p.numel()
    urms = math.sqrt(usq / max(1, unum) + 1e-12)
    l = hist[-1]
    prev = hist[-2] if len(hist) > 1 else l
    slow = sum(hist[-50:]) / len(hist[-50:])
    g = [math.log(l + 1e-9), math.log((l + 1e-9) / (prev + 1e-9)),
         (prev - l) / (abs(prev) + 1e-9), math.log((l + 1e-9) / (slow + 1e-9)),
         math.log(grms + 1e-12), math.log(urms + 1e-12), math.log1p(step) / math.log1p(total)]
    P = dict(model.named_parameters())
    ls = []
    for li in range(model.cfg.n_layer):
        bn = [n for n in names if n.startswith('blocks.%d.' % li)]
        gv = [grads[n] for n in bn]
        pv = [P[n] for n in bn]
        gr = math.sqrt(sum(float(x.pow(2).sum()) for x in gv) / sum(x.numel() for x in gv) + 1e-12)
        pr = math.sqrt(sum(float(x.pow(2).sum()) for x in pv) / sum(x.numel() for x in pv) + 1e-12)
        ur = 0.0
        for n in bn:
            st = opt.state.get(P[n], {})
            if 'exp_avg' in st:
                ur += float(st['exp_avg'].pow(2).sum())
        ur = math.sqrt(ur / sum(x.numel() for x in pv) + 1e-12)
        ls += [math.log(gr + 1e-12), math.log(pr + 1e-12), math.log(ur + 1e-12),
               ur / (pr + 1e-12), math.log((gr + 1e-12) / (grms + 1e-12)),
               ur / (gr + 1e-12), li / model.cfg.n_layer]
    return g + ls


class ValFn:
    def __init__(self, src, dev, n=8, seed=2024):
        self.b = mk(src, torch.Generator().manual_seed(seed), n, dev)

    def __call__(self, m):
        x, y = self.b
        with torch.no_grad():
            return F.cross_entropy(m(x).reshape(-1, 65), y.reshape(-1)).item() if m(x).dim() == 3 else 0.0


def eval_loss(m, x, y):
    with torch.no_grad():
        return F.cross_entropy(m(x).reshape(-1, 65), y.reshape(-1)).item()


def collect(seeds, steps, every, dev, out):
    data = load()
    split = int(0.9 * len(data))
    tr, va = data[:split], data[split:]
    rows, meta = [], []
    for seed in seeds:
        torch.manual_seed(seed)
        m = GPT(Cfg()).to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, betas=(0.9, 0.95), eps=1e-8)
        gen = torch.Generator().manual_seed(seed)
        hv = mk(va, torch.Generator().manual_seed(2024), 8, dev)
        hist = []
        for t in range(steps):
            x, y = mk(tr, gen, 8, dev)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(m(x).reshape(-1, 65), y.reshape(-1))
            loss.backward()
            if t % every == 0 and 100 <= t <= MAX_SNAP:
                g = {n: p.grad.detach().clone() for n, p in m.named_parameters()}
                f = feats(m, g, opt, hist + [loss.item()], t, steps)
                base = lr_sched(t, steps)
                for a in ALPHAS:
                    mb = copy.deepcopy(m)
                    ob = torch.optim.AdamW(mb.parameters(), lr=1e-3, betas=(0.9, 0.95), eps=1e-8)
                    ob.load_state_dict(copy.deepcopy(opt.state_dict()))
                    for p, gg in zip(mb.parameters(), g.values()):
                        p.grad = gg.clone()
                    for gp in ob.param_groups:
                        gp['lr'] = base * a
                    ob.step()
                    for gp in ob.param_groups:
                        gp['lr'] = base
                    g2 = torch.Generator().manual_seed(seed * 100 + t)
                    for _ in range(K):
                        xb, yb = mk(tr, g2, 8, dev)
                        ob.zero_grad(set_to_none=True)
                        lb = F.cross_entropy(mb(xb).reshape(-1, 65), yb.reshape(-1))
                        lb.backward()
                        ob.step()
                    rows.append((f, a, eval_loss(mb, hv[0], hv[1])))
                meta.append((seed, t))
            for gp in opt.param_groups:
                gp['lr'] = lr_sched(t, steps)
            opt.step()
            hist.append(loss.item())
        print('collected seed %d (%d rows)' % (seed, len(rows)), flush=True)
    np.savez(out, X=np.array([r[0] for r in rows], dtype=np.float32),
             A=np.array([r[1] for r in rows], dtype=np.float32),
             Y=np.array([r[2] for r in rows], dtype=np.float32),
             meta=np.array(meta))
    print('saved %d rows to %s' % (len(rows), out), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default='1337,1338,1339,1340')
    ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--every', type=int, default=100)
    ap.add_argument('--out', default='data.npz')
    a = ap.parse_args()
    collect([int(s) for s in a.seeds.split(',')], a.steps, a.every, 'cuda', a.out)
