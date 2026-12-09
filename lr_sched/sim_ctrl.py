"""Train the controller offline on shuffled snapshot samples; evaluate frozen."""
import argparse
import copy
import json
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tiny import Cfg, GPT

DATA = 'C:/Users/34318/Desktop/embedding is all you need/memory_shakespeare/data/tinyshakespeare/input.txt'
ALPHAS = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]


class Value(nn.Module):
    def __init__(self, n_feat, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_feat + 1, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, 1))

    def forward(self, x, a):
        return self.net(torch.cat([x, a[:, None]], dim=1)).squeeze(-1)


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


def lr_sched(t, total, lr=1e-3, min_lr=1e-4, warm=100):
    if t < warm:
        return lr * (t + 1) / warm
    p = (t - warm) / max(1, total - warm)
    return min_lr + 0.5 * (lr - min_lr) * (1 + math.cos(math.pi * p))


def train_value(npz, out, epochs=400):
    d = np.load(npz)
    X, A, Y = d['X'], d['A'], d['Y']
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn = (X - mu) / sd
    ymu, ysd = Y.mean(), Y.std() + 1e-9
    Yn = (Y - ymu) / ysd
    net = Value(X.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    Xt = torch.tensor(Xn, dtype=torch.float32)
    At = torch.tensor(A, dtype=torch.float32)
    Yt = torch.tensor(Yn, dtype=torch.float32)
    n = len(Xt)
    g = torch.Generator().manual_seed(0)
    for ep in range(epochs):
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, 256):
            idx = perm[i:i + 256]
            pred = net(Xt[idx], At[idx])
            loss = F.mse_loss(pred, Yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    # ranking accuracy: does argmin over alpha match the true best alpha
    with torch.no_grad():
        preds = net(Xt, At).reshape(-1, len(ALPHAS))
        trues = Yt.reshape(-1, len(ALPHAS))
        acc = (preds.argmin(1) == trues.argmin(1)).float().mean().item()
        # regret: loss of chosen alpha minus best
        best = trues.min(1).values
        chosen = trues.gather(1, preds.argmin(1, keepdim=True)).squeeze(1)
        regret = (chosen - best).mean().item() * ysd
    torch.save({'net': net.state_dict(), 'mu': mu, 'sd': sd, 'ymu': ymu, 'ysd': ysd},
               out)
    print('value net: top1-acc %.3f | mean regret %.4f (nats) | %d samples'
          % (acc, regret, n), flush=True)
    return acc, regret


def eval_frozen(ckpt, seed, steps, dev):
    ck = torch.load(ckpt, map_location='cpu', weights_only=False)
    net = Value(ck['net']['net.0.weight'].shape[1] - 1)
    net.load_state_dict(ck['net'])
    net.eval()
    mu = torch.tensor(ck['mu'], dtype=torch.float32)
    sd = torch.tensor(ck['sd'], dtype=torch.float32)
    data = load()
    split = int(0.9 * len(data))
    tr, va = data[:split], data[split:]
    torch.manual_seed(seed)
    m = GPT(Cfg()).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, betas=(0.9, 0.95), eps=1e-8)
    gen = torch.Generator().manual_seed(seed)
    hist, alphas = [], []
    for t in range(steps):
        x, y = mk(tr, gen, 8, dev)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(m(x).reshape(-1, 65), y.reshape(-1))
        loss.backward()
        a = 1.0
        if t >= 100:
            g = {n: p.grad.detach().clone() for n, p in m.named_parameters()}
            f = feats(m, g, opt, hist + [loss.item()], t, steps)
            xf = (torch.tensor(f, dtype=torch.float32) - mu) / sd
            with torch.no_grad():
                cand = torch.tensor(ALPHAS, dtype=torch.float32)
                pred = net(xf[None].repeat(len(ALPHAS), 1), cand)
                a = ALPHAS[int(pred.argmin())]
        for gp in opt.param_groups:
            gp['lr'] = lr_sched(t, steps) * a
        opt.step()
        hist.append(loss.item())
        alphas.append(a)
    m.eval()
    eg = torch.Generator().manual_seed(2024)
    tot = 0.0
    with torch.no_grad():
        for _ in range(20):
            xv, yv = mk(va, eg, 8, dev)
            tot += F.cross_entropy(m(xv).reshape(-1, 65), yv.reshape(-1)).item()
    val = tot / 20
    hist_a = np.array(alphas)
    print('EVAL seed %d | val %.4f | alpha mean %.3f std %.3f | frac(>1.5) %.2f'
          % (seed, val, hist_a.mean(), hist_a.std(), (hist_a > 1.5).mean()), flush=True)
    return val


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['train', 'eval'], required=True)
    ap.add_argument('--npz', default='data8.npz')
    ap.add_argument('--ckpt', default='ctrl.pt')
    ap.add_argument('--seeds', default='1337,1338,1339')
    ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--epochs', type=int, default=400)
    a = ap.parse_args()
    if a.mode == 'train':
        train_value(a.npz, a.ckpt, a.epochs)
    else:
        vals = [eval_frozen(a.ckpt, int(s), a.steps, 'cuda') for s in a.seeds.split(',')]
        print('MEAN %.4f' % (sum(vals) / len(vals)), flush=True)
