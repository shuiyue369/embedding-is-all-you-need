"""Online reward-trained LR scheduler on TinyShakespeare."""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from tiny import Cfg, GPT, Scheduler

DATA = 'C:/Users/34318/Desktop/embedding is all you need/memory_shakespeare/data/tinyshakespeare/input.txt'


def load():
    txt = open(DATA, encoding='utf-8').read()
    chars = sorted(set(txt))
    stoi = {c: i for i, c in enumerate(chars)}
    return torch.tensor([stoi[c] for c in txt], dtype=torch.long)


def batch(src, gen, n, block, dev):
    ix = torch.randint(len(src) - block - 1, (n,), generator=gen)
    x = torch.stack([src[i:i + block] for i in ix]).to(dev)
    y = torch.stack([src[i + 1:i + 1 + block] for i in ix]).to(dev)
    return x, y


def features(model, grads, opt, loss_hist, step, total, dev):
    names = [n for n, _ in model.named_parameters()]
    gsq = sum(float(grads[n].pow(2).sum()) for n in names)
    gnum = sum(grads[n].numel() for n in names)
    grms = math.sqrt(gsq / gnum + 1e-12)
    usq = 0.0
    unum = 0
    for gi, gp in enumerate(opt.param_groups):
        for pi, p in enumerate(gp['params']):
            st = opt.state.get(p, {})
            if 'exp_avg' in st:
                usq += float(st['exp_avg'].pow(2).sum())
            unum += p.numel()
    urms = math.sqrt(usq / max(1, unum) + 1e-12)
    l = loss_hist[-1]
    rel = (loss_hist[-2] - l) / (abs(loss_hist[-2]) + 1e-9) if len(loss_hist) > 1 else 0.0
    fast = loss_hist[-1]
    slow = sum(loss_hist[-50:]) / len(loss_hist[-50:])
    g = [math.log(l + 1e-9), math.log(l / (loss_hist[-2] + 1e-9)) if len(loss_hist) > 1 else 0.0,
         rel, math.log((fast + 1e-9) / (slow + 1e-9)), math.log(grms + 1e-12),
         math.log(urms + 1e-12), math.log1p(step) / math.log1p(total)]
    ls = []
    for li in range(model.cfg.n_layer):
        bn = [n for n in names if n.startswith('blocks.%d.' % li)]
        gv = [grads[n] for n in bn]
        pv = [dict(model.named_parameters())[n] for n in bn]
        gr = math.sqrt(sum(float(x.pow(2).sum()) for x in gv) / sum(x.numel() for x in gv) + 1e-12)
        pr = math.sqrt(sum(float(x.pow(2).sum()) for x in pv) / sum(x.numel() for x in pv) + 1e-12)
        ur = 0.0
        for n in bn:
            pp = dict(model.named_parameters())[n]
            st = opt.state.get(pp, {})
            if 'exp_avg' in st:
                ur += float(st['exp_avg'].pow(2).sum())
        ur = math.sqrt(ur / sum(x.numel() for x in pv) + 1e-12)
        ls += [math.log(gr + 1e-12), math.log(pr + 1e-12), math.log(ur + 1e-12),
               ur / (pr + 1e-12), math.log((gr + 1e-12) / (grms + 1e-12)),
               li / model.cfg.n_layer, float(model.cfg.n_layer)]
    return g + ls, len(g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['base', 'sched'], required=True)
    ap.add_argument('--inputs', choices=['full', 'global', 'layer'], default='full')
    ap.add_argument('--seed', type=int, default=1337)
    ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--min_lr', type=float, default=1e-4)
    ap.add_argument('--warmup', type=int, default=100)
    ap.add_argument('--sigma', type=float, default=0.35)
    ap.add_argument('--sched_lr', type=float, default=3e-3)
    ap.add_argument('--out_dir', default='C:/Users/34318/Desktop/embedding is all you need/lr_sched/runs')
    a = ap.parse_args()
    dev = 'cuda'
    data = load()
    split = int(0.9 * len(data))
    tr, va = data[:split], data[split:]
    torch.manual_seed(a.seed)
    m = GPT(Cfg()).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, betas=(0.9, 0.95), eps=1e-8)
    n_feat = {'full': 7 + 7 * Cfg().n_layer, 'global': 7,
              'layer': 7 * Cfg().n_layer}[a.inputs]
    sched = Scheduler(n_feat).to(dev)
    sopt = torch.optim.AdamW(sched.parameters(), lr=a.sched_lr)
    gen = torch.Generator().manual_seed(a.seed)
    def lr_at(t):
        if t < a.warmup:
            return a.lr * (t + 1) / a.warmup
        p = (t - a.warmup) / max(1, a.steps - a.warmup)
        return a.min_lr + 0.5 * (a.lr - a.min_lr) * (1 + math.cos(math.pi * p))
    hist, baseline = [], 1.0
    alphas = []
    t0 = time.time()
    for step in range(a.steps):
        x, y = batch(tr, gen, 8, 64, dev)
        opt.zero_grad(set_to_none=True)
        lg = m(x)
        loss = F.cross_entropy(lg.reshape(-1, 65), y.reshape(-1))
        loss.backward()
        if a.mode == 'base':
            for gp in opt.param_groups:
                gp['lr'] = lr_at(step)
            opt.step()
            hist.append(loss.item())
            continue
        grads = {n: p.grad.detach().clone() for n, p in m.named_parameters()}
        feats, nglob = features(m, grads, opt, hist + [loss.item()], step, a.steps, dev)
        if a.inputs == 'global':
            fv = torch.tensor(feats[:nglob], device=dev)
        elif a.inputs == 'layer':
            fv = torch.tensor(feats[nglob:], device=dev)
        else:
            fv = torch.tensor(feats, device=dev)
        mu = sched(fv)
        z = mu + a.sigma * torch.randn((), device=dev)
        alpha = 2.0 * torch.sigmoid(z)
        for gp in opt.param_groups:
            gp['lr'] = lr_at(step) * float(alpha)
        opt.step()
        with torch.no_grad():
            lg2 = m(x)
            loss2 = F.cross_entropy(lg2.reshape(-1, 65), y.reshape(-1)).item()
        r = (loss.item() - loss2) / (loss.item() + 1e-9)
        adv = r - baseline
        baseline = 0.95 * baseline + 0.05 * r
        logp_grad = (z.detach() - mu) / (a.sigma ** 2)
        sloss = -(adv * logp_grad) * mu
        sopt.zero_grad(set_to_none=True)
        sloss.backward()
        torch.nn.utils.clip_grad_norm_(sched.parameters(), 1.0)
        sopt.step()
        hist.append(loss.item())
        alphas.append(float(alpha))
    m.eval()
    eg = torch.Generator().manual_seed(2024)
    tot = 0.0
    with torch.no_grad():
        for _ in range(20):
            xv, yv = batch(va, eg, 8, 64, dev)
            tot += F.cross_entropy(m(xv).reshape(-1, 65), yv.reshape(-1)).item()
    val = tot / 20
    tag = '%s_%s_s%d' % (a.mode, a.inputs, a.seed)
    os.makedirs(a.out_dir, exist_ok=True)
    torch.save({'model': m.state_dict(), 'sched': sched.state_dict() if a.mode == 'sched' else None},
               os.path.join(a.out_dir, tag + '.pt'))
    out = {'tag': tag, 'mode': a.mode, 'inputs': a.inputs, 'seed': a.seed, 'val': val,
           'alpha_mean': float(np.mean(alphas)) if alphas else 1.0,
           'alpha_std': float(np.std(alphas)) if alphas else 0.0,
           'secs': time.time() - t0}
    json.dump(out, open(os.path.join(a.out_dir, tag + '.json'), 'w'))
    print('FINAL %s | val %.4f | alpha mean %.3f std %.3f | %.0f s'
          % (tag, val, out['alpha_mean'], out['alpha_std'], out['secs']), flush=True)


if __name__ == '__main__':
    main()
