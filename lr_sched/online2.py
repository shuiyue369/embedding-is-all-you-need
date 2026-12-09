"""Online LR-scheduler v2: held-out reward, log-multiplier, warmup freezes the controller."""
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


def feats(model, grads, opt, hist, step, total, mode):
    if mode == 'timeonly':
        return [math.log1p(step) / math.log1p(total), step / total], 2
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
    ls = []
    P = dict(model.named_parameters())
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
    return g + ls, len(g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['base', 'sched'], required=True)
    ap.add_argument('--inputs', choices=['full', 'global', 'layer', 'timeonly'], default='full')
    ap.add_argument('--seed', type=int, default=1337)
    ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--min_lr', type=float, default=1e-4)
    ap.add_argument('--warmup', type=int, default=100)
    ap.add_argument('--sigma', type=float, default=0.25)
    ap.add_argument('--sched_lr', type=float, default=3e-3)
    ap.add_argument('--l2', type=float, default=0.05)
    ap.add_argument('--holdout_every', type=int, default=200)
    ap.add_argument('--out_dir', default='C:/Users/34318/Desktop/embedding is all you need/lr_sched/runs2')
    a = ap.parse_args()
    dev = 'cuda'
    data = load()
    split = int(0.9 * len(data))
    tr, va = data[:split], data[split:]
    torch.manual_seed(a.seed)
    m = GPT(Cfg()).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, betas=(0.9, 0.95), eps=1e-8)
    n_feat = {'full': 7 + 7 * Cfg().n_layer, 'global': 7, 'layer': 7 * Cfg().n_layer,
              'timeonly': 2}[a.inputs]
    sched = Scheduler(n_feat).to(dev)
    sopt = torch.optim.AdamW(sched.parameters(), lr=a.sched_lr)
    gen = torch.Generator().manual_seed(a.seed)
    hgen = torch.Generator().manual_seed(a.seed + 999)
    def lr_at(t):
        if t < a.warmup:
            return a.lr * (t + 1) / a.warmup
        p = (t - a.warmup) / max(1, a.steps - a.warmup)
        return a.min_lr + 0.5 * (a.lr - a.min_lr) * (1 + math.cos(math.pi * p))
    hist, baseline = [], 1.0
    alphas = []
    hx, hy = batch(va, hgen, 8, 64, dev)
    t0 = time.time()
    for step in range(a.steps):
        if step % a.holdout_every == 0 and step > 0:
            hx, hy = batch(va, hgen, 8, 64, dev)
        x, y = batch(tr, gen, 8, 64, dev)
        opt.zero_grad(set_to_none=True)
        lg = m(x)
        loss = F.cross_entropy(lg.reshape(-1, 65), y.reshape(-1))
        loss.backward()
        if a.mode == 'base' or step < a.warmup:
            for gp in opt.param_groups:
                gp['lr'] = lr_at(step)
            opt.step()
            hist.append(loss.item())
            alphas.append(1.0)
            continue
        grads = {n: p.grad.detach().clone() for n, p in m.named_parameters()}
        fv_list, nglob = feats(m, grads, opt, hist + [loss.item()], step, a.steps, a.inputs)
        fv = torch.tensor(fv_list, device=dev)
        with torch.no_grad():
            lh_before = F.cross_entropy(m(hx).reshape(-1, 65), hy.reshape(-1)).item()
        mu = sched(fv)
        z = mu + a.sigma * torch.randn((), device=dev)
        alpha = torch.exp(torch.clamp(z, -0.7, 0.7))
        for gp in opt.param_groups:
            gp['lr'] = lr_at(step) * float(alpha)
        opt.step()
        with torch.no_grad():
            lh_after = F.cross_entropy(m(hx).reshape(-1, 65), hy.reshape(-1)).item()
        r = (lh_before - lh_after) / (lh_before + 1e-9)
        adv = r - baseline
        baseline = 0.95 * baseline + 0.05 * r
        logp_grad = (z.detach() - mu) / (a.sigma ** 2)
        sloss = -(adv * logp_grad) * mu + a.l2 * (mu ** 2).mean()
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
    out = {'tag': tag, 'mode': a.mode, 'inputs': a.inputs, 'seed': a.seed, 'val': val,
           'alpha_mean': float(np.mean(alphas)), 'alpha_std': float(np.std(alphas)),
           'alpha_min': float(np.min(alphas)), 'alpha_max': float(np.max(alphas)),
           'secs': time.time() - t0}
    json.dump(out, open(os.path.join(a.out_dir, tag + '.json'), 'w'))
    torch.save({'model': m.state_dict(), 'sched': sched.state_dict()},
               os.path.join(a.out_dir, tag + '.pt'))
    print('FINAL %s | val %.4f | alpha %.3f [%.2f, %.2f] | %.0f s'
          % (tag, val, out['alpha_mean'], out['alpha_min'], out['alpha_max'], out['secs']),
          flush=True)


if __name__ == '__main__':
    main()
