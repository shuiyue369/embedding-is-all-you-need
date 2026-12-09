"""Train the standard transformer with dot / full-feature scorer."""
import argparse
import json
import math
import os
import time

import torch
import torch.nn.functional as F

from ts_gpt_scorer import Cfg, GPT


def load(path):
    txt = open(path, encoding='utf-8').read()
    chars = sorted(set(txt))
    stoi = {c: i for i, c in enumerate(chars)}
    return torch.tensor([stoi[c] for c in txt], dtype=torch.long)


def batch(src, gen, n, block, dev):
    ix = torch.randint(len(src) - block - 1, (n,), generator=gen)
    x = torch.stack([src[i:i + block] for i in ix]).to(dev)
    y = torch.stack([src[i + 1:i + block + 1] for i in ix]).to(dev)
    return x, y


ap = argparse.ArgumentParser()
ap.add_argument('--mode', choices=['dot', 'all'], required=True)
ap.add_argument('--drop', default='')
ap.add_argument('--seed', type=int, default=1337)
ap.add_argument('--steps', type=int, default=2000)
ap.add_argument('--batch', type=int, default=8)
ap.add_argument('--block', type=int, default=64)
ap.add_argument('--lr', type=float, default=6e-4)
ap.add_argument('--min_lr', type=float, default=6e-5)
ap.add_argument('--warmup', type=int, default=100)
ap.add_argument('--out_dir', default='runs_gpt_scorer')
a = ap.parse_args()
dev = 'cuda'
cfg = Cfg()
data = load('data/tinyshakespeare/input.txt')
split = int(0.9 * len(data))
tr, va = data[:split], data[split:]
torch.manual_seed(a.seed)
m = GPT(cfg, a.mode, a.drop).to(dev)
tag = a.mode if not a.drop else '%s_minus_%s' % (a.mode, a.drop.replace(',', '_'))
run = 'gpt_%s_s%d' % (tag, a.seed)
tot_p = sum(p.numel() for p in m.parameters())
tr_p = sum(p.numel() for p in m.parameters() if p.requires_grad)
print('%s | total %d | trainable %d' % (run, tot_p, tr_p), flush=True)
decay, nodecay = [], []
for n, p in m.named_parameters():
    if not p.requires_grad:
        continue
    if n in ('tok.weight', 'pos.weight') or p.ndim < 2:
        nodecay.append(p)
    else:
        decay.append(p)
opt = torch.optim.AdamW([{'params': decay, 'weight_decay': 0.1},
                         {'params': nodecay, 'weight_decay': 0.0}],
                        lr=a.lr, betas=(0.9, 0.95), eps=1e-8)
def lr_at(t):
    if t < a.warmup:
        return a.lr * (t + 1) / a.warmup
    p = (t - a.warmup) / max(1, a.steps - a.warmup)
    return a.min_lr + 0.5 * (a.lr - a.min_lr) * (1 + math.cos(math.pi * p))
g = torch.Generator().manual_seed(a.seed)
os.makedirs(a.out_dir, exist_ok=True)
csv = open(os.path.join(a.out_dir, run + '_val.csv'), 'w')
csv.write('step,val\n')
best = 1e9
t0 = time.time()
torch.cuda.reset_peak_memory_stats()
for step in range(a.steps):
    for gp in opt.param_groups:
        gp['lr'] = lr_at(step)
    x, y = batch(tr, g, a.batch, a.block, dev)
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        lg = m(x)
    loss = F.cross_entropy(lg.float().reshape(-1, 65), y.reshape(-1))
    loss.backward()
    torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad], 1.0)
    opt.step()
    if step % 250 == 0 or step == a.steps - 1:
        eg = torch.Generator().manual_seed(2024)
        m.eval()
        vl = 0.0
        with torch.no_grad():
            for _ in range(20):
                xv, yv = batch(va, eg, a.batch, a.block, dev)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    lgv = m(xv)
                vl += F.cross_entropy(lgv.float().reshape(-1, 65), yv.reshape(-1)).item()
        vl /= 20
        m.train()
        csv.write('%d,%.6f\n' % (step, vl)); csv.flush()
        if vl < best:
            best = vl
            torch.save({'model': m.state_dict()}, os.path.join(a.out_dir, run + '_best.pt'))
        print('step %d | train %.4f | val %.4f | %.0f tok/s'
              % (step, loss.item(), vl, (step + 1) * a.batch * a.block / (time.time() - t0)), flush=True)
print('FINAL %s | best %.6f | %.0f tok/s | peak %.2f GB'
      % (run, best, a.steps * a.batch * a.block / (time.time() - t0),
         torch.cuda.max_memory_allocated() / 1e9), flush=True)
json.dump({'run': run, 'mode': a.mode, 'seed': a.seed, 'best': best,
           'total': tot_p, 'trainable': tr_p},
          open(os.path.join(a.out_dir, run + '_result.json'), 'w'))
csv.close()
