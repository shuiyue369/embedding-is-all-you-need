# -*- coding: utf-8 -*-
"""50M config A/B: plain dot-product scans vs cosine-normalised scans."""
import argparse
import math
import os
import time

import torch
import torch.nn.functional as F

import model50 as M
from data import SequentialFineweb, FinewebData


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cos', action='store_true')
    ap.add_argument('--tokens', type=float, default=5e7)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--block', type=int, default=1024)
    ap.add_argument('--chunk', type=int, default=256)
    ap.add_argument('--lr', type=float, default=6e-4)
    ap.add_argument('--min_lr', type=float, default=0.0)
    ap.add_argument('--warmup', type=int, default=200)
    ap.add_argument('--eval_every', type=int, default=250)
    ap.add_argument('--run_name', default='ab_base')
    ap.add_argument('--out_dir', default='/root/convmem/runs_ab')
    a = ap.parse_args()
    dev = 'cuda'
    cfg = M.Config50B()
    cfg.cos_scan = bool(a.cos)
    cfg.check()
    model = M.MemoryGPT50(cfg).to(dev)
    npar = sum(p.numel() for p in model.parameters())
    print('%s | cos_scan=%s | params %d' % (a.run_name, cfg.cos_scan, npar), flush=True)
    ds = SequentialFineweb('/root/data/fineweb10B', a.block, rank=0, world_size=1)
    vds = FinewebData('/root/data/fineweb10B', a.block, val=True)
    tps = a.batch * a.block
    steps = int(a.tokens // tps)
    decay = [p for p in model.parameters() if p.ndim >= 2]
    nodecay = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': 0.1},
                             {'params': nodecay, 'weight_decay': 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), eps=1e-8)
    os.makedirs(a.out_dir, exist_ok=True)
    log = open(os.path.join(a.out_dir, a.run_name + '.log'), 'w')

    def lr_at(step):
        if step < a.warmup:
            return a.lr * (step + 1) / a.warmup
        p = min(1.0, (step - a.warmup) / max(1, steps - a.warmup))
        return a.min_lr + 0.5 * (a.lr - a.min_lr) * (1 + math.cos(math.pi * p))

    vgen = torch.Generator().manual_seed(2024)

    def evaluate(iters=20):
        model.eval()
        tot = 0.0
        with torch.no_grad():
            for _ in range(iters):
                x, y = vds.sample(vgen, 4)
                x, y = x.to(dev), y.to(dev)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    lg = model(x, chunk_size=a.chunk)
                tot += F.cross_entropy(lg.float().reshape(-1, 50257), y.reshape(-1)).item()
        model.train()
        return tot / iters

    t0 = time.time()
    for step in range(steps):
        cur = lr_at(step)
        for g in opt.param_groups:
            g['lr'] = cur
        out = ds.sample(a.batch)
        if out is None:
            break
        x, y = out
        x, y = x.to(dev), y.to(dev)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            lg = model(x, chunk_size=a.chunk)
        loss = F.cross_entropy(lg.float().reshape(-1, 50257), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % a.eval_every == 0:
            v = evaluate()
            extra = ''
            if cfg.cos_scan:
                tm = model.blocks[0].memory.temp1
                tt = model.blocks[0].memory.temp2
                extra = ' | temp1 %.1f temp2 %.1f' % (tm.mean().item(), tt.mean().item())
            msg = ('step %d/%d | train %.4f | val %.4f | lr %.2e | %.0f tok/s%s'
                   % (step, steps, loss.item(), v, cur,
                      (step + 1) * tps / (time.time() - t0), extra))
            print(msg, flush=True)
            log.write(msg + '\n')
            log.flush()
    v = evaluate(50)
    print('FINAL %s | val %.4f | ppl %.2f' % (a.run_name, v, math.exp(v)), flush=True)
    log.write('FINAL %s val %.4f\n' % (a.run_name, v))
    log.close()


if __name__ == '__main__':
    main()
