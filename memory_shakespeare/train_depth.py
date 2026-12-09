# -*- coding: utf-8 -*-
"""Depth experiment: 4-layer MemoryGPT vs 4-layer GPT-2, same tokens, same data order."""
import argparse
import math
import os
import time

import torch
import torch.nn.functional as F

from data import SequentialFineweb
from model import build_model


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kind', default='memory', choices=['memory', 'baseline'])
    ap.add_argument('--layers', type=int, default=4)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--block', type=int, default=1024)
    ap.add_argument('--chunk', type=int, default=256)
    ap.add_argument('--total_tokens', type=float, default=2e8)
    ap.add_argument('--lr', type=float, default=6e-4)
    ap.add_argument('--min_lr', type=float, default=0.0)
    ap.add_argument('--warmup', type=int, default=200)
    ap.add_argument('--run_name', default='depth4_mem')
    ap.add_argument('--out_dir', default='/root/convmem/runs_depth')
    ap.add_argument('--save_every', type=int, default=2000)
    ap.add_argument('--log_every', type=int, default=20)
    ap.add_argument('--cos_scan', action='store_true')
    return ap.parse_args()


def main():
    a = get_args()
    device = 'cuda'
    if a.kind == 'memory':
        kw = dict(model_seed=1337, n=24, m=1008, stride=24, n_layer=a.layers,
                  n_head=26, d_attn=1664, latent_mult=4, n_channel=4,
                  block_size=a.block)
        if a.cos_scan:
            kw['cos_scan'] = True
        model, cfg = build_model('memory', **kw)
    else:
        model, cfg = build_model('baseline', model_seed=1337, n_layer=a.layers,
                                 n_head=12, n_embd=768, mlp_hidden=3072,
                                 block_size=a.block)
    model = model.to(device)
    model.use_checkpoint = False
    npar = sum(p.numel() for p in model.parameters())
    print('%s | layers %d | params %d | tokens %g | lr %.1e -> %.1e'
          % (a.kind, a.layers, npar, a.total_tokens, a.lr, a.min_lr), flush=True)

    ds = SequentialFineweb('/root/data/fineweb10B', a.block, rank=0, world_size=1)
    tps = a.batch * a.block
    steps = int(a.total_tokens // tps)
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

    t0 = time.time()
    for step in range(steps):
        cur = lr_at(step)
        for g in opt.param_groups:
            g['lr'] = cur
        out = ds.sample(a.batch)
        if out is None:
            break
        x, y = out
        x, y = x.to(device), y.to(device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            if a.kind == 'memory':
                logits = model(x, chunk_size=a.chunk, use_checkpoint=True)
            else:
                logits = model(x)
        loss = F.cross_entropy(logits.float().reshape(-1, cfg.vocab_size), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % a.log_every == 0:
            msg = ('step %d/%d | loss %.4f | lr %.2e | %.0f tok/s | %.0f MB'
                   % (step, steps, loss.item(), cur, (step + 1) * tps / (time.time() - t0),
                      torch.cuda.max_memory_allocated() / 2 ** 20))
            print(msg, flush=True)
            log.write(msg + '\n')
            log.flush()
        if step > 0 and step % a.save_every == 0:
            torch.save({'model': model.state_dict(), 'step': step}, os.path.join(a.out_dir, a.run_name + '_last.pt'))
    torch.save({'model': model.state_dict(), 'step': steps}, os.path.join(a.out_dir, a.run_name + '_final.pt'))
    print('done in %.0f s' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
