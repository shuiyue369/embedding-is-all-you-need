# -*- coding: utf-8 -*-
"""Depth experiment: 4-layer MemoryGPT (n=24, m=1008, C=4) vs 4-layer GPT-2.

Both train on the same FineWeb sequential stream, same tokens, same LR schedule,
and are validated on the same held-out windows every eval_every steps.
"""
import argparse
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

import model50 as M
from data import SequentialFineweb, FinewebData


class Cfg124L4(M.ConfigBase):
    n_layer = 4
    n = 24
    N = 576
    n_channel = 4
    m = 1008
    stride1 = 24
    stride2 = 42
    d_attn = 1664
    n_head = 26
    head_dim = 64
    latent_hidden = 16


class GPT2(nn.Module):
    def __init__(self, vocab=50257, block=1024, layers=4, heads=12, d=768, hidden=3072):
        super().__init__()
        self.block = block
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(block, d)
        nn.init.normal_(self.tok.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)
        self.blocks = nn.ModuleList()
        for _ in range(layers):
            self.blocks.append(nn.ModuleDict({
                'ln1': nn.LayerNorm(d),
                'attn': nn.Linear(d, 3 * d, bias=False),
                'proj': nn.Linear(d, d, bias=False),
                'ln2': nn.LayerNorm(d),
                'fc': nn.Linear(d, hidden, bias=False),
                'fc2': nn.Linear(hidden, d, bias=False),
            }))
        self.lnf = nn.LayerNorm(d)
        self.heads = heads
        self.d = d
        self.apply(lambda m: nn.init.normal_(m.weight, std=0.02) if isinstance(m, nn.Linear) else None)

    def forward(self, idx):
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))[None]
        hs = self.d // self.heads
        for blk in self.blocks:
            z = blk['ln1'](x)
            q, k, v = blk['attn'](z).split(self.d, dim=2)
            q = q.view(B, T, self.heads, hs).transpose(1, 2)
            k = k.view(B, T, self.heads, hs).transpose(1, 2)
            v = v.view(B, T, self.heads, hs).transpose(1, 2)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            a = a.transpose(1, 2).contiguous().view(B, T, self.d)
            x = x + blk['proj'](a)
            h = blk['ln2'](x)
            x = x + blk['fc2'](F.gelu(blk['fc'](h)))
        return self.lnf(x) @ self.tok.weight.t()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kind', choices=['memory', 'gpt2', 'wide2'], default='memory')
    ap.add_argument('--layers', type=int, default=4)
    ap.add_argument('--total_tokens', type=float, default=2e8)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--block', type=int, default=1024)
    ap.add_argument('--chunk', type=int, default=256)
    ap.add_argument('--lr', type=float, default=6e-4)
    ap.add_argument('--min_lr', type=float, default=0.0)
    ap.add_argument('--warmup', type=int, default=200)
    ap.add_argument('--eval_every', type=int, default=500)
    ap.add_argument('--run_name', default='depth4_mem')
    ap.add_argument('--out_dir', default='/root/convmem/runs_depth')
    a = ap.parse_args()
    dev = 'cuda'
    if a.kind == 'wide2':
        cfg = M.ConfigWide2()
        cfg.n_layer = a.layers
        cfg.check()
        model = M.MemoryGPT50(cfg).to(dev)
        npar = sum(p.numel() for p in model.parameters())
        print('wide2 L%d | params %d | s=%d strides=(%d,%d) | cos_scan=%s'
              % (a.layers, npar, cfg.s, cfg.stride1, cfg.stride2, cfg.cos_scan), flush=True)
    elif a.kind == 'memory':
        cfg = Cfg124L4()
        cfg.n_layer = a.layers
        cfg.check()
        model = M.MemoryGPT50(cfg).to(dev)
        npar = sum(p.numel() for p in model.parameters())
        print('memory L%d | params %d | s=%d strides=(%d,%d)'
              % (a.layers, npar, cfg.s, cfg.stride1, cfg.stride2), flush=True)
    else:
        model = GPT2(layers=a.layers, block=a.block).to(dev)
        cfg = None
        print('gpt2 L%d | params %d' % (a.layers, sum(p.numel() for p in model.parameters())), flush=True)
    ds = SequentialFineweb('/root/data/fineweb10B', a.block, rank=0, world_size=1)
    vds = FinewebData('/root/data/fineweb10B', a.block, val=True)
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

    vgen = torch.Generator().manual_seed(2024)
    def evaluate(iters=20):
        model.eval()
        tot = 0.0
        with torch.no_grad():
            for _ in range(iters):
                x, y = vds.sample(vgen, 4)
                x, y = x.to(dev), y.to(dev)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    lg = model(x, chunk_size=a.chunk) if cfg is not None else model(x)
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
            lg = model(x, chunk_size=a.chunk) if cfg is not None else model(x)
        loss = F.cross_entropy(lg.float().reshape(-1, 50257), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % a.eval_every == 0:
            v = evaluate()
            msg = ('step %d/%d | train %.4f | val %.4f | lr %.2e | %.0f tok/s | %.0f MB'
                   % (step, steps, loss.item(), v, cur,
                      (step + 1) * tps / (time.time() - t0),
                      torch.cuda.max_memory_allocated() / 2 ** 20))
            print(msg, flush=True)
            log.write(msg + '\n')
            log.flush()
    v = evaluate(50)
    print('FINAL %s | val %.4f | %.0f s' % (a.run_name, v, time.time() - t0), flush=True)
    log.write('FINAL %s val %.4f\n' % (a.run_name, v))
    log.close()


if __name__ == '__main__':
    main()
