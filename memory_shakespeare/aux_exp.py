# -*- coding: utf-8 -*-
"""Auxiliary-loss experiment on top of Wide-2: every intermediate block also
predicts the next token through the shared (tied) output head.
"""
import argparse
import glob
import math
import os
import time

import torch
import torch.nn.functional as F

import model50 as M
from data import SequentialFineweb, FinewebData


def forward_aux(model, idx, chunk, aux_w):
    B, T = idx.shape
    h = model.token_embedding(idx) + model.position_embedding(torch.arange(T, device=idx.device))[None]
    aux = []
    n = len(model.blocks)
    feat = None
    bal = None
    for li, blk in enumerate(model.blocks):
        if getattr(model, 'featpass', False):
            fin = model.w_feat(feat) if feat is not None else None
            h, feat = blk(h, model.eta_attn, model.eta_mem, chunk_size=chunk,
                          use_checkpoint=True, feat_in=fin, return_feat=True)
        else:
            h = blk(h, model.eta_attn, model.eta_mem, chunk_size=chunk, use_checkpoint=True)
        if getattr(blk.memory, 'route', False) or getattr(blk.memory, 'route_block', False):
            b = blk.last_balance
            bal = b if bal is None else bal + b
        if aux_w > 0 and li < n - 1:
            aux.append(h)
    if bal is not None:
        model.last_balance = bal
    logits = model.ln_f(h) @ model.token_embedding.weight.t()
    return logits, aux


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--aux', type=float, default=0.1)
    ap.add_argument('--tokens', type=float, default=3e7)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--block', type=int, default=1024)
    ap.add_argument('--chunk', type=int, default=256)
    ap.add_argument('--lr', type=float, default=6e-4)
    ap.add_argument('--min_lr', type=float, default=0.0)
    ap.add_argument('--warmup', type=int, default=200)
    ap.add_argument('--eval_every', type=int, default=500)
    ap.add_argument('--run_name', default='w2_aux')
    ap.add_argument('--seed', type=int, default=1337)
    ap.add_argument('--save_every', type=int, default=2000)
    ap.add_argument('--topk_frac', type=float, default=0.0)
    ap.add_argument('--latent_spatial', action='store_true')
    ap.add_argument('--featpass', action='store_true')
    ap.add_argument('--route', action='store_true')
    ap.add_argument('--route_k', type=int, default=2)
    ap.add_argument('--route_balance', type=float, default=0.01)
    ap.add_argument('--m', type=int, default=0)
    ap.add_argument('--stride1', type=int, default=0)
    ap.add_argument('--stride2', type=int, default=0)
    ap.add_argument('--recur', type=int, default=1)
    ap.add_argument('--route_block', action='store_true')
    ap.add_argument('--block_v', type=int, default=262)
    ap.add_argument('--block_stride', type=int, default=232)
    ap.add_argument('--block_random', action='store_true')
    ap.add_argument('--out_dir', default='/root/convmem/runs_w2')
    a = ap.parse_args()
    dev = 'cuda'
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    cfg = M.ConfigWide2()
    cfg.topk_frac = a.topk_frac
    cfg.latent_spatial = a.latent_spatial
    cfg.featpass = a.featpass
    cfg.route = a.route
    cfg.route_k = a.route_k
    cfg.route_balance = a.route_balance
    cfg.recur = a.recur
    cfg.route_block = a.route_block
    cfg.block_v = a.block_v
    cfg.block_stride = a.block_stride
    cfg.block_random = a.block_random
    if a.m:
        cfg.m = a.m
    if a.stride1:
        cfg.stride1 = a.stride1
    if a.stride2:
        cfg.stride2 = a.stride2
    cfg.check()
    model = M.MemoryGPT50(cfg).to(dev)
    print('%s | aux %.2f | params %d | layers %d'
          % (a.run_name, a.aux, sum(p.numel() for p in model.parameters()), cfg.n_layer), flush=True)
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
                    lg, _ = forward_aux(model, x, a.chunk, 0.0)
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
            lg, aux = forward_aux(model, x, a.chunk, a.aux)
        loss = F.cross_entropy(lg.float().reshape(-1, 50257), y.reshape(-1))
        aux_terms = []
        for h_l in aux:
            l_l = F.cross_entropy((model.ln_f(h_l) @ model.token_embedding.weight.t()).float().reshape(-1, 50257),
                                  y.reshape(-1))
            aux_terms.append(l_l)
        total = loss + a.aux * sum(aux_terms)
        if getattr(cfg, 'route', False) or getattr(cfg, 'route_block', False):
            total = total + a.route_balance * model.last_balance
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step > 0 and step % a.save_every == 0:
            torch.save({'model': model.state_dict(), 'step': step,
                        'opt': opt.state_dict()},
                       os.path.join(a.out_dir, a.run_name + '_step%d.pt' % step))
            print('saved checkpoint at step %d' % step, flush=True)
            olds = sorted(glob.glob(os.path.join(a.out_dir, a.run_name + '_step*.pt')))
            for old in olds[:-2]:
                os.remove(old)
        if step % a.eval_every == 0:
            v = evaluate()
            routed = getattr(cfg, 'route', False) or getattr(cfg, 'route_block', False)
            bal = float(model.last_balance) if routed else float('nan')
            msg = ('step %d/%d | main %.4f | aux0 %.4f | val %.4f | bal %.4f | lr %.2e | %.0f tok/s'
                   % (step, steps, loss.item(),
                      aux_terms[0].item() if aux_terms else float('nan'), v, bal, cur,
                      (step + 1) * tps / (time.time() - t0)))
            if a.recur > 1 and hasattr(model.blocks[0], 'last_stats'):
                st = model.blocks[0].last_stats
                msg = msg + ' | ' + ' '.join(
                    'r%d rel %.2e cosZ %.3f rms %.2f dcos %.3f dratio %.2f'
                    % (i, s[0], s[1], s[2], s[3], s[4]) for i, s in enumerate(st))
            print(msg, flush=True)
            log.write(msg + '\n')
            log.flush()
    torch.save({'model': model.state_dict(), 'step': steps, 'opt': opt.state_dict()},
               os.path.join(a.out_dir, a.run_name + '_final.pt'))
    v = evaluate(50)
    print('FINAL %s | val %.4f | ppl %.2f' % (a.run_name, v, math.exp(v)), flush=True)
    log.write('FINAL %s val %.4f\n' % (a.run_name, v))
    log.close()


if __name__ == '__main__':
    main()
