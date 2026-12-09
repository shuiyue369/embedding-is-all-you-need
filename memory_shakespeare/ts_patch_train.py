"""A/B experiment: within-token patch self-attention inside the memory module."""
import argparse
import json
import math
import os
import time

import torch
import torch.nn.functional as F

from ts_patch import Cfg, Model, PatchBranch


def load_data(path):
    txt = open(path, encoding='utf-8').read()
    chars = sorted(set(txt))
    stoi = {c: i for i, c in enumerate(chars)}
    return torch.tensor([stoi[c] for c in txt], dtype=torch.long), len(chars)


def build(cfg, mode, seed, dev):
    torch.manual_seed(seed)
    return Model(cfg, mode).to(dev)


def groups(model):
    decay, nodecay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n in ('tok.weight', 'pos.weight') or p.ndim < 2:
            nodecay.append(p)
        else:
            decay.append(p)
    return decay, nodecay


def report(model):
    tot = sum(p.numel() for p in model.parameters())
    tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('total %d | trainable %d' % (tot, tr))
    agg = {}
    for n, p in model.named_parameters():
        k = '.'.join(n.split('.')[:2]) if n.startswith('mem.') else n.split('.')[0]
        agg[k] = agg.get(k, 0) + p.numel()
    for k in sorted(agg):
        print('   %-16s %d' % (k, agg[k]))
    frozen = [n for n, p in model.named_parameters() if not p.requires_grad]
    print('frozen:', frozen if frozen else 'none')
    return tot, tr


def make_batch(src, gen, batch, block, dev):
    ix = torch.randint(len(src) - block - 1, (batch,), generator=gen)
    x = torch.stack([src[i:i + block] for i in ix]).to(dev)
    y = torch.stack([src[i + 1:i + block + 1] for i in ix]).to(dev)
    return x, y


def evaluate(model, va, gen, batch, block, dev, V, zero_delta=False):
    model.eval()
    tot = 0.0
    with torch.no_grad():
        for _ in range(20):
            x, y = make_batch(va, gen, batch, block, dev)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                lg = model(x)
            tot += F.cross_entropy(lg.float().reshape(-1, V), y.reshape(-1)).item()
    model.train()
    return tot / 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['off', 'on'], required=True)
    ap.add_argument('--seed', type=int, default=1337)
    ap.add_argument('--steps', type=int, default=2000)
    ap.add_argument('--batch', type=int, default=12)
    ap.add_argument('--block', type=int, default=64)
    ap.add_argument('--lr', type=float, default=6e-4)
    ap.add_argument('--min_lr', type=float, default=6e-5)
    ap.add_argument('--warmup', type=int, default=100)
    ap.add_argument('--qk_init', type=float, default=0.02)
    ap.add_argument('--qk_center', action='store_true')
    ap.add_argument('--run_name', default=None)
    ap.add_argument('--out_dir', default='runs_ts_patch')
    a = ap.parse_args()
    dev = 'cuda'
    cfg = Cfg()
    cfg.qk_init = a.qk_init
    cfg.qk_center = a.qk_center
    data, V = load_data('data/tinyshakespeare/input.txt')
    split = int(0.9 * len(data))
    tr, va = data[:split], data[split:]
    run = a.run_name or ('patch%s_s%d' % (a.mode, a.seed))
    model = build(cfg, a.mode, a.seed, dev)
    print('=== %s ===' % run)
    print('cfg: n=%d m=%d stride=%d C=%d d_attn=%d heads=%d block=%d steps=%d batch=%d lr=%.1e min_lr=%.1e warmup=%d'
          % (cfg.n, cfg.m, cfg.stride, cfg.C, cfg.d_attn, cfg.n_head, a.block, a.steps,
             a.batch, a.lr, a.min_lr, a.warmup))
    tot, trn = report(model)
    decay, nodecay = groups(model)
    print('optimizer groups: decay %d params, no-decay %d params'
          % (sum(p.numel() for p in decay), sum(p.numel() for p in nodecay)))
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': 0.1},
                             {'params': nodecay, 'weight_decay': 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), eps=1e-8)
    g = torch.Generator().manual_seed(a.seed)
    def lr_at(t):
        if t < a.warmup:
            return a.lr * (t + 1) / a.warmup
        p = (t - a.warmup) / max(1, a.steps - a.warmup)
        return a.min_lr + 0.5 * (a.lr - a.min_lr) * (1 + math.cos(math.pi * p))
    os.makedirs(a.out_dir, exist_ok=True)
    csv = open(os.path.join(a.out_dir, run + '_val.csv'), 'w')
    csv.write('step,val\n')
    json.dump({'run': run, 'mode': a.mode, 'seed': a.seed, 'params': tot,
               'trainable': trn, 'cfg': {k: getattr(cfg, k) for k in
               ('n', 'N', 'C', 'm', 'stride', 'd_attn', 'n_head', 'block')},
               'steps': a.steps, 'batch': a.batch, 'lr': a.lr, 'min_lr': a.min_lr,
               'warmup': a.warmup},
              open(os.path.join(a.out_dir, run + '_cfg.json'), 'w'))
    best = 1e9
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    for step in range(a.steps):
        for gp in opt.param_groups:
            gp['lr'] = lr_at(step)
        x, y = make_batch(tr, g, a.batch, a.block, dev)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            lg = model(x)
        loss = F.cross_entropy(lg.float().reshape(-1, V), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        if step % 250 == 0 or step == a.steps - 1:
            eg = torch.Generator().manual_seed(2024)
            v = evaluate(model, va, eg, a.batch, a.block, dev, V)
            csv.write('%d,%.6f\n' % (step, v))
            csv.flush()
            if v < best:
                best = v
                torch.save({'model': model.state_dict()}, os.path.join(a.out_dir, run + '_best.pt'))
            print('step %d | train %.4f | val %.4f | lr %.2e | %.0f tok/s' % (
                step, loss.item(), v, lr_at(step), (step + 1) * a.batch * a.block / (time.time() - t0)), flush=True)
    torch.save({'model': model.state_dict()}, os.path.join(a.out_dir, run + '_final.pt'))
    peak = torch.cuda.max_memory_allocated() / 1e9
    eg = torch.Generator().manual_seed(2024)
    final_v = evaluate(model, va, eg, a.batch, a.block, dev, V)
    print('FINAL %s | best %.6f | final %.6f | %.0f tok/s | peak %.2f GB'
          % (run, best, final_v, a.steps * a.batch * a.block / (time.time() - t0), peak), flush=True)
    with open(os.path.join(a.out_dir, run + '_result.json'), 'w') as f:
        json.dump({'run': run, 'best': best, 'final': final_v, 'peak_gb': peak,
                   'tok_s': a.steps * a.batch * a.block / (time.time() - t0)}, f)
    csv.close()


if __name__ == '__main__':
    main()
