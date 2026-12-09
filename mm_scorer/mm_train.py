"""Train / self-check the MiniMind pairwise-scorer experiment."""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from mm_model import Cfg, GPT, Loader, FEAT_DIM, build

DATA = 'C:/Users/34318/Desktop/embedding is all you need/10.16/实验/minimind/data'
TRAIN = DATA + '/mm_train.npy'
VAL = DATA + '/mm_val.npy'


def val_batches(block, n_batches, batch):
    a = np.load(VAL, mmap_mode='r')
    out = []
    for i in range(n_batches):
        s = i * batch * block
        x = np.stack([np.asarray(a[s + j * block:s + j * block + block]) for j in range(batch)])
        y = np.stack([np.asarray(a[s + j * block + 1:s + j * block + 1 + block]) for j in range(batch)])
        out.append((torch.from_numpy(x.astype(np.int64)), torch.from_numpy(y.astype(np.int64))))
    return out


def evaluate(m, vbs, dev):
    m.eval()
    tot = 0.0
    with torch.inference_mode():
        for x, y in vbs:
            x, y = x.to(dev), y.to(dev)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                lg = m(x)
            tot += F.cross_entropy(lg.float().reshape(-1, 6400), y.reshape(-1)).item()
    m.train()
    return tot / len(vbs)


def selfcheck(cfg, dev):
    print('--- self-checks ---', flush=True)
    ok = True
    torch.manual_seed(1337)
    a = GPT(cfg, 'dot').to(dev).eval()
    torch.manual_seed(1337)
    b = GPT(cfg, 'all').to(dev).eval()
    x = torch.randint(0, 6400, (2, 64), device=dev)
    y = torch.randint(0, 6400, (2, 64), device=dev)
    with torch.inference_mode():
        la, lb = a(x), b(x)
    d1 = (la - lb).abs().max().item()
    print('1 zero-init logits maxdiff %.2e %s' % (d1, 'PASS' if d1 == 0 else 'FAIL'))
    ok &= d1 == 0
    ca = F.cross_entropy(la.float().reshape(-1, 6400), y.reshape(-1)).item()
    cb = F.cross_entropy(lb.float().reshape(-1, 6400), y.reshape(-1)).item()
    print('2 loss dot %.6f all %.6f diff %.2e %s' % (ca, cb, abs(ca - cb),
          'PASS' if abs(ca - cb) < 1e-6 else 'FAIL'))
    ok &= abs(ca - cb) < 1e-6
    x1 = torch.randint(0, 6400, (1, 64), device=dev)
    x2 = x1.clone()
    x2[0, 33:] = (x2[0, 33:] + 1) % 6400
    with torch.inference_mode():
        o1, o2 = b(x1), b(x2)
    d3 = (o1[:, :33] - o2[:, :33]).abs().max().item()
    print('3 causality maxdiff %.2e %s' % (d3, 'PASS' if d3 == 0 else 'FAIL'))
    ok &= d3 == 0
    g1 = torch.Generator().manual_seed(7)
    g2 = torch.Generator().manual_seed(7)
    tr = Loader(TRAIN, cfg.block)
    xa, ya = tr.batch(g1, 2)
    xb, yb = tr.batch(g2, 2)
    same = torch.equal(xa, xb) and torch.equal(ya, yb)
    print('4 batch alignment identical %s' % ('PASS' if same else 'FAIL'))
    ok &= same
    from mm_model import pair_features
    q = torch.randn(2, 8, 5, 32, device=dev)
    k = torch.randn(2, 8, 7, 32, device=dev)
    f = pair_features(q, k, 128, torch.randn(8, 8, device=dev))
    print('5 feature shape', tuple(f.shape), 'expected (2,8,5,7,%d) %s' % (FEAT_DIM,
          'PASS' if f.shape[-1] == FEAT_DIM else 'FAIL'))
    ok &= f.shape[-1] == FEAT_DIM
    m = GPT(cfg, 'all').to(dev)
    xb3, yb3 = xb.to(dev), yb.to(dev)
    lg = m(xb3)
    loss = F.cross_entropy(lg.float().reshape(-1, 6400), yb3.reshape(-1))
    loss.backward()
    finite = all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    g2n = m.blocks[0].attn.g2.weight.grad.abs().sum().item()
    print('6 numeric safety finite %s | g2 grad %.3e' % ('PASS' if finite else 'FAIL', g2n))
    ok &= finite
    print('--- self-check %s ---' % ('ALL PASS' if ok else 'FAILED'), flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['dot', 'all'], required=True)
    ap.add_argument('--seed', type=int, default=1337)
    ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--ctx', type=int, default=128)
    ap.add_argument('--micro', type=int, default=8)
    ap.add_argument('--accum', type=int, default=4)
    ap.add_argument('--lr', type=float, default=6e-4)
    ap.add_argument('--min_lr', type=float, default=6e-5)
    ap.add_argument('--warmup', type=int, default=200)
    ap.add_argument('--eval_every', type=int, default=250)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--resume', default='')
    ap.add_argument('--init_step', type=int, default=0)
    ap.add_argument('--out_dir', default='C:/Users/34318/Desktop/embedding is all you need/mm_scorer/runs')
    a = ap.parse_args()
    if a.smoke:
        a.steps = min(a.steps, 200)
    dev = 'cuda'
    cfg = Cfg()
    cfg.block = a.ctx
    assert selfcheck(cfg, dev), 'self-check failed, aborting'
    m = build(cfg, a.mode, a.seed).to(dev)
    start_step = 0
    best = 1e9
    ckpt = None
    if a.resume:
        ckpt = torch.load(a.resume, map_location='cpu', weights_only=False)
        m.load_state_dict(ckpt['model'])
        start_step = int(ckpt.get('step', 0))
        best = float(ckpt.get('best', 1e9))
        print('resumed from %s at step %d (best %.6f)' % (a.resume, start_step, best), flush=True)
    total = sum(p.numel() for p in m.parameters())
    train_p = sum(p.numel() for p in m.parameters() if p.requires_grad)
    print('params total %d | trainable %d | tokens/step %d | micro %d x accum %d'
          % (total, train_p, a.micro * cfg.block * a.accum, a.micro, a.accum), flush=True)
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
    if ckpt is not None and 'opt' in ckpt:
        opt.load_state_dict(ckpt['opt'])
    def lr_at(t):
        if t < a.warmup:
            return a.lr * (t + 1) / a.warmup
        p = (t - a.warmup) / max(1, a.steps - a.warmup)
        return a.min_lr + 0.5 * (a.lr - a.min_lr) * (1 + math.cos(math.pi * p))
    vbs = val_batches(cfg.block, 64, 8)    # 64x8x128 = 65,536 tokens
    loader = Loader(TRAIN, cfg.block)
    gen = torch.Generator().manual_seed(a.seed)
    if ckpt is not None and 'gen_state' in ckpt:
        gen.set_state(ckpt['gen_state'])
    tag = a.mode + ('_smoke' if a.smoke else '')
    run = 'mm_%s_s%d' % (tag, a.seed)
    os.makedirs(a.out_dir, exist_ok=True)
    csv = open(os.path.join(a.out_dir, run + '_val.csv'), 'w')
    csv.write('step,val\n')
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    for step in range(start_step, a.steps):
        for gp in opt.param_groups:
            gp['lr'] = lr_at(step)
        opt.zero_grad(set_to_none=True)
        tot_loss = 0.0
        for _ in range(a.accum):
            xb, yb = loader.batch(gen, a.micro)
            xb, yb = xb.to(dev), yb.to(dev)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                lg = m(xb)
            loss = F.cross_entropy(lg.float().reshape(-1, 6400), yb.reshape(-1)) / a.accum
            loss.backward()
            tot_loss += loss.item()
        gn = torch.nn.utils.clip_grad_norm_(
            [p for p in m.parameters() if p.requires_grad], 1.0)
        opt.step()
        if step % a.eval_every == 0 or step == a.steps - 1:
            v = evaluate(m, vbs, dev)
            csv.write('%d,%.6f\n' % (step, v)); csv.flush()
            payload = {'model': m.state_dict(), 'step': step, 'cfg': vars(cfg),
                       'opt': opt.state_dict(), 'gen_state': gen.get_state(),
                       'best': min(best, v), 'mode': a.mode, 'seed': a.seed}
            torch.save(payload, os.path.join(a.out_dir, run + '_last.pt'))
            if v < best:
                best = v
                torch.save(payload, os.path.join(a.out_dir, run + '_best.pt'))
            print('step %d | train %.4f | val %.4f | gn %.2f | %.0f tok/s | peak %.2f GB'
                  % (step, tot_loss, v, float(gn), (step + 1) * a.micro * cfg.block * a.accum
                     / (time.time() - t0), torch.cuda.max_memory_allocated() / 1e9), flush=True)
    torch.save({'model': m.state_dict(), 'step': a.steps, 'cfg': vars(cfg)},
               os.path.join(a.out_dir, run + '_final.pt'))
    print('FINAL %s | best %.6f | %.0f tok/s | peak %.2f GB' % (run, best,
          a.steps * a.micro * cfg.block * a.accum / (time.time() - t0),
          torch.cuda.max_memory_allocated() / 1e9), flush=True)
    json.dump({'run': run, 'mode': a.mode, 'seed': a.seed, 'best': best, 'total': total,
               'trainable': train_p, 'steps': a.steps},
              open(os.path.join(a.out_dir, run + '_result.json'), 'w'))
    csv.close()


if __name__ == '__main__':
    main()
