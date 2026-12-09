"""Analysis: finals, paired curves, entropy, relpos, correction magnitude."""
import csv
import json
import math
import os
import numpy as np
import torch

from mm_model import Cfg, build, _ckpt

DATA = 'C:/Users/34318/Desktop/embedding is all you need/10.16/实验/minimind/data'
RUNS = os.path.join(os.path.dirname(__file__), 'runs')
dev = 'cuda'


def curve(run):
    p = os.path.join(RUNS, run + '_val.csv')
    if not os.path.exists(p):
        return []
    return [(int(r['step']), float(r['val'])) for r in csv.DictReader(open(p))]


def load_run(mode, seed, cfg):
    p = os.path.join(RUNS, 'mm_%s_s%d_best.pt' % (mode, seed))
    if not os.path.exists(p):
        return None
    m = build(cfg, mode, seed).to(dev)
    m.load_state_dict(torch.load(p, map_location='cpu', weights_only=False)['model'])
    m.eval()
    return m


def main():
    cfg = Cfg()
    summary = {}
    for seed in (1337, 1338, 1339):
        for mode in ('dot', 'all'):
            p = os.path.join(RUNS, 'mm_%s_s%d_result.json' % (mode, seed))
            if os.path.exists(p):
                summary[(mode, seed)] = json.load(open(p))
    print('== per-seed finals ==')
    diffs = []
    for seed in (1337, 1338, 1339):
        a = summary.get(('dot', seed))
        b = summary.get(('all', seed))
        if a and b:
            diffs.append(b['best'] - a['best'])
            print('seed %d | dot %.4f (ppl %.2f) | all %.4f (ppl %.2f) | diff %+.4f'
                  % (seed, a['best'], math.exp(a['best']), b['best'], math.exp(b['best']),
                     b['best'] - a['best']))
        else:
            print('seed %d | incomplete (dot %s, all %s)' % (seed, bool(a), bool(b)))
    if diffs:
        m = sum(diffs) / len(diffs)
        sd = (sum((d - m) ** 2 for d in diffs) / max(1, len(diffs) - 1)) ** 0.5
        print('mean diff %+.4f | sd %.4f' % (m, sd))
    print()
    print('== paired curves (all - dot, same step) ==')
    for seed in (1337, 1338, 1339):
        ca = dict(curve('mm_dot_s%d' % seed))
        cb = dict(curve('mm_all_s%d' % seed))
        steps = sorted(set(ca) & set(cb))
        if steps:
            print('seed %d: ' % seed + '  '.join('%d %+.3f' % (s, cb[s] - ca[s]) for s in steps))
    print()
    a = np.load(DATA + '/mm_val.npy', mmap_mode='r')
    vbs = []
    for i in range(4):
        s = i * 4 * 128
        x = np.stack([np.asarray(a[s + j * 128:s + j * 128 + 128]) for j in range(4)])
        vbs.append(torch.from_numpy(x.astype(np.int64)).to(dev))
    print('== attention entropy (mean over layers/heads/tokens) ==')
    for seed in (1337, 1338, 1339):
        rows = {}
        for mode in ('dot', 'all'):
            m = load_run(mode, seed, cfg)
            if m is None:
                continue
            vals = []
            with torch.inference_mode():
                for x in vbs:
                    st = []
                    m(x, st)
                    vals.append(torch.stack([s['ent'] for s in st]).mean().item())
            rows[mode] = sum(vals) / len(vals)
        if len(rows) == 2:
            print('seed %d | dot %.4f | all %.4f | diff %+.4f'
                  % (seed, rows['dot'], rows['all'], rows['all'] - rows['dot']))
    print()
    print('== relative-position bias by head (all run, seed 1337) ==')
    m = load_run('all', 1337, cfg)
    if m is not None:
        for li, b in enumerate(m.blocks):
            rb = b.attn.rel_bias.detach().float().cpu()
            T = cfg.block
            near = rb[:, T - 1:T + 2].mean().item()
            mid = rb[:, T - 1 - 16:T + 1 + 16].mean().item()
            far = torch.cat([rb[:, :T - 33], rb[:, T + 32:]], 1).mean().item()
            spread = rb.std(0).mean().item()
            print('layer %d | near %.4f mid %.4f far %.4f | head-spread %.4f'
                  % (li, near, mid, far, spread))


if __name__ == '__main__':
    main()
