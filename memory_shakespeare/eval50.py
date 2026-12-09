import math
import re
import sys
import torch
import torch.nn.functional as F
import model50 as M
from data import SequentialFineweb

path = sys.argv[1] if len(sys.argv) > 1 else '/root/convmem/runs50b/run1/last.pt'
ck = torch.load(path, map_location='cpu', weights_only=False)
cfg = M.Config50B()
torch.manual_seed(1337)
model = M.MemoryGPT50(cfg)
model.load_state_dict(ck['model'])
model = model.cuda().eval()
step = ck.get('step')
print('checkpoint step %s (%.1f%% of 61035), rnorm=%s' % (step, 100.0*step/61035, getattr(cfg,'rnorm',False)))

def evaluate(val, offset, nbatch=250, T=1024):
    ds = SequentialFineweb('/root/data/fineweb10B', T, rank=0, world_size=1, val=val, offset_tokens=offset)
    tot = 0.0; n = 0
    with torch.no_grad():
        for _ in range(nbatch):
            out = ds.sample(1)
            if out is None:
                break
            x, y = out
            x, y = x.cuda(), y.cuda()
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                logits = model(x, chunk_size=512, use_checkpoint=False)
            l = F.cross_entropy(logits.float().reshape(-1, cfg.vocab_size), y.reshape(-1))
            tot += l.item(); n += 1
    return tot / max(n, 1), n

v, nv = evaluate(True, 0)
seen = step * 16384
t, nt = evaluate(False, max(seen + 50_000_000, 0))
print('val loss   %.4f  (ppl %.2f, %d seqs x 1024)' % (v, math.exp(v), nv))
print('held-out train-slice loss %.4f  (offset %dM tokens, n=%d)' % (t, seen//10**6 + 50, nt))
print('gap %.4f' % (t - v))

rows = []
for line in open('/root/convmem/train50b.log'):
    m = re.search(r'step (\d+)/61035 \| loss ([0-9.]+)', line)
    if m:
        rows.append((int(m.group(1)), float(m.group(2))))
marks = [0, 2000, 5000, 10000, 15000, 20000, 25000, 30000]
print('\nsmoothed train-loss curve:')
for mk in marks:
    cand = [r for r in rows if r[0] <= mk]
    if cand:
        s, l = cand[-1]
        print('  step %6d (%5.1fM tok)  loss %.4f' % (s, s*16384/1e6, l))
