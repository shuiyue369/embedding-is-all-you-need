"""Unified eval + gamma-scaling control + per-token delta decomposition."""
import argparse
import torch
import torch.nn.functional as F
import model50 as M
from data import FinewebData

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', required=True)
ap.add_argument('--tag', default='model')
ap.add_argument('--run_recur', type=int, default=1)
ap.add_argument('--batches', type=int, default=12)
ap.add_argument('--block_random', action='store_true')
a = ap.parse_args()

kw = dict(route=True, route_k=2, recur=a.run_recur)
if a.block_random:
    kw = dict(route_block=True, block_v=262, block_stride=232, block_random=True,
              m=726, stride1=8, stride2=8, recur=a.run_recur)
cfg = type('C', (M.ConfigWide2,), kw)()
cfg.check()
torch.manual_seed(1337)
model = M.MemoryGPT50(cfg).cuda()
ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
model.load_state_dict(ck['model'])
model.eval()
print('=== %s | %s step %s ===' % (a.tag, a.ckpt.split('/')[-1], ck.get('step')))

T = 512
ds = FinewebData('/root/data/fineweb10B', T, val=True)
gen = torch.Generator().manual_seed(2024)
batches = [ds.sample(gen, 4) for _ in range(a.batches)]


def val_at(R, gamma_mult=1.0):
    for blk in model.blocks:
        blk.recur = R
    g0 = [float(blk.gamma) for blk in model.blocks]
    for i, blk in enumerate(model.blocks):
        blk.gamma.data.copy_(torch.tensor(g0[i] * gamma_mult, device=blk.gamma.device))
    tot = 0.0
    with torch.no_grad():
        for x, y in batches:
            x, y = x.cuda().long(), y.cuda().long()
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                lg = model(x, chunk_size=256)
            tot += F.cross_entropy(lg.float().reshape(-1, 50257), y.reshape(-1)).item()
    for i, blk in enumerate(model.blocks):
        blk.gamma.data.copy_(torch.tensor(g0[i], device=blk.gamma.device))
    return tot / len(batches)


print('R sweep:')
for R in (1, 2, 3, 4, 6):
    print('  R=%d  val %.4f' % (R, val_at(R)))

print('gamma scaling at R=1 (amplification control):')
for gm in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0):
    print('  gamma x%.1f  val %.4f' % (gm, val_at(1, gm)))
