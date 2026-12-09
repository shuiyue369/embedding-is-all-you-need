"""Multi-R eval + per-iteration DELTA diagnostics for the recur model."""
import argparse
import torch
import torch.nn.functional as F
import model50 as M
from data import FinewebData

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', required=True)
ap.add_argument('--run_recur', type=int, default=3)
ap.add_argument('--batches', type=int, default=20)
a = ap.parse_args()

cfg = type('C', (M.ConfigWide2,), dict(route=True, route_k=2, recur=a.run_recur))()
cfg.check()
torch.manual_seed(1337)
model = M.MemoryGPT50(cfg).cuda()
ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
model.load_state_dict(ck['model'])
model.eval()
print('loaded %s step %s' % (a.ckpt, ck.get('step')))

T = 512
ds = FinewebData('/root/data/fineweb10B', T, val=True)
gen = torch.Generator().manual_seed(2024)
batches = [ds.sample(gen, 4) for _ in range(a.batches)]


def val_at(R):
    for blk in model.blocks:
        blk.recur = R
    tot = 0.0
    with torch.no_grad():
        for x, y in batches:
            x, y = x.cuda().long(), y.cuda().long()
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                lg = model(x, chunk_size=256)
            tot += F.cross_entropy(lg.float().reshape(-1, 50257), y.reshape(-1)).item()
    return tot / len(batches)


print()
print('multi-R eval (identical cached batches):')
res = {}
for R in (1, 2, 3, 4, 6):
    v = val_at(R)
    res[R] = v
    print('  R=%d val %.4f' % (R, v))
base3 = res[3]
for R in (1, 2, 4, 6):
    print('  R=%d - R=3 : %+.4f' % (R, res[R] - base3))

print()
print('per-iteration DELTA diagnostics (R=%d):' % a.run_recur)
with torch.no_grad():
    for bi, blk in enumerate(model.blocks):
        acc = None
        for x, y in batches[:5]:
            x = x.cuda().long()
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                h = model.token_embedding(x) + model.position_embedding(
                    torch.arange(x.shape[1], device='cuda'))[None]
                for j, b2 in enumerate(model.blocks):
                    u = h + model.eta_attn * b2.attn(b2.ln_attn(h))
                    if j == bi:
                        break
                    h = u + model.eta_mem * b2.gamma * b2.memory(
                        b2.ln_mem(u), chunk_size=256, use_checkpoint=False)
                z = u
                ds_ = []
                for r in range(a.run_recur):
                    prev = z
                    delta = blk.memory(blk.ln_mem(z), chunk_size=256, use_checkpoint=False)
                    z = z + model.eta_mem * blk.gamma * delta
                    ds_.append((z - prev).float().flatten())
                row = [float(d.norm()) for d in ds_]
                cosd = [float(F.cosine_similarity(ds_[i + 1], ds_[i], dim=0))
                        for i in range(len(ds_) - 1)]
                ratios = [row[i + 1] / max(1e-9, row[i]) for i in range(len(row) - 1)]
                rel = [row[i] / max(1e-9, float(z.detach().norm())) for i in range(len(row))]
                znorm = float(z.float().norm())
                if acc is None:
                    acc = [[0.0] * len(row), [0.0] * len(cosd), [0.0] * len(ratios),
                           [0.0] * len(rel), 0.0]
                for i in range(len(row)):
                    acc[0][i] += row[i]
                    acc[3][i] += rel[i]
                for i in range(len(cosd)):
                    acc[1][i] += cosd[i]
                    acc[2][i] += ratios[i]
                acc[4] += znorm
        n = 5
        print(' block%d ||delta|| %s' % (bi, ' '.join('%.2f' % (v / n) for v in acc[0])))
        print('          cos(d_r,d_r+1) %s' % ' '.join('%.3f' % (v / n) for v in acc[1]))
        print('          norm ratio %s | ||Z|| %.1f' %
              (' '.join('%.2f' % (v / n) for v in acc[2]), acc[4] / n))
