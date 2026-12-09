"""Routing usage + M1 spectrum diagnostics for a routed checkpoint."""
import argparse
import math
import torch
import torch.nn.functional as F
import model50 as M
from data import FinewebData

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', required=True)
ap.add_argument('--m', type=int, required=True)
ap.add_argument('--stride1', type=int, required=True)
ap.add_argument('--stride2', type=int, required=True)
ap.add_argument('--samples', type=int, default=120000)
a = ap.parse_args()

cfg = type('C', (M.ConfigWide2,), dict(m=a.m, stride1=a.stride1, stride2=a.stride2,
                                       route=True, route_k=2))()
cfg.check()
torch.manual_seed(1337)
model = M.MemoryGPT50(cfg).cuda()
ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
model.load_state_dict(ck['model'])
model.eval()
print('load %s step %s | m=%d s=%d n=%d' % (a.ckpt, ck.get('step'), a.m, cfg.s, cfg.n))

T = 512
ds = FinewebData('/root/data/fineweb10B', T, val=True)
gen = torch.Generator().manual_seed(77)
nb = max(1, a.samples // (4 * T))

def stats_for(block):
    mem = block.memory
    s = mem.s
    row_sum = torch.zeros(s, device='cuda')
    col_sum = torch.zeros(s, device='cuda')
    pair_cnt = {}
    ent_r = ent_c = 0.0
    n = 0
    with torch.no_grad():
        for _ in range(nb):
            x, _ = ds.sample(gen, 4)
            x = x.cuda().long()
            h = model.token_embedding(x) + model.position_embedding(torch.arange(T, device='cuda'))[None]
            for blk in model.blocks:
                u = h + model.eta_attn * blk.attn(blk.ln_attn(h))
                if blk is block:
                    codes = blk.ln_mem(u).reshape(-1, cfg.N).float()
                    break
                r = blk.memory(blk.ln_mem(u), chunk_size=256, use_checkpoint=False)
                h = u + model.eta_mem * blk.gamma * r
            rl = F.softmax(mem.router_row(codes), -1)
            cl = F.softmax(mem.router_col(codes), -1)
            row_sum += rl.sum(0)
            col_sum += cl.sum(0)
            pr = rl.mean(0)
            pc = cl.mean(0)
            ent_r += float(-(pr * (pr + 1e-12).log()).sum())
            ent_c += float(-(pc * (pc + 1e-12).log()).sum())
            p, q, gate, ir, ic = mem._route(codes)
            for pp, qq in zip(p.cpu().tolist(), q.cpu().tolist()):
                for u_, v_ in zip(pp, qq):
                    pair_cnt[(u_, v_)] = pair_cnt.get((u_, v_), 0) + 1
            n += 1
    tot = sum(pair_cnt.values())
    top = sorted(pair_cnt.values(), reverse=True)
    top1 = sum(top[:max(1, len(top) // 100)]) / max(1, tot)
    return dict(ent_row=ent_r / n / math.log(s), ent_col=ent_c / n / math.log(s),
                distinct=len(pair_cnt), pairs_possible=s * s, top1=top1, tot=tot)


for bi, block in enumerate(model.blocks):
    st = stats_for(block)
    print('block%d route: ent_row/logs %.4f ent_col/logs %.4f | distinct pairs %d/%d | top1%% share %.4f | n=%d'
          % (bi, st['ent_row'], st['ent_col'], st['distinct'], st['pairs_possible'], st['top1'], st['tot']))

print()
print('M1 spectrum:')
for bi, block in enumerate(model.blocks):
    M1 = block.memory.M1.detach().float()
    for c in range(M1.shape[0]):
        sv = torch.linalg.svdvals(M1[c])
        e = sv ** 2
        tot = e.sum()
        top1 = float(e[0] / tot)
        top100 = float(e[:100].sum() / tot)
        pr = float(tot ** 2 / (e ** 2).sum())
        if c in (0, M1.shape[0] // 2, M1.shape[0] - 1):
            print('  b%d c%d: top1 %.4f top100 %.4f eff-rank %.1f' % (bi, c, top1, top100, pr))
    rnd = torch.randn_like(M1[0]) / cfg.n
    sv = torch.linalg.svdvals(rnd)
    e = sv ** 2
    print('  b%d random ref: top1 %.4f top100 %.4f' % (bi, float(e[0] / e.sum()), float(e[:100].sum() / e.sum())))
