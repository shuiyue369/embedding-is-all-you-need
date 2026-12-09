"""Per-token delta decomposition across recur iterations."""
import torch
import torch.nn.functional as F
import model50 as M
from data import FinewebData

cfg = type('C', (M.ConfigWide2,), dict(route=True, route_k=2, recur=3))()
cfg.check()
torch.manual_seed(1337)
model = M.MemoryGPT50(cfg).cuda()
ck = torch.load('/root/convmem/runs_route/route_recur3_30m_step2000.pt',
                map_location='cpu', weights_only=False)
model.load_state_dict(ck['model'])
model.eval()
T = 512
ds = FinewebData('/root/data/fineweb10B', T, val=True)
gen = torch.Generator().manual_seed(2024)

deltas = {i: [] for i in range(len(model.blocks))}
parts_r = {i: [] for i in range(len(model.blocks))}
parts_s = {i: [] for i in range(len(model.blocks))}
picks = {i: [] for i in range(len(model.blocks))}

with torch.no_grad():
    for _ in range(4):
        x, y = ds.sample(gen, 2)
        x = x.cuda().long()
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            h = model.token_embedding(x) + model.position_embedding(
                torch.arange(T, device='cuda'))[None]
            for bi, blk in enumerate(model.blocks):
                u = h + model.eta_attn * blk.attn(blk.ln_attn(h))
                z = u
                blk.memory._capture = True
                dl = []
                pr, ps, pk = [], [], []
                for r in range(3):
                    prev = z
                    delta = blk.memory(blk.ln_mem(z), chunk_size=256, use_checkpoint=False)
                    z = z + model.eta_mem * blk.gamma * delta
                    o, sh = blk.memory._parts
                    dl.append(((z - prev).float().reshape(-1, cfg.N)))
                    pr.append(o.float().reshape(-1, cfg.N))
                    ps.append(sh.float().reshape(-1, cfg.N))
                blk.memory._capture = False
                deltas[bi].append(torch.stack(dl))
                parts_r[bi].append(torch.stack(pr))
                parts_s[bi].append(torch.stack(ps))
                picks[bi].append(pk)
                h = z

for bi in range(len(model.blocks)):
    D = torch.cat(deltas[bi], dim=1)          # [3, Ntok, N]
    R_ = torch.cat(parts_r[bi], dim=1)
    S_ = torch.cat(parts_s[bi], dim=1)
    cos_tok = F.cosine_similarity(D[1], D[0], dim=-1)
    cos_tok2 = F.cosine_similarity(D[2], D[1], dim=-1)
    mu0 = D[0].mean(0, keepdim=True)
    mu1 = D[1].mean(0, keepdim=True)
    c_dm = F.cosine_similarity(D[1] - mu1, D[0] - mu0, dim=-1)
    cr = F.cosine_similarity(R_[1], R_[0], dim=-1)
    cs = F.cosine_similarity(S_[1], S_[0], dim=-1)
    same = float('nan')
    def q(t):
        v = t.flatten()
        return (float(v.mean()), float(v.quantile(0.1)), float(v.quantile(0.5)),
                float(v.quantile(0.9)))
    print('block%d' % bi)
    print('  per-token cos(d1,d0): mean %.3f  p10 %.3f  p50 %.3f  p90 %.3f' % q(cos_tok))
    print('  per-token cos(d2,d1): mean %.3f  p10 %.3f  p50 %.3f  p90 %.3f' % q(cos_tok2))
    print('  mean-removed cos(d1,d0): mean %.3f  p10 %.3f  p50 %.3f  p90 %.3f' % q(c_dm))
    print('  routed-only cos: mean %.3f | shared-only cos: mean %.3f' % (float(cr.mean()), float(cs.mean())))
    print('  routed energy share %.3f | block choice repeats between iter0/1: %.3f'
          % (float((R_[0].pow(2).sum() / (R_[0].pow(2).sum() + S_[0].pow(2).sum()))), same))
