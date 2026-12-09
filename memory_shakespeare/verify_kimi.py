"""Independent re-check of the code-space claims (no tokenizer needed)."""
import math
import torch
import torch.nn.functional as F
import model50 as M
from data import FinewebData

dev = 'cuda'
ck = torch.load('/root/convmem/runs50b/run1/last.pt', map_location='cpu', weights_only=False)
cfg = M.Config50B()
torch.manual_seed(0)
model = M.MemoryGPT50(cfg)
model.load_state_dict(ck['model'])
model = model.cuda().eval()
print('checkpoint step %s | layers %d | N=%d' % (ck.get('step'), cfg.n_layer, cfg.N))

T = 512
ds = FinewebData('/root/data/fineweb10B', T, val=True)
gen = torch.Generator().manual_seed(21)
NTOK = 160000
codes = None
tok_all = None
with torch.no_grad():
    for _ in range(NTOK // T):
        x, _ = ds.sample(gen, 1)
        x = x.cuda()
        h = model.token_embedding(x) + model.position_embedding(torch.arange(T, device=dev))[None]
        layer_codes = [h.reshape(-1, cfg.N)]
        for blk in model.blocks:
            u = h + model.eta_attn * blk.attn(blk.ln_attn(h))
            r = blk.memory(blk.ln_mem(u), chunk_size=256, use_checkpoint=False)
            h = u + model.eta_mem * blk.gamma * r
            layer_codes.append(h.reshape(-1, cfg.N))
        t = x.reshape(-1)
        if codes is None:
            codes = [c.cpu() for c in layer_codes]
            tok_all = t.cpu()
        else:
            codes = [torch.cat([a, c.cpu()]) for a, c in zip(codes, layer_codes)]
            tok_all = torch.cat([tok_all, t.cpu()])

print('collected %d tokens' % tok_all.numel())
names = ['emb'] + ['L%d' % i for i in range(cfg.n_layer)]

print('\n== effective dimension (participation ratio of covariance spectrum) ==')
for nm, c in zip(names, codes):
    x = c.float() - c.float().mean(0, keepdim=True)
    cov = (x.T @ x) / x.shape[0]
    ev = torch.linalg.eigvalsh(cov).clamp_min(0)
    pr = (ev.sum() ** 2 / (ev ** 2).sum()).item()
    print('  %-4s eff-dim %.1f / %d' % (nm, pr, cfg.N))

vals, counts = torch.unique(tok_all, return_counts=True)
keep = counts >= 200
vals, counts = vals[keep], counts[keep]
print('\ntokens with >=200 occurrences: %d' % vals.numel())

idx_of = {int(v): i for i, v in enumerate(vals)}
print('\n== identity decodability and same-token cosine ==')
print('  layer | same-token cos | diff-token cos | nearest-centroid acc')
for nm, c in zip(names, codes):
    cf = F.normalize(c.float(), dim=1)
    sums = torch.zeros(vals.numel(), cfg.N)
    cnt = torch.zeros(vals.numel())
    sel = torch.zeros(tok_all.numel(), dtype=torch.long)
    m = torch.zeros(tok_all.numel(), dtype=torch.bool)
    for i, v in enumerate(vals.tolist()):
        mask = tok_all == v
        sel[mask] = i
        m |= mask
    cf_sel = cf[m]
    sel_m = sel[m]
    cent = torch.zeros(vals.numel(), cfg.N)
    cent.index_add_(0, sel_m, cf_sel)
    cnt.index_add_(0, sel_m, torch.ones(sel_m.numel()))
    cent = F.normalize(cent / cnt[:, None], dim=1)
    same = (cf_sel * cent[sel_m]).sum(1).mean().item()
    sims = cf_sel @ cent.t()
    acc = (sims.argmax(1) == sel_m).float().mean().item()
    diff = (sims.sum() - sims.gather(1, sel_m[:, None]).sum()) / (sims.numel() - sims.shape[0])
    print('  %-4s | %+.3f | %+.3f | %.1f%%' % (nm, same, diff.item(), 100 * acc))

print('\n== cross-layer cosine at the same position ==')
for i in range(len(codes) - 1):
    a = F.normalize(codes[i].float(), dim=1)
    b = F.normalize(codes[i + 1].float(), dim=1)
    print('  %s -> %s : %.3f' % (names[i], names[i + 1], (a * b).sum(1).mean().item()))

print('\n== does the code amplify embedding-space cluster structure? ==')
top = vals[:500]
emb_c = F.normalize(codes[0].float(), dim=1)
cent = []
for v in top.tolist():
    mask = tok_all == v
    cent.append(emb_c[mask].mean(0))
cent = F.normalize(torch.stack(cent), dim=1)
torch.manual_seed(0)
centers = cent[torch.randperm(cent.shape[0])[:13]]
assign = (cent @ centers.t()).argmax(1)
for nm, c in zip(names, codes):
    cf = F.normalize(c.float(), dim=1)
    cents = []
    for k in range(13):
        mm = assign == k
        cents.append(F.normalize(cf[(tok_all[:, None] == top[mm]).any(1)].mean(0), dim=0))
    C = F.normalize(torch.stack(cents), dim=1)
    G = C @ C.t()
    off = (G.sum() - G.diag().sum()) / (13 * 12)
    within = G.diag().mean()
    print('  %-4s within %.3f | between %.3f | separation %.3f' % (nm, within, off, within - off))
