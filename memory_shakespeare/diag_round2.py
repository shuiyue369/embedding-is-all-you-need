"""Diagnostics: (a) branch magnitude / channel / gradient split on the trained 4-layer
model, (b) does cosine-normalisation remove the init-scale blow-up?"""
import math
import torch
import torch.nn.functional as F
import model50 as M
from data import SequentialFineweb, FinewebData

dev = 'cuda'


def branch_stats(model, cfg, x, tag):
    print('-- %s --' % tag)
    print('layer | ||R||/||u|| | write eta*gamma*R/u | per-token channel ratio | gamma')
    with torch.no_grad():
        h = model.token_embedding(x) + model.position_embedding(torch.arange(x.shape[1], device=dev))[None]
        for li, blk in enumerate(model.blocks):
            u = h + model.eta_attn * blk.attn(blk.ln_attn(h))
            mem = blk.memory
            zn = blk.ln_mem(u)
            Bt, Tt, N = zn.shape
            S = Bt * Tt
            codes = zn.reshape(S, N)
            p1, p2 = mem._unfold(torch.float32)
            f = (codes @ p1).reshape(S, cfg.n_channel, cfg.s, cfg.s)
            h0 = F.gelu(f)
            hh = h0 + mem.latent_out(F.gelu(mem.latent_in(h0)))
            y = torch.einsum('scn,cno->sco', hh.reshape(S, cfg.n_channel, cfg.s * cfg.s), p2)
            r = y.sum(1) / math.sqrt(cfg.n_channel)
            ratio = r.norm().item() / u.norm().item()
            write = (model.eta_mem * blk.gamma).item() * ratio
            per_tok = (y.sum(1).norm(dim=1) / y.norm(dim=2).sum(dim=1)).mean().item()
            print('L%d | %.2f | %.3f | %.3f | %.3f'
                  % (li, ratio, write, per_tok, blk.gamma.item()))
            h = u + model.eta_mem * blk.gamma * r.reshape(Bt, Tt, N)


def grad_split(model, cfg, x, y, tag):
    groups = {}
    for nm, p in model.named_parameters():
        if 'embedding' in nm:
            g = 'embedding'
        elif '.attn.' in nm:
            g = 'attention'
        elif nm.endswith('M1'):
            g = 'M1'
        elif nm.endswith('M2'):
            g = 'M2'
        elif 'latent' in nm:
            g = 'latent'
        elif 'gamma' in nm or 'eta' in nm:
            g = 'gates'
        else:
            g = 'layernorm'
        groups.setdefault(g, []).append(p)
    model.zero_grad(set_to_none=True)
    model.train()
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        lg = model(x, chunk_size=256)
    loss = F.cross_entropy(lg.float().reshape(-1, cfg.vocab_size), y.reshape(-1))
    loss.backward()
    sq = 0.0
    per = {}
    for g, ps in groups.items():
        v = sum((p.grad.float() ** 2).sum().item() for p in ps if p.grad is not None)
        per[g] = math.sqrt(v)
        sq += v
    print('%s | loss %.4f | total grad %.3f' % (tag, loss.item(), math.sqrt(sq)))
    for g in ('embedding', 'attention', 'M1', 'M2', 'latent', 'layernorm', 'gates'):
        print('   %-10s %7.3f  (%5.1f%% of squared norm)' % (g, per[g], 100 * per[g] ** 2 / sq))


ds = SequentialFineweb('/root/data/fineweb10B', 512, rank=0, world_size=1)

print()
print('== init-scale test: does cosine scan remove the magnitude blow-up? ==')
for cs in (False, True):
    c2 = M.Config50B()
    c2.cos_scan = cs
    torch.manual_seed(1)
    m2 = M.MemoryGPT50(c2).cuda().eval()
    xx, yy = ds.sample(4)
    xx, yy = xx.cuda(), yy.cuda()
    branch_stats(m2, c2, xx, 'Config50B at INIT (cos_scan=%s)' % cs)
    grad_split(m2, c2, xx, yy, 'Config50B gradient split (cos_scan=%s)' % cs)
    del m2
    torch.cuda.empty_cache()
