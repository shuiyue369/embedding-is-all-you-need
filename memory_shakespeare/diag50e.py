import math
import torch
import torch.nn.functional as F
import model50 as M
from data import SequentialFineweb

ck = torch.load('/root/convmem/runs50b/run1/last.pt', map_location='cpu', weights_only=False)
cfg = M.Config50B()
torch.manual_seed(1337)
model = M.MemoryGPT50(cfg)
model.load_state_dict(ck['model'])
model = model.cuda()
print('checkpoint step', ck.get('step'))

ds = SequentialFineweb('/root/data/fineweb10B', 512, rank=0, world_size=1)
x, y = ds.sample(4)
x, y = x.cuda(), y.cuda()

groups = {}
for nm, p in model.named_parameters():
    if 'token_embedding' in nm or 'position_embedding' in nm:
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

print('\n== diagnostic A/B: common vs token-specific, channel alignment ==')
print('layer | ||R_perp||/||R|| | ||sum_c Y_c|| / sum_c ||Y_c||')
with torch.no_grad():
    h = model.token_embedding(x) + model.position_embedding(torch.arange(x.shape[1], device='cuda'))[None]
    for li, blk in enumerate(model.blocks):
        u = h + model.eta_attn * blk.attn(blk.ln_attn(h))
        mem = blk.memory; zn = blk.ln_mem(u)
        B, T, N = zn.shape
        codes = zn.reshape(B*T, N)
        p1, p2 = mem._unfold(torch.float32)
        f = (codes @ p1).reshape(B*T, cfg.n_channel, cfg.s, cfg.s)
        h0 = F.gelu(f)
        hh = h0 + mem.latent_out(F.gelu(mem.latent_in(h0)))
        yc = torch.einsum('scn,cno->sco', hh.reshape(B*T, cfg.n_channel, cfg.s*cfg.s), p2)
        r = (yc.sum(1) / math.sqrt(cfg.n_channel)).reshape(B*T, N)
        rc = r - r.mean(0, keepdim=True)
        align = yc.sum(1).norm().item() / yc.norm(dim=(2,)).sum().item()
        print('L%d | %.4f | %.4f' % (li, rc.norm().item()/r.norm().item(), align))
        h = u + model.eta_mem * blk.gamma * r.reshape(B, T, N)
print('(channels independent would give 1/sqrt(6) = 0.408)')

print('\n== diagnostic C: pre-clip gradient norms by parameter group ==')
model.train()
model.zero_grad(set_to_none=True)
with torch.amp.autocast('cuda', dtype=torch.bfloat16):
    logits = model(x, chunk_size=256, use_checkpoint=True)
loss = F.cross_entropy(logits.float().reshape(-1, cfg.vocab_size), y.reshape(-1))
loss.backward()
tot = 0.0
for g, ps in groups.items():
    n = torch.sqrt(sum((p.grad.float() ** 2).sum() for p in ps)).item()
    tot += n * n
    print('%-10s grad norm %8.3f' % (g, n))
print('total pre-clip norm %.3f (clip at 1.0)' % math.sqrt(tot))
