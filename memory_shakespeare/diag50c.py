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
model = model.cuda().eval()
print('checkpoint step', ck.get('step'))

ds = SequentialFineweb('/root/data/fineweb10B', 512, rank=0, world_size=1)
x, _ = ds.sample(2)
x = x.cuda()

print('layer | ||R||/||u|| | mean(R)/std(R) | sum(M2) | mean(H) | gamma')
with torch.no_grad():
    h = model.token_embedding(x) + model.position_embedding(torch.arange(x.shape[1], device='cuda'))[None]
    for li, blk in enumerate(model.blocks):
        u = h + model.eta_attn * blk.attn(blk.ln_attn(h))
        mem = blk.memory
        zn = blk.ln_mem(u)
        B, T, N = zn.shape
        codes = zn.reshape(B*T, N)
        p1, p2 = mem._unfold(torch.float32)
        f = (codes @ p1).reshape(B*T, cfg.n_channel, cfg.s, cfg.s)
        h0 = F.gelu(f)
        hh = h0 + mem.latent_out(F.gelu(mem.latent_in(h0)))
        y = torch.einsum('scn,cno->sco', hh.reshape(B*T, cfg.n_channel, cfg.s*cfg.s), p2)
        y = y.sum(1) / math.sqrt(cfg.n_channel)
        r = y.reshape(B, T, N)
        print('L%d | %.2f | %+.3f | %+.2f | %.4f | %.3f'
              % (li, r.norm().item()/u.norm().item(),
                 r.mean().item()/r.std().item(),
                 mem.M2.sum().item(), h0.mean().item(), blk.gamma.item()))
        h = u + model.eta_mem * blk.gamma * r
