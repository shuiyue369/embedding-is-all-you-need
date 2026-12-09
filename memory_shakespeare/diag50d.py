import math
import torch
import torch.nn.functional as F
import model50 as M
from data import SequentialFineweb

ck = torch.load('/root/convmem/runs50b/run1/last.pt', map_location='cpu', weights_only=False)
cfg = M.Config50B()
torch.manual_seed(1337)
model = M.MemoryGPT50(cfg)
init = M.MemoryGPT50(cfg)
model.load_state_dict(ck['model'])
model = model.cuda().eval(); init = init.cuda()
ds = SequentialFineweb('/root/data/fineweb10B', 512, rank=0, world_size=1)
x, _ = ds.sample(2); x = x.cuda()
print('layer | ||M1|| | ||M1_init|| | ||M2|| | ||M2_init|| | ||F||/tok | ||H||/tok | ||Y||/tok | ||code||')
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
        y = torch.einsum('scn,cno->sco', hh.reshape(B*T, cfg.n_channel, cfg.s*cfg.s), p2)
        y = y.sum(1) / math.sqrt(cfg.n_channel)
        ntok = B*T
        print('L%d | %.1f | %.1f | %.1f | %.1f | %.3f | %.4f | %.3f | %.1f'
              % (li, mem.M1.norm().item(), init.blocks[li].memory.M1.norm().item(),
                 mem.M2.norm().item(), init.blocks[li].memory.M2.norm().item(),
                 f.norm().item()/math.sqrt(ntok), hh.norm().item()/math.sqrt(ntok),
                 y.norm().item()/math.sqrt(ntok), codes.norm().item()/math.sqrt(ntok)))
        h = u + model.eta_mem * blk.gamma * y.reshape(B, T, N)
