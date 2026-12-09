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
ds = SequentialFineweb('/root/data/fineweb10B', 512, rank=0, world_size=1)
x, _ = ds.sample(4)
x = x.cuda()
print('layer | top-6 eigenvalues of channel Gram (sum=6) | rank-1 share')
with torch.no_grad():
    h = model.token_embedding(x) + model.position_embedding(torch.arange(x.shape[1], device='cuda'))[None]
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
        yc = y / y.norm(dim=2, keepdim=True)
        g = torch.einsum('scn,smn->cm', yc, yc) / S
        ev = torch.linalg.eigvalsh(g).flip(0)
        ev = ev / ev.sum() * cfg.n_channel
        vals = [float(v) for v in ev.flatten().tolist()]
        print('L%d | %s | %.3f' % (li, ' '.join('%.2f' % v for v in vals), vals[0] / cfg.n_channel))
        h = u + model.eta_mem * blk.gamma * (y.sum(1) / math.sqrt(cfg.n_channel)).reshape(Bt, Tt, N)
print('rank-1 = 1.000 ; independent channels = %.3f' % (1.0 / cfg.n_channel))
