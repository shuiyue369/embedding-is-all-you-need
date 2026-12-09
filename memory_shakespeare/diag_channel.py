"""Reconcile the two channel statistics on the SAME tensor."""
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
print('layer | per-token ratio (mean) | frobenius ratio | 1^T G 1 / C^2 | eigvals')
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
        per_token = (y.sum(1).norm(dim=1) / y.norm(dim=2).sum(dim=1)).mean().item()
        frob = (y.sum(1).norm() / y.norm(dim=2).sum()).item()
        yc = y / y.norm(dim=2, keepdim=True)
        G = torch.einsum('scn,smn->cm', yc, yc) / S
        ones = torch.ones(cfg.n_channel, device=y.device)
        quad = (ones @ G @ ones / cfg.n_channel ** 2).item()
        ev = torch.linalg.eigvalsh(G).flip(0).tolist()
        print('L%d | %.4f | %.4f | %.4f | %s'
              % (li, per_token, frob, quad, ' '.join('%.2f' % v for v in ev)))
        h = u + model.eta_mem * blk.gamma * (y.sum(1) / math.sqrt(cfg.n_channel)).reshape(Bt, Tt, N)
print('note: 1^T G 1 / C^2 = E[||sum_c yhat_c||^2] / C^2 = (per-token ratio)^2 averaged over tokens')
