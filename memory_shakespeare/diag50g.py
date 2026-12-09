import math
import torch
import torch.nn.functional as F
import model50 as M
from data import SequentialFineweb

print('cudnn.allow_tf32            =', torch.backends.cudnn.allow_tf32)
print('matmul.allow_tf32           =', torch.backends.cuda.matmul.allow_tf32)
print('matmul.allow_bf16_reduced   =', torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
print('cudnn.conv.fp32_precision   =', getattr(torch.backends.cudnn.conv, 'fp32_precision', 'n/a'))

ck = torch.load('/root/convmem/runs50b/run1/last.pt', map_location='cpu', weights_only=False)
cfg = M.Config50B()
torch.manual_seed(1337)
model = M.MemoryGPT50(cfg)
model.load_state_dict(ck['model'])
model = model.cuda().eval()
ds = SequentialFineweb('/root/data/fineweb10B', 512, rank=0, world_size=1)
x, _ = ds.sample(4)
x = x.cuda()

print('\nlayer | cancel(raw) | cancel(no spatial DC) | cancel(no token DC) | sum(M2) | bf16-vs-fp32')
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
        def ratio(hv):
            y = torch.einsum('scn,cno->sco', hv.reshape(S, cfg.n_channel, cfg.s * cfg.s), p2)
            return (y.sum(1).norm() / y.norm(dim=2).sum()).item()
        r_raw = ratio(hh)
        h_sp = hh - hh.mean(dim=(-2, -1), keepdim=True)
        r_sp = ratio(h_sp)
        h_tok = hh - hh.mean(dim=0, keepdim=True)
        r_tok = ratio(h_tok)
        hb = hh.bfloat16()
        yb = torch.einsum('scn,cno->sco', hb.reshape(S, cfg.n_channel, cfg.s*cfg.s), p2.bfloat16()).float()
        yf = torch.einsum('scn,cno->sco', hh.reshape(S, cfg.n_channel, cfg.s*cfg.s), p2)
        err = (yb.sum(1) - yf.sum(1)).norm().item() / yf.sum(1).norm().item()
        print('L%d | %.4f | %.4f | %.4f | %+.2f | %.2e'
              % (li, r_raw, r_sp, r_tok, mem.M2.sum().item(), err))
        y = torch.einsum('scn,cno->sco', hh.reshape(S, cfg.n_channel, cfg.s*cfg.s), p2)
        h = u + model.eta_mem * blk.gamma * (y.sum(1) / math.sqrt(cfg.n_channel)).reshape(Bt, Tt, N)
print('reference: independent channels give %.3f' % (1/math.sqrt(cfg.n_channel)))
