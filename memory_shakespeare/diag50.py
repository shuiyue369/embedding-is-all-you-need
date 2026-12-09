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
model = model.cuda().eval()
init = init.cuda()
print('checkpoint step', ck.get('step'))

ds = SequentialFineweb('/root/data/fineweb10B', 512, rank=0, world_size=1)
x, _ = ds.sample(2)
x = x.cuda()

n, m, s, C = cfg.n, cfg.m, cfg.s, cfg.n_channel
st1, st2 = cfg.stride1, cfg.stride2
k1 = (m - n) // st1 + 1
k2 = (m - s) // st2 + 1

def cov_map(m, nwin, k, st):
    c = torch.zeros(m, m)
    for u in range(nwin):
        for v in range(nwin):
            c[u*st:u*st+k, v*st:v*st+k] += 1
    return c

cov1 = cov_map(m, k1, n, st1).cuda()
cov2 = cov_map(m, k2, s, st2).cuda()
print('M1: %d windows of %d at stride %d -> coverage %.2f%%, max reuse %d'
      % (k1, n, st1, 100*(cov1>0).float().mean(), int(cov1.max())))
print('M2: %d windows of %d at stride %d -> coverage %.2f%%, max reuse %d'
      % (k2, s, st2, 100*(cov2>0).float().mean(), int(cov2.max())))

def effrank(w):
    sv = torch.linalg.svdvals(w.float())
    return (sv.sum() ** 2 / (sv ** 2).sum()).item()

with torch.no_grad():
    h = model.token_embedding(x) + model.position_embedding(torch.arange(x.shape[1], device='cuda'))[None]
    for li, blk in enumerate(model.blocks):
        u = h + model.eta_attn * blk.attn(blk.ln_attn(h))
        zn = blk.ln_mem(u)
        mem = blk.memory
        B, T, N = zn.shape
        codes = zn.reshape(B*T, N)
        p1, p2 = mem._unfold(torch.float32)
        f = (codes @ p1).reshape(B*T, C, s, s)
        h0 = F.gelu(f)
        hh = h0 + mem.latent_out(F.gelu(mem.latent_in(h0)))
        kern1 = codes.abs().mean(0).reshape(n, n)
        kern2 = hh.abs().mean(0).mean(0)
        act1 = torch.zeros(m, m, device='cuda')
        act2 = torch.zeros(m, m, device='cuda')
        for i in range(k1):
            for j in range(k1):
                act1[i*st1:i*st1+n, j*st1:j*st1+n] += kern1
        for i in range(k2):
            for j in range(k2):
                act2[i*st2:i*st2+s, j*st2:j*st2+s] += kern2
        med1 = act1[cov1 > 0].mean(); med2 = act2[cov2 > 0].mean()
        used1 = ((act1 > 0.25*med1) & (cov1 > 0)).float().sum() / (cov1 > 0).float().sum()
        used2 = ((act2 > 0.25*med2) & (cov2 > 0)).float().sum() / (cov2 > 0).float().sum()
        d1 = (mem.M1 - init.blocks[li].memory.M1).abs()
        d2 = (mem.M2 - init.blocks[li].memory.M2).abs()
        std1 = (1.0 / n); std2 = (1.0 / s)
        rnd1 = effrank(init.blocks[li].memory.M1[0])
        rnd2 = effrank(init.blocks[li].memory.M2[0])
        print('L%d | M1 used %.1f%% moved %.1f%% |dW|/std %.2f effrank %.0f (rand %.0f)'
              ' | M2 used %.1f%% moved %.1f%% |dW|/std %.2f effrank %.0f (rand %.0f)'
              % (li, 100*used1, 100*(d1 > 0.1*std1).float().mean(), d1.mean()/std1,
                 effrank(mem.M1[0]), rnd1,
                 100*used2, 100*(d2 > 0.1*std2).float().mean(), d2.mean()/std2,
                 effrank(mem.M2[0]), rnd2))
        y = torch.einsum('scn,cno->sco', hh.reshape(B*T, C, s*s), p2).sum(1) / math.sqrt(C)
        h = u + model.eta_mem * blk.gamma * y.reshape(B, T, N)
    print('eta_mem %.3f eta_attn %.3f gamma %s' % (model.eta_mem.item(), model.eta_attn.item(),
          [round(b.gamma.item(), 3) for b in model.blocks]))
