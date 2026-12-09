import os, math, torch
import torch.nn.functional as F
import ts_memattn as T

os.environ['MODE'] = 'mem'
cfg = T.Cfg(); cfg.check()
dev = 'cuda'
torch.manual_seed(0)
m = T.MemAttnGPT(cfg).to(dev).eval()
ids = torch.randint(0, 65, (1, 32), device=dev)
emb = m.tok(ids) + m.pos(torch.arange(32, device=dev))[None]
blk = m.blocks[0]

def parts(e):
    B, T, N = e.shape
    z = blk.ln(e)
    codes = z.reshape(B * T, N)
    p1 = F.unfold(blk.M1.unsqueeze(0), kernel_size=cfg.n, stride=cfg.stride1).reshape(cfg.C, cfg.n*cfg.n, cfg.s*cfg.s)
    p2 = F.unfold(blk.M2.unsqueeze(0), kernel_size=cfg.s, stride=cfg.stride2).reshape(cfg.C, cfg.s*cfg.s, cfg.n*cfg.n)
    f = torch.einsum('sn,cno->sco', codes, p1).reshape(B*T, cfg.C, cfg.s, cfg.s)
    h0 = F.gelu(f)
    h = (h0 + blk.lat_out(F.gelu(blk.lat_in(h0)))).reshape(B, T, cfg.C, cfg.s, cfg.s)
    q = blk.q(z); k = blk.k(z)
    w = torch.softmax(q @ k.transpose(1, 2) / math.sqrt(cfg.qk), dim=-1)
    mask = torch.tril(torch.ones(T, T, device=dev, dtype=torch.bool))
    w = w.masked_fill(~mask, 0.0)
    return w, h, p2, B, T

ids2 = ids.clone(); ids2[0, 17:] = torch.randint(0, 65, (15,), device=dev)
emb2 = m.tok(ids2) + m.pos(torch.arange(32, device=dev))[None]
with torch.no_grad():
    w1, h1, p2, B, T = parts(emb)
    w2, h2, _, _, _ = parts(emb2)
    print('w prefix identical:', torch.equal(w1[:, :17], w2[:, :17]))
    print('h prefix identical:', torch.equal(h1[:, :17], h2[:, :17]))
    print('h suffix max %.3e | any inf %s' % (h2[:, 17:].abs().max().item(), torch.isinf(h2).any().item()))
    e1 = torch.einsum('bij,bjcxy->bicxy', w1, h1)
    e2 = torch.einsum('bij,bjcxy->bicxy', w2, h2)
    print('einsum prefix diff %.3e' % (e1[:, :17] - e2[:, :17]).abs().max().item())
    b1 = torch.bmm(w1, h1.reshape(B, T, -1))
    b2 = torch.bmm(w2, h2.reshape(B, T, -1))
    print('bmm   prefix diff %.3e' % (b1[:, :17] - b2[:, :17]).abs().max().item())
