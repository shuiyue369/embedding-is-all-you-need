import os, torch
import ts_memattn as T

os.environ['MODE'] = 'mem'
cfg = T.Cfg(); cfg.check()
dev = 'cuda'
torch.manual_seed(0)
m = T.MemAttnGPT(cfg).to(dev).eval()
ids = torch.randint(0, 65, (1, 32), device=dev)
emb = m.tok(ids) + m.pos(torch.arange(32, device=dev))[None]
blk = m.blocks[0]
with torch.no_grad():
    z = blk.ln(emb)
    q = blk.q(z); k = blk.k(z)
    w = torch.softmax(q @ k.transpose(1, 2) / (cfg.qk ** 0.5), dim=-1)
    mask = torch.tril(torch.ones(32, 32, device=dev, dtype=torch.bool))
    wm = w.masked_fill(~mask, 0.0)
print('row0 cols1-4:', [round(v, 6) for v in wm[0, 0, 1:5].tolist()])
print('row5 cols6-9:', [round(v, 6) for v in wm[0, 5, 6:10].tolist()])

ids2 = ids.clone(); ids2[0, 17:] = torch.randint(0, 65, (15,), device=dev)
emb2 = m.tok(ids2) + m.pos(torch.arange(32, device=dev))[None]
with torch.no_grad():
    b1 = blk(emb); b2 = blk(emb2)
print('single block prefix diff: %.3e' % (b1[0, :17] - b2[0, :17]).abs().max().item())
with torch.no_grad():
    o1 = m(ids); o2 = m(ids2)
print('full model prefix diff:   %.3e' % (o1[0, :17] - o2[0, :17]).abs().max().item())
