import os, torch
import ts_memattn as T

os.environ.setdefault('MODE', 'mem')
cfg = T.Cfg(); cfg.check()
dev = 'cuda'
torch.manual_seed(0)
m = T.MemAttnGPT(cfg).to(dev).eval()

x = torch.randint(0, 65, (1, 32), device=dev)
with torch.no_grad():
    a = m(x)
x2 = x.clone()
x2[0, 17:] = torch.randint(0, 65, (15,), device=dev)
with torch.no_grad():
    b = m(x2)
d = (a[0, :17] - b[0, :17]).abs().max().item()
df = (a[0, 17:] - b[0, 17:]).abs().max().item()
print('%s: prefix diff %.3e | suffix diff %.3e' % (m.mode, d, df))

tr, va, block = T.load_data('/root/convmem/data/tinyshakespeare/input.txt', cfg.block)
g = torch.Generator().manual_seed(1)
print('untrained val %.4f (uniform %.4f)' % (T.evaluate(m, va, block, 12, 20, g, dev), 4.1744))
