import math, os, sys, torch
import torch.nn.functional as F
import ts_memattn as T

dev = 'cuda'
cfg = T.Cfg(); cfg.check()
tr, va, block = T.load_data('/root/convmem/data/tinyshakespeare/input.txt', cfg.block)
print('train chars %d | val chars %d' % (len(tr), len(va)))
print('uniform loss %.4f (ln 65)' % math.log(65))
for mode in ('mem', 'std'):
    os.environ['MODE'] = mode
    torch.manual_seed(0)
    m = T.MemAttnGPT(cfg).to(dev)
    m.eval()
    g = torch.Generator().manual_seed(1)
    v0 = T.evaluate(m, va, block, 12, 20, g, dev)
    t0 = T.evaluate(m, tr, block, 12, 20, g, dev)
    print('%-4s untrained: val %.4f  train %.4f' % (mode, v0, t0))
