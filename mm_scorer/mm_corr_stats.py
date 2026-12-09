import math
import numpy as np
import torch
from mm_model import Cfg, build

DATA = 'C:/Users/34318/Desktop/embedding is all you need/10.16/实验/minimind/data'
dev = 'cuda'
cfg = Cfg()
m = build(cfg, 'all', 1337).to(dev)
m.load_state_dict(torch.load('runs/mm_all_s1337_best.pt', map_location='cpu',
                             weights_only=False)['model'])
m.eval()
a = np.load(DATA + '/mm_val.npy', mmap_mode='r')
x = torch.stack([torch.from_numpy(np.asarray(a[i * 128:i * 128 + 128]).astype(np.int64))
                 for i in range(4)]).to(dev)
print('layer | dot std | corr std | ratio | per-head corr std')
with torch.inference_mode():
    xin = m.tok(x) + m.pos(torch.arange(128, device=dev))[None]
    for li, b in enumerate(m.blocks):
        h = b.ln1(xin)
        q, k, v = b.attn.qkv(h).split(256, dim=2)
        qh = q.view(4, 128, 8, 32).transpose(1, 2)
        kh = k.view(4, 128, 8, 32).transpose(1, 2)
        dot = qh @ kh.transpose(-2, -1) / math.sqrt(32)
        corr = b.attn._corr(qh, kh, 128)
        per = corr.std(dim=(0, 2, 3))
        print('%d | %.3f | %.3f | %.3f | %s' % (li, dot.std(), corr.std(),
              corr.std() / dot.std(), ' '.join('%.2f' % v for v in per)))
        xin = xin + b.attn(h)
        xin = xin + b.fc2(torch.nn.functional.gelu(b.fc1(b.ln2(xin))))
