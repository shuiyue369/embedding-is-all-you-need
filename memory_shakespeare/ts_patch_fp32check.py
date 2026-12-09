import math
import torch
import torch.nn.functional as F
from ts_patch import Cfg, Model
import ts_patch_shuffle as S

dev = 'cuda'
cfg = Cfg()
cfg.qk_init = 0.02
cfg.qk_center = False
txt = open('data/tinyshakespeare/input.txt', encoding='utf-8').read()
chars = sorted(set(txt))
stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in txt], dtype=torch.long)
va = data[int(0.9 * len(data)):]


def b(gen, n=12, block=64):
    ix = torch.randint(len(va) - block - 1, (n,), generator=gen)
    x = torch.stack([va[i:i + block] for i in ix]).to(dev)
    y = torch.stack([va[i + 1:i + block + 1] for i in ix]).to(dev)
    return x, y


def val32(m, mode, n=20):
    orig = m.patch.forward
    m.patch.forward = S.patched_forward(m.patch, mode, [None])
    gen = torch.Generator().manual_seed(2024)
    tot = 0.0
    with torch.no_grad():
        for _ in range(n):
            x, y = b(gen)
            lg = m(x)
            tot += F.cross_entropy(lg.reshape(-1, 65), y.reshape(-1)).item()
    m.patch.forward = orig
    return tot / n


torch.manual_seed(1337)
m = Model(cfg, 'on').to(dev)
m.load_state_dict(torch.load('runs_ts_patch/patchon_s1337_best.pt', map_location='cpu',
                             weights_only=False)['model'])
m.eval()
vn = val32(m, 'normal')
vu = val32(m, 'uniform')
vs = val32(m, 'shuffle')
print('fp32 qk0.02 s1337 normal %.4f | uniform %+.4f | shuffle %+.4f' % (vn, vu - vn, vs - vn))
