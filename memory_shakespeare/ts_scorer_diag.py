"""Diagnostics: attention entropy, correction magnitude, whether the MLP is used."""
import torch
import torch.nn.functional as F
from ts_patch import Cfg
from ts_scorer import Model

dev = 'cuda'
cfg = Cfg()
txt = open('data/tinyshakespeare/input.txt', encoding='utf-8').read()
chars = sorted(set(txt))
stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in txt], dtype=torch.long)
va = data[int(0.9 * len(data)):]


def batch(gen, n=6, block=64):
    ix = torch.randint(len(va) - block - 1, (n,), generator=gen)
    x = torch.stack([va[i:i + block] for i in ix]).to(dev)
    y = torch.stack([va[i + 1:i + block + 1] for i in ix]).to(dev)
    return x, y


for mode in ('dot', 'residual', 'mlp'):
    for seed in (1337, 1338, 1339):
        torch.manual_seed(1337)
        m = Model(cfg, mode).to(dev)
        m.load_state_dict(torch.load('runs_ts_scorer/sc_%s_s%d_best.pt' % (mode, seed),
                                     map_location='cpu', weights_only=False)['model'])
        m.eval()
        gen = torch.Generator().manual_seed(2024)
        ents, dz, cz = [], [], []
        with torch.no_grad():
            for _ in range(3):
                x, y = batch(gen)
                lg, st = m(x, return_stats=True)
                ents.append(st['ent']); dz.append(st['dot_std']); cz.append(st['corr_std'])
        g2 = m.attn.g2.weight.detach()
        g2n = float(g2.norm())
        ratio = (sum(cz) / len(cz)) / max(1e-9, sum(dz) / len(dz))
        print('%-8s s%d ent %.3f | dot std %.3f | corr std %.3f | ratio %.3f | ||g2|| %.4f'
              % (mode, seed, sum(ents) / len(ents), sum(dz) / len(dz), sum(cz) / len(cz),
                 ratio, g2n))
