"""Diagnostics for the full-feature scorer on the standard transformer."""
import torch
import torch.nn.functional as F
from ts_gpt_scorer import Cfg, GPT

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


for seed in (1337, 1338, 1339):
    torch.manual_seed(1337)
    m = GPT(cfg, 'all').to(dev)
    m.load_state_dict(torch.load('runs_gpt_scorer/gpt_all_s%d_best.pt' % seed,
                                 map_location='cpu', weights_only=False)['model'])
    m.eval()
    gen = torch.Generator().manual_seed(2024)
    ents, ratios, rb = [], [], []
    with torch.no_grad():
        for _ in range(3):
            x, y = batch(gen)
            lg, sts = m(x, return_stats=True)
            for st in sts:
                ents.append(st['ent'])
                ratios.append(st['corr_std'] / max(1e-9, st['dot_std']))
    rb = m.blocks[0].attn.rel_bias.detach()
    # structure of the learned relative-position bias
    near = rb[:, 64 - 4:64 + 5].mean().item()
    far = torch.cat([rb[:, :40], rb[:, -40:]], 1).mean().item()
    spread = rb.std(0).mean().item()
    print('s%d | attn entropy %.3f | corr/dot %.2f | relbias near %.3f far %.3f | head-spread %.4f'
          % (seed, sum(ents) / len(ents), sum(ratios) / len(ratios), near, far, spread))
