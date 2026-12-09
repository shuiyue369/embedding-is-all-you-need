"""Zero-training test: does the token-constant part of the memory write carry information?

For each layer compare val loss with (a) the full write, (b) the write with its
token-mean removed (the constant component), (c) the constant only.
"""
import math
import torch
import torch.nn.functional as F
import model50 as M
from data import FinewebData

dev = 'cuda'
ck = torch.load('/root/convmem/runs50b/run1/last.pt', map_location='cpu', weights_only=False)
cfg = M.Config50B()
torch.manual_seed(0)
model = M.MemoryGPT50(cfg)
model.load_state_dict(ck['model'])
model = model.cuda().eval()
print('checkpoint step %s layers %d' % (ck.get('step'), cfg.n_layer))

ds = FinewebData('/root/data/fineweb10B', 512, val=True)
gen = torch.Generator().manual_seed(33)


def run(x, mode=None, layer=None):
    B, T = x.shape
    with torch.no_grad():
        h = model.token_embedding(x) + model.position_embedding(torch.arange(T, device=dev))[None]
        for li, blk in enumerate(model.blocks):
            u = h + model.eta_attn * blk.attn(blk.ln_attn(h))
            r = blk.memory(blk.ln_mem(u), chunk_size=256, use_checkpoint=False)
            w = model.eta_mem * blk.gamma * r
            if mode is not None and li == layer:
                mu = w.mean(dim=(0, 1), keepdim=True)
                if mode == 'demean':
                    w = w - mu
                elif mode == 'const':
                    w = mu.expand_as(w)
            h = u + w
        logits = model.ln_f(h) @ model.token_embedding.weight.t()
    return logits


batches = [ds.sample(gen, 4) for _ in range(8)]


def evaluate(mode=None, layer=None):
    tot = 0.0
    for x, y in batches:
        x, y = x.cuda(), y.cuda()
        lg = run(x, mode, layer)
        tot += F.cross_entropy(lg.float().reshape(-1, cfg.vocab_size), y.reshape(-1)).item()
    return tot / len(batches)


base_loss = evaluate()
print('baseline val %.4f' % base_loss)
print('layer | demean (drop constant) | const only | constant energy')
for li in range(cfg.n_layer):
    ld = evaluate('demean', li)
    lc = evaluate('const', li)
    x, _ = batches[0]
    x = x.cuda()
    with torch.no_grad():
        h = model.token_embedding(x) + model.position_embedding(torch.arange(512, device=dev))[None]
        for j, blk in enumerate(model.blocks):
            u = h + model.eta_attn * blk.attn(blk.ln_attn(h))
            r = blk.memory(blk.ln_mem(u), chunk_size=256, use_checkpoint=False)
            w = model.eta_mem * blk.gamma * r
            if j == li:
                mu = w.mean(dim=(0, 1), keepdim=True)
                ratio = mu.norm().item() / (w - mu).norm().item()
                break
            h = u + w
    print('L%d | %.4f (%+.4f) | %.4f (%+.4f) | ||mean||/||fluct|| %.3f'
          % (li, ld, ld - base_loss, lc, lc - base_loss, ratio))
