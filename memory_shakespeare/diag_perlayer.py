"""Zero-training diagnostics: per-layer decodability, per-layer write effect,
and how much a token's activation code varies across contexts."""
import math
import torch
import torch.nn.functional as F
import model50 as M
from data import FinewebData

dev = 'cuda'
ck = torch.load('/root/convmem/runs50b/run1/last.pt', map_location='cpu', weights_only=False)
cfg = M.Config50B()
torch.manual_seed(1337)
model = M.MemoryGPT50(cfg)
model.load_state_dict(ck['model'])
model = model.cuda().eval()
print('checkpoint step %s | layers %d | n=%d m=%d C=%d s=%d'
      % (ck.get('step'), cfg.n_layer, cfg.n, cfg.m, cfg.n_channel, cfg.s))

ds = FinewebData('/root/data/fineweb10B', 512, val=True)
gen = torch.Generator().manual_seed(7)


def forward_layers(x, skip_write=None):
    if x.dim() == 2:
        x = model.token_embedding(x) + model.position_embedding(
            torch.arange(x.shape[1], device=x.device))[None]
    outs = [x]
    writes = []
    with torch.no_grad():
        for li, blk in enumerate(model.blocks):
            u = x + model.eta_attn * blk.attn(blk.ln_attn(x))
            r = blk.memory(blk.ln_mem(u), chunk_size=256, use_checkpoint=False)
            w = model.eta_mem * blk.gamma * r
            writes.append((w.norm().item() / u.norm().item(), (blk.gamma * model.eta_mem).item()))
            x = u if skip_write == li else u + w
            outs.append(x)
    return outs, writes


def decode_loss(x, y):
    with torch.no_grad():
        logits = model.ln_f(x) @ model.token_embedding.weight.t()
    return F.cross_entropy(logits.float().reshape(-1, cfg.vocab_size), y.reshape(-1)).item()


print('\n== 1. per-layer decoding (same final LN + tied embedding) ==')
tot = [0.0] * (cfg.n_layer + 1)
nb = 12
for _ in range(nb):
    x, y = ds.sample(gen, 4)
    x, y = x.cuda(), y.cuda()
    outs, _ = forward_layers(x)
    for i, o in enumerate(outs):
        tot[i] += decode_loss(o, y)
names = ['embedding'] + ['L%d' % i for i in range(cfg.n_layer)]
for i, nm in enumerate(names):
    print('  %-9s val %.4f' % (nm, tot[i] / nb))

print('\n== 2. per-layer write magnitude and its effect on the loss ==')
x, y = ds.sample(gen, 4)
x, y = x.cuda(), y.cuda()
outs, writes = forward_layers(x)
base_loss = decode_loss(outs[-1], y)
print('  baseline (all layers) val %.4f' % base_loss)
for li in range(cfg.n_layer):
    o2, _ = forward_layers(x, skip_write=li)
    l2 = decode_loss(o2[-1], y)
    print('  without L%d write: val %.4f  (delta %+.4f) | write/u %.3f | eta*gamma %.3f'
          % (li, l2, l2 - base_loss, writes[li][0], writes[li][1]))

print('\n== 3. same-token code variation across contexts ==')
big = []
for _ in range(40):
    xb, _ = ds.sample(gen, 4)
    big.append(xb.cuda())
tokens = torch.cat(big, dim=0).reshape(-1)
codes_layers = []
with torch.no_grad():
    xs = []
    xx = model.token_embedding(tokens.view(-1, 512).cuda()[:1])
print('  (collecting per-layer codes for a 160k-token corpus)')
all_tokens = tokens[:160000]
codes = None
with torch.no_grad():
    for chunk_start in range(0, all_tokens.numel() - 512, 512 * 32):
        seg = all_tokens[chunk_start:chunk_start + 512 * 32]
        seg = seg[: (seg.numel() // 512) * 512].view(-1, 512).cuda()
        if seg.shape[0] == 0:
            continue
        x = model.token_embedding(seg) + model.position_embedding(torch.arange(512, device=dev))[None]
        layer_codes = []
        for blk in model.blocks:
            u = x + model.eta_attn * blk.attn(blk.ln_attn(x))
            layer_codes.append(blk.ln_mem(u).reshape(-1, cfg.N))
            r = blk.memory(blk.ln_mem(u), chunk_size=256, use_checkpoint=False)
            x = u + model.eta_mem * blk.gamma * r
        tok = seg.reshape(-1)
        codes = (tok.cpu(), [c.cpu() for c in layer_codes]) if codes is None else (
            torch.cat([codes[0], tok.cpu()]),
            [torch.cat([a, b]) for a, b in zip(codes[1], [c.cpu() for c in layer_codes])])

tok_ids, layer_codes = codes
vals, counts = torch.unique(tok_ids, return_counts=True)
order = torch.argsort(counts, descending=True)[:8]
print('  token | count | ' + ' | '.join('L%d spread' % i for i in range(cfg.n_layer)))
for idx in order.tolist():
    v = vals[idx].item()
    mask = tok_ids == v
    row = []
    for li in range(cfg.n_layer):
        z = layer_codes[li][mask]
        mu = z.mean(0, keepdim=True)
        spread = ((z - mu).norm(dim=1).mean() / mu.norm()).item()
        row.append('%.3f' % spread)
    print('  %5d | %5d | %s' % (v, int(counts[idx]), ' | '.join(row)))
