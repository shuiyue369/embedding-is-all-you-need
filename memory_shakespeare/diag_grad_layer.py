"""Per-layer credit-assignment diagnostics:
  (1) Adam update-to-weight ratio per layer per parameter group,
  (2) split-batch gradient cosine per layer per group.
"""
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
model = model.cuda()
print('checkpoint step %s | layers %d | has optimizer %s'
      % (ck.get('step'), cfg.n_layer, 'optimizer' in ck))

opt_state = ck.get('optimizer')
params = [p for p in model.parameters()]
names = [n for n, _ in model.named_parameters()]

def group_of(name, layer):
    if 'M1' in name:
        return (layer, 'M1')
    if 'M2' in name:
        return (layer, 'M2')
    if '.attn.' in name:
        return (layer, 'attn')
    if 'latent' in name:
        return (layer, 'latent')
    if 'gamma' in name or 'eta' in name:
        return (layer, 'gate')
    if 'embedding' in name:
        return (-1, 'embed')
    return (layer, 'ln')

def layer_of(name):
    if name.startswith('blocks.'):
        return int(name.split('.')[1])
    return -1

print('\n== 1. Adam update-to-weight ratio per layer (from saved optimizer state) ==')
if opt_state is None:
    print('  no optimizer state in checkpoint; skipping')
else:
    m_map, v_map, t = {}, {}, 0
    for gi, g in enumerate(opt_state['param_groups']):
        for pid, idx in zip(g['params'], range(len(g['params']))):
            st = opt_state['state'].get(pid)
            if st is None or 'exp_avg' not in st:
                continue
            m_map[pid] = st['exp_avg']
            v_map[pid] = st['exp_avg_sq']
    t = opt_state['state'][list(m_map)[0]]['step'] if m_map else 0
    if torch.is_tensor(t):
        t = int(t.item())
    b1, b2, eps = 0.9, 0.95, 1e-8
    rows = {}
    for pi, (nm, p) in enumerate(zip(names, params)):
        if pi not in m_map:
            continue
        m = m_map[pi].to(dev).float()
        v = v_map[pi].to(dev).float()
        mh = m / (1 - b1 ** t)
        vh = v / (1 - b2 ** t)
        upd = mh / (vh.sqrt() + eps)
        rel = (upd.norm() / p.detach().float().norm().clamp_min(1e-12)).item()
        key = group_of(nm, layer_of(nm))
        rows.setdefault(key, []).append(rel)
    print('  layer | group   | ||update||/||w||')
    for L in range(cfg.n_layer):
        for g in ('M1', 'M2', 'attn', 'latent', 'ln', 'gate'):
            if (L, g) in rows:
                vals = rows[(L, g)]
                print('  L%d    | %-7s | %.5f' % (L, g, sum(vals) / len(vals)))
    if (-1, 'embed') in rows:
        print('  emb   | %-7s | %.5f' % ('embed', rows[(-1, 'embed')][0]))

print('\n== 2. split-batch gradient cosine per layer ==')
ds = FinewebData('/root/data/fineweb10B', 512, val=True)
gen = torch.Generator().manual_seed(11)
x, y = ds.sample(gen, 4)
x, y = x.cuda(), y.cuda()


def grads_on(sl):
    model.zero_grad(set_to_none=True)
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        lg = model(x[sl], chunk_size=256)
    loss = F.cross_entropy(lg.float().reshape(-1, cfg.vocab_size), y[sl].reshape(-1))
    loss.backward()
    out = {}
    for nm, p in model.named_parameters():
        if p.grad is not None:
            out[group_of(nm, layer_of(nm))] = p.grad.detach().float().clone()
    return out, loss.item()


g1, l1 = grads_on(slice(0, 2))
g2, l2 = grads_on(slice(2, 4))
print('  half losses %.4f / %.4f' % (l1, l2))
print('  layer | group | cos(g1,g2) | ||g1||')
for L in range(cfg.n_layer):
    for g in ('M1', 'M2', 'attn'):
        key = (L, g)
        if key in g1 and key in g2:
            a, b = g1[key].flatten(), g2[key].flatten()
            cos = F.cosine_similarity(a, b, dim=0).item()
            print('  L%d    | %-5s | %+8.4f   | %.4f' % (L, g, cos, a.norm().item()))
if (-1, 'embed') in g1:
    a, b = g1[(-1, 'embed')].flatten(), g2[(-1, 'embed')].flatten()
    print('  emb   | %-5s | %+8.4f   | %.4f'
          % ('embed', F.cosine_similarity(a, b, dim=0).item(), a.norm().item()))
