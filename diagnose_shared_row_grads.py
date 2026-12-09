"""分解共享 Linear 权重的逐行梯度，测量对齐程度与等效倍数。"""
import numpy as np
import torch
import torch.nn.functional as F
from gpt2_matrix_v2 import GPTConfig, MatrixGPT

torch.set_num_threads(4)
ck = torch.load('/root/exp/ckpt/r4d512v7_last.pt', map_location='cpu', weights_only=False)
cfg = GPTConfig(**ck['cfg'])
m = MatrixGPT(cfg)
m.load_state_dict(ck['model'])
m.train()
records = {}
modules = {}
for bi in [0, 6, 11]:
    blk = m.blocks[bi]
    for short in ['attn.Wqkv', 'attn.Wo', 'mlp.W_gate', 'mlp.W_up', 'mlp.W_down']:
        key = 'blocks.%d.%s.weight' % (bi, short)
        mod = blk.get_submodule(short)
        modules[key] = mod
        records[key] = {}
        def save_io(module, args, out, key=key):
            records[key]['x'] = args[0].detach()
            out.register_hook(lambda g, key=key: records[key].__setitem__('dy', g.detach()))
        mod.register_forward_hook(save_io)

a = np.memmap('/root/data/fineweb10B/fineweb_val_000000.bin', dtype=np.uint16, mode='r')
B, T = 2, 64
rng = np.random.default_rng(20261104)
off = int(rng.integers(0, len(a) - T - 1))
w = np.array(a[off:off + B * (T + 1)], dtype=np.int64).reshape(B, T + 1)
x = torch.from_numpy(w[:, :-1].copy())
y = torch.from_numpy(w[:, 1:].copy().reshape(-1))
h = m.encode(x).reshape(B * T, cfg.r, cfg.d)
logits = m.head(h)
loss = F.cross_entropy(logits.float(), y)
loss.backward()
print('checkpoint', ck['step'], 'loss', loss.item())
print('effective_multiple = 4 * ||sum_k g_k|| / sum_k ||g_k||；相同同向=4，独立同尺度约=2')
for key, rec in records.items():
    xx, dy = rec['x'], rec['dy']
    r = xx.shape[2]
    gs = []
    for k in range(r):
        gk = dy[:, :, k].reshape(-1, dy.shape[-1]).t() @ xx[:, :, k].reshape(-1, xx.shape[-1])
        gs.append(gk)
    total = sum(gs)
    sum_row_norms = sum(g.float().norm() for g in gs)
    aligned = (total.float().norm() / sum_row_norms).item()
    effective = r * aligned
    actual = modules[key].weight.grad
    rel = ((total - actual).float().norm() / actual.float().norm().clamp_min(1e-30)).item()
    print('%-36s aligned %.5f effective %.4f row_norms %s check %.2e' %
          (key, aligned, effective,
           '[' + ','.join('%.3e' % g.float().norm().item() for g in gs) + ']', rel))
