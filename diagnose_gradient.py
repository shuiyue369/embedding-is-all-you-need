"""在服务器 CPU 上分解当前 checkpoint 的词表输入/读出梯度。"""
import math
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
print('checkpoint step', ck['step'])

# 固定验证窗口；小批量只用于定位相对梯度来源，不等同于训练全局梯度范数。
a = np.memmap('/root/data/fineweb10B/fineweb_val_000000.bin', dtype=np.uint16, mode='r')
B, T = 2, 64
rng = np.random.default_rng(20261104)
off = int(rng.integers(0, len(a) - T - 1))
w = np.array(a[off:off + B * (T + 1)], dtype=np.int64).reshape(B, T + 1)
x = torch.from_numpy(w[:, :-1].copy())
y = torch.from_numpy(w[:, 1:].copy().reshape(-1))

h = m.encode(x)
N, r, d = B * T, cfg.r, cfg.d
hf = h.reshape(N, r, d)
coef = m.gate_coef()
z = (hf * coef.view(1, -1, 1)).reshape(N, -1)
logits = z @ m.wte.reshape(cfg.vocab_size, -1).t()
loss = F.cross_entropy(logits.float(), y)

with torch.no_grad():
    scores = torch.stack([hf[:, k] @ m.wte[:, k].t() for k in range(r)], dim=1)
    print('loss', loss.item())
    print('hidden row RMS', [hf[:, k].pow(2).mean().sqrt().item() for k in range(r)])
    print('score row RMS', [scores[:, k].pow(2).mean().sqrt().item() for k in range(r)])
    print('final logits RMS/std/maxabs', logits.pow(2).mean().sqrt().item(), logits.std().item(), logits.abs().max().item())
    print('target CE', loss.item(), 'target logit mean', logits.gather(1, y[:, None]).mean().item())

# 读出侧：h 完全截断，只让梯度通过词表读出矩阵。
with torch.no_grad():
    pass
z_out = (hf.detach() * coef.detach().view(1, -1, 1)).reshape(N, -1)
logits_out = z_out @ m.wte.reshape(cfg.vocab_size, -1).t()
loss_out = F.cross_entropy(logits_out.float(), y)
g_out = torch.autograd.grad(loss_out, m.wte)[0].detach()

# 完整反向：wte 总梯度 = 读出侧 + 输入嵌入侧。
loss.backward()
g_total = m.wte.grad.detach()
g_in = g_total - g_out

def norm(t):
    return t.float().norm().item()

def rms(t):
    return t.float().pow(2).mean().sqrt().item()

print('wte grad total norm', norm(g_total), 'RMS', rms(g_total))
print('wte grad output norm', norm(g_out), 'RMS', rms(g_out), 'norm share', norm(g_out) / norm(g_total))
print('wte grad input norm', norm(g_in), 'RMS', rms(g_in), 'norm share', norm(g_in) / norm(g_total))
print('decomposition relative error', norm(g_total - g_out - g_in) / max(norm(g_total), 1e-30))
print('wte total grad row norms', [norm(g_total[:, k]) for k in range(r)])
print('wte output grad row norms', [norm(g_out[:, k]) for k in range(r)])
print('wte input grad row norms', [norm(g_in[:, k]) for k in range(r)])

# 汇总所有参数梯度，定位词表与各层贡献。
groups = {}
total_sq = 0.0
for name, p in m.named_parameters():
    if p.grad is None:
        continue
    sq = p.grad.float().pow(2).sum().item()
    total_sq += sq
    if name == 'wte':
        key = 'wte'
    elif name == 'gates':
        key = 'gates'
    elif name.startswith('ln_f'):
        key = 'ln_f'
    elif name.startswith('blocks.'):
        key = '.'.join(name.split('.')[:3])
    else:
        key = name
    groups[key] = groups.get(key, 0.0) + sq
print('full grad norm', math.sqrt(total_sq))
for key, sq in sorted(groups.items(), key=lambda kv: kv[1], reverse=True):
    print('grad group', key, 'norm', math.sqrt(sq), 'squared-share', sq / total_sq)
