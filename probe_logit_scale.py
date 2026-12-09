"""固定隐藏态，仅缩放读出词表，检查 loss 是否被 logit 尺度推高。"""
import numpy as np
import torch
import torch.nn.functional as F
from gpt2_matrix_v2 import GPTConfig, MatrixGPT

torch.set_num_threads(4)
ck = torch.load('/root/exp/ckpt/r4d512v7_last.pt', map_location='cpu', weights_only=False)
cfg = GPTConfig(**ck['cfg'])
m = MatrixGPT(cfg)
m.load_state_dict(ck['model'])
m.eval()
a = np.memmap('/root/data/fineweb10B/fineweb_val_000000.bin', dtype=np.uint16, mode='r')
B, T = 4, 128
rng = np.random.default_rng(20261104)
off = int(rng.integers(0, len(a) - T - 1))
w = np.array(a[off:off + B * (T + 1)], dtype=np.int64).reshape(B, T + 1)
x = torch.from_numpy(w[:, :-1].copy())
y = torch.from_numpy(w[:, 1:].copy().reshape(-1))
with torch.no_grad():
    h = m.encode(x).reshape(B * T, cfg.r, cfg.d)
    z = (h * m.gate_coef().view(1, -1, 1)).reshape(B * T, -1)
    E = m.wte.reshape(cfg.vocab_size, -1).t()
    print('checkpoint', ck['step'], 'wte RMS', m.wte.pow(2).mean().sqrt().item())
    for scale in [0.20, 0.30, 0.40, 0.50, 0.625, 0.75, 0.875, 1.0, 1.125, 1.25]:
        logits = (z @ E) * scale
        loss = F.cross_entropy(logits.float(), y).item()
        print('scale %.3f loss %.6f logits_std %.4f' % (scale, loss, logits.std().item()))
