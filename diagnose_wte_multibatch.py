"""多窗口确认 wte 梯度来源及读出尺度过冲。"""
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
a = np.memmap('/root/data/fineweb10B/fineweb_val_000000.bin', dtype=np.uint16, mode='r')
B, T = 2, 64
print('checkpoint', ck['step'], 'wte RMS', m.wte.detach().pow(2).mean().sqrt().item())
for seed in [11, 29, 47, 83]:
    rng = np.random.default_rng(seed)
    off = int(rng.integers(0, len(a) - T - 1))
    w = np.array(a[off:off + B * (T + 1)], dtype=np.int64).reshape(B, T + 1)
    x = torch.from_numpy(w[:, :-1].copy())
    y = torch.from_numpy(w[:, 1:].copy().reshape(-1))
    h = m.encode(x).reshape(B * T, cfg.r, cfg.d)
    coef = m.gate_coef()
    z = (h * coef.view(1, -1, 1)).reshape(B * T, -1)
    E = m.wte.reshape(cfg.vocab_size, -1).t()
    logits = z @ E
    loss = F.cross_entropy(logits.float(), y)
    gtot = torch.autograd.grad(loss, m.wte, retain_graph=True)[0]
    zout = (h.detach() * coef.detach().view(1, -1, 1)).reshape(B * T, -1)
    lossout = F.cross_entropy((zout @ E).float(), y)
    gout = torch.autograd.grad(lossout, m.wte)[0]
    gin = gtot - gout
    with torch.no_grad():
        vals = []
        for scale in [0.40, 0.50, 0.625, 0.75, 0.875, 1.0]:
            vals.append((scale, F.cross_entropy((logits * scale).float(), y).item()))
        best = min(vals, key=lambda t: t[1])
        print('seed', seed,
              'loss', round(loss.item(), 6),
              'logit_std', round(logits.std().item(), 4),
              'out/g_total', round((gout.norm() / gtot.norm()).item(), 6),
              'in/g_total', round((gin.norm() / gtot.norm()).item(), 6),
              'best_scale', best[0], 'best_loss', round(best[1], 6))
    m.zero_grad(set_to_none=True)
