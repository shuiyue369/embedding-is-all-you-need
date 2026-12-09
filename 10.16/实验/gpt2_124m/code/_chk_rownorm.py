# -*- coding: utf-8 -*-
"""验证行归一化：r=1 不变、r=4 的行偏差占比被钉住、无 NaN。"""
import sys

import torch

sys.path.insert(0, "/root/exp/code")
from gpt2_matrix import build                     # noqa: E402

x = torch.randint(0, 50257, (2, 64))

for kw, tag in ((dict(r=1), "r=1"),
                (dict(r=1, row_gamma=0.3), "r=1 +rownorm"),
                (dict(r=4), "r=4 无行归一化"),
                (dict(r=4, row_gamma=0.3), "r=4 γ=0.3")):
    torch.manual_seed(1337)
    m = build(**kw).eval()
    with torch.no_grad():
        lg = m.logits(x)
    print(f"  {tag:16s} params {m.n_params():,}   logits 有限 {bool(torch.isfinite(lg).all())}  "
          f"max|logit| {float(lg.abs().max()):.2f}")

print()
print("  γ=0.3 时逐层的状态幅度与行偏差占比（初始化权重）")
torch.manual_seed(1337)
m = build(r=4, row_gamma=0.3).eval()
caps = []
hs = [b.register_forward_hook(lambda mo, i, o: caps.append(o.detach())) for b in m.blocks]
from train_gpt2 import T                          # noqa: E402
with torch.no_grad():
    inp = m.wte(x) + m.wpe(torch.arange(x.shape[1]))[None]
    inp4 = inp[:, :, None, :] + m.row_emb[None, None]
    m.forward_state(x)
for h in hs:
    h.remove()

prev = None
for tag, z in [("输入", inp4)] + [(f"block{i}", c) for i, c in enumerate(caps)]:
    z = z.float()
    dev = z - z.mean(dim=2, keepdim=True)
    xs = z.norm(dim=(2, 3)).mean().item()
    ds = dev.norm(dim=(2, 3)).mean().item()
    print(f"    {tag:>7}  |状态| {xs:8.3f}   |偏差| {ds:8.4f}   占比 {ds/xs*100:6.2f}%")
