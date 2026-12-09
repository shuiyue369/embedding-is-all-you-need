# -*- coding: utf-8 -*-
"""初始化时：r=1 与 r=4 的逐层状态范数增长对比（CPU，小 batch）。

只看"前向是否更发散"：残差流的每层范数、以及层间放大比。
"""
import sys

import torch

sys.path.insert(0, "/root/exp/code")
from gpt2_matrix import build            # noqa: E402

torch.manual_seed(0)
idx = torch.randint(0, 50257, (1, 32))


def layer_norms(model, r):
    caps = []
    hs = [b.register_forward_hook(lambda m, i, o: caps.append(o.detach())) for b in model.blocks]
    with torch.no_grad():
        x = model.wte(idx) + model.wpe(torch.arange(idx.shape[1]))[None]
        x = x[:, :, None, :]
        if r > 1:
            x = x + model.row_emb[None, None]
        x0 = x.clone()
        model.forward_state(idx)
    for h in hs:
        h.remove()
    out = [float(x0.norm(dim=(2, 3)).mean())]
    for c in caps:
        out.append(float(c.norm(dim=(2, 3)).mean()))
    return out


torch.manual_seed(1337)
m1 = build(r=1).eval()
torch.manual_seed(1337)
m4 = build(r=4).eval()
torch.manual_seed(1337)
m4rn = build(r=4, row_gamma=0.3).eval()

n1 = layer_norms(m1, 1)
n4 = layer_norms(m4, 4)
nr = layer_norms(m4rn, 4)

print("  层   r=1 |x|   放大比   r=4 |x|   放大比   r=4+行归一化 |x|  放大比")
for L in range(len(n1)):
    g1 = n1[L] / n1[L - 1] if L else float("nan")
    g4 = n4[L] / n4[L - 1] if L else float("nan")
    gr = nr[L] / nr[L - 1] if L else float("nan")
    tag = "输入" if L == 0 else f"b{L-1}"
    print(f"  {tag:>4}  {n1[L]:8.3f}  {g1:6.3f}   {n4[L]:8.3f}  {g4:6.3f}   "
          f"{nr[L]:12.3f}  {gr:6.3f}")

print()
print(f"  12 层总放大：r=1 {n1[-1]/n1[0]:.2f}×   r=4 {n4[-1]/n4[0]:.2f}×   "
      f"r=4+行归一化 {nr[-1]/nr[0]:.2f}×")

# 理想情况：残差投影 1/sqrt(2L) 应让每层放大比接近 1
print(f"  每层平均放大比：r=1 {sum(n1[i+1]/n1[i] for i in range(12))/12:.4f}   "
      f"r=4 {sum(n4[i+1]/n4[i] for i in range(12))/12:.4f}")
