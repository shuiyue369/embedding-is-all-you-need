# -*- coding: utf-8 -*-
"""定量：每层状态的绝对幅度、行偏差的绝对幅度、偏差占比。"""
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "/root/exp/code")
from gpt2_matrix import build                     # noqa: E402
from train_gpt2 import Shards, T                  # noqa: E402

ck = torch.load("/root/exp/ckpt/r4_full.pt", map_location="cpu", weights_only=False)
r = ck["r"]
m = build(r=r).to("cuda").eval()
m.load_state_dict(ck["model"])

sh = Shards(["/root/data/fineweb10B/fineweb_val_000000.bin"])
x, _ = sh.batch([(0, 7), (0, 1007)])
x = x.to("cuda")

caps = []
hs = [b.register_forward_hook(lambda mo, i, o: caps.append(o.detach())) for b in m.blocks]
with torch.no_grad():
    inp = m.wte(x) + m.wpe(torch.arange(T, device="cuda"))[None]
    inp4 = inp[:, :, None, :] + m.row_emb[None, None]
    m.forward_state(x)
for h in hs:
    h.remove()

print("  位置      |状态|    |行偏差|    偏差占比    相对上一层的偏差比")
prev = None
for tag, z in [("输入", inp4)] + [(f"block{i}", c) for i, c in enumerate(caps)]:
    z = z.float()
    dev = z - z.mean(dim=2, keepdim=True)
    xs = z.norm(dim=(2, 3)).mean().item()          # 每 token 每行的范数
    ds = dev.norm(dim=(2, 3)).mean().item()        # 每 token 的偏差范数
    ratio = ds / xs
    step = (ds / prev) if prev else float("nan")
    prev = ds
    print(f"  {tag:>7}  {xs:7.3f}   {ds:8.4f}    {ratio*100:6.3f}%      {step:6.3f}×")
